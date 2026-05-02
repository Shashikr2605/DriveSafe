import cv2
import os
import pickle
import base64
import numpy as np
from datetime import datetime
from flask import Flask, render_template, Response, request, jsonify
import face_recognition
from PIL import Image
import threading
import time
import shutil
from scipy.spatial import distance as dist
from collections import deque
import queue

Image.MAX_IMAGE_PIXELS = None

app = Flask(__name__, template_folder="templates", static_folder="static")

# =============================================================
# PERFORMANCE: Async detection buffers
# Stream thread only DRAWS — never runs heavy detection
# =============================================================
class DetectionBuffer:
    def __init__(self, default):
        self._val  = default
        self._lock = threading.Lock()
    def set(self, v):
        with self._lock: self._val = v
    def get(self):
        with self._lock: return self._val

face_result_buf   = DetectionBuffer([])
drowsy_result_buf = DetectionBuffer((False, 1.0))
threat_result_buf = DetectionBuffer([])
blink_result_buf  = DetectionBuffer({"count": 0, "rate": 0.0})
head_pose_buf     = DetectionBuffer({"yaw":0.0,"pitch":0.0,"distracted":False,"label":"FORWARD"})

# Worker input queues (maxsize=1 = always latest frame, never stale)
face_q   = queue.Queue(maxsize=1)
drowsy_q = queue.Queue(maxsize=1)
threat_q = queue.Queue(maxsize=1)

# =============================================================
# YOLO THREAT DETECTION WORKER
# =============================================================
THREAT_LABEL_MAP = {
    "knife":    "KNIFE",
    "scissors": "SCISSORS",
    "gun":      "FIREARM",
    "pistol":   "FIREARM",
    "rifle":    "FIREARM",
    "weapon":   "WEAPON",
}
yolo_model = None
yolo_ready = False

def load_yolo():
    global yolo_model, yolo_ready
    try:
        from ultralytics import YOLO
        yolo_model = YOLO("yolov8n.pt")
        yolo_ready = True
        print("✅ YOLOv8 loaded")
    except Exception as e:
        print(f"⚠️  YOLOv8 unavailable: {e}")

def threat_worker():
    """
    Runs YOLO as fast as possible in a tight loop —
    always grabs the LATEST frame directly from cam,
    never waits in a queue. This gives near-realtime detection.
    Input is downscaled to 320px (YOLO works well at this size)
    which roughly 4x's the inference speed vs 640px.
    Confidence threshold lowered to 0.35 so scissors/knives
    are caught earlier before fully visible.
    """
    while True:
        if not yolo_ready or yolo_model is None:
            time.sleep(0.1); continue
        ok, frame = cam.read()
        if not ok or frame is None:
            time.sleep(0.05); continue
        try:
            # Downscale to 320px wide — YOLO is accurate and ~4x faster
            small = cv2.resize(frame, (320, 240))
            rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            # imgsz=320 tells YOLO to not internally resize again
            results = yolo_model(rgb, verbose=False, conf=0.1, imgsz=320)[0]
            threats = []
            sx = frame.shape[1] / 320   # scale factors to map boxes back
            sy = frame.shape[0] / 240
            for box in results.boxes:
                cls_id = int(box.cls[0])
                label  = results.names[cls_id].lower()
                conf   = float(box.conf[0])
                if any(t in label for t in ["knife","gun","pistol","rifle","weapon","scissors"]):
                    x1,y1,x2,y2 = box.xyxy[0]
                    # Scale coords back to original frame size
                    x1,y1,x2,y2 = int(x1*sx),int(y1*sy),int(x2*sx),int(y2*sy)
                    display = THREAT_LABEL_MAP.get(label, label.upper())
                    threats.append({"label":display,"raw":label,"conf":conf,"box":(x1,y1,x2,y2)})
            threat_result_buf.set(threats)
        except Exception as e:
            print(f"YOLO error: {e}")
            threat_result_buf.set([])

# =============================================================
# DROWSINESS + BLINK + HEAD POSE WORKER (single dlib thread)
# =============================================================
import dlib

EAR_THRESHOLD     = 0.25
EAR_CONSEC_FRAMES = 15

_dlib_detector  = None
_dlib_predictor = None
_dlib_ready     = False

_ear_consec       = 0
_in_blink         = False
_blink_total      = 0
_blink_timestamps = deque(maxlen=300)

# 3D model for head pose (6 key landmarks)
MODEL_POINTS = np.array([
    (0.0,    0.0,    0.0),     # Nose tip  (30)
    (0.0,  -330.0, -65.0),     # Chin      (8)
    (-225.0, 170.0,-135.0),    # L eye corner (45)
    ( 225.0, 170.0,-135.0),    # R eye corner (36)
    (-150.0,-150.0,-125.0),    # L mouth  (54)
    ( 150.0,-150.0,-125.0),    # R mouth  (48)
], dtype=np.float64)
LANDMARK_IDS = [30, 8, 45, 36, 54, 48]

def load_dlib():
    global _dlib_detector, _dlib_predictor, _dlib_ready
    try:
        _dlib_detector = dlib.get_frontal_face_detector()
        model_path = "shape_predictor_68_face_landmarks.dat"
        if not os.path.exists(model_path):
            print(f"⚠️  {model_path} not found — drowsiness/pose disabled")
            return
        _dlib_predictor = dlib.shape_predictor(model_path)
        _dlib_ready = True
        print("✅ dlib loaded")
    except Exception as e:
        print(f"⚠️  dlib error: {e}")

def ear_calc(pts):
    A = dist.euclidean(pts[1], pts[5])
    B = dist.euclidean(pts[2], pts[4])
    C = dist.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)

def drowsy_and_pose_worker():
    global _ear_consec, _in_blink, _blink_total
    while True:
        try: gray = drowsy_q.get(timeout=1)
        except queue.Empty: continue
        if not _dlib_ready:
            drowsy_result_buf.set((False, 1.0)); continue
        try:
            faces = _dlib_detector(gray, 0)
            if not faces:
                drowsy_result_buf.set((False, 1.0))
                _ear_consec = 0; _in_blink = False
                head_pose_buf.set({"yaw":0,"pitch":0,"distracted":False,"label":"FORWARD"})
                continue

            shape    = _dlib_predictor(gray, faces[0])
            lpts     = [(shape.part(i).x, shape.part(i).y) for i in range(42, 48)]
            rpts     = [(shape.part(i).x, shape.part(i).y) for i in range(36, 42)]
            avg_ear  = (ear_calc(lpts) + ear_calc(rpts)) / 2.0

            # ── Blink logic ──
            if avg_ear < EAR_THRESHOLD:
                _ear_consec += 1; _in_blink = True
            else:
                if _in_blink and _ear_consec >= 2:
                    _blink_total += 1
                    _blink_timestamps.append(time.time())
                _ear_consec = 0; _in_blink = False

            drowsy = (_ear_consec >= EAR_CONSEC_FRAMES)
            now    = time.time()
            recent = [t for t in _blink_timestamps if now - t <= 60]
            blink_result_buf.set({"count": _blink_total, "rate": len(recent)})
            drowsy_result_buf.set((drowsy, round(avg_ear, 3)))

            # ── Head pose ──
            h, w = gray.shape[:2]
            cam_mat     = np.array([[w,0,w/2],[0,w,h/2],[0,0,1]], dtype=np.float64)
            dist_coeffs = np.zeros((4,1))
            img_pts = np.array([(shape.part(i).x, shape.part(i).y)
                                for i in LANDMARK_IDS], dtype=np.float64)
            _, rvec, _ = cv2.solvePnP(MODEL_POINTS, img_pts, cam_mat,
                                       dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
            rmat, _ = cv2.Rodrigues(rvec)
            angles, *_ = cv2.RQDecomp3x3(rmat)
            pitch, yaw, _ = angles
            distracted = abs(yaw) > 20 or abs(pitch) > 15
            if   abs(yaw) > 20: label = "LOOKING LEFT"  if yaw < 0 else "LOOKING RIGHT"
            elif pitch    >  15: label = "LOOKING DOWN"
            elif pitch    < -15: label = "LOOKING UP"
            else:                label = "FORWARD"
            head_pose_buf.set({"yaw":round(float(yaw),1),"pitch":round(float(pitch),1),
                               "distracted":distracted,"label":label})
        except Exception as e:
            drowsy_result_buf.set((False, 1.0))

# =============================================================
# FACE RECOGNITION WORKER
# =============================================================
known_encodings = []
known_names     = []
encoding_status = {"running":False,"done":False,"total":0,"error":""}

_last_logged = {"name":"","time":0}
LOG_COOLDOWN = 3

def load_encodings():
    global known_encodings, known_names
    pkl = "encodings.pkl"
    if os.path.exists(pkl):
        try:
            with open(pkl,"rb") as f: data = pickle.load(f)
            if isinstance(data, tuple):
                known_encodings, known_names = data
            else:
                known_encodings = data.get("encodings",[])
                known_names     = data.get("names",[])
            known_encodings = [np.array(e,dtype=np.float64) for e in known_encodings]
            print(f"✅ Loaded {len(known_names)} encodings")
        except Exception as e:
            print(f"❌ encodings.pkl: {e}")
    else:
        print("⚠️  encodings.pkl not found")

load_encodings()

def face_worker():
    while True:
        try: rgb = face_q.get(timeout=1)
        except queue.Empty: continue
        try:
            # Downscale 50% for speed
            small = cv2.resize(rgb, (0,0), fx=0.5, fy=0.5)
            locs  = face_recognition.face_locations(small, model="hog")
            encs  = face_recognition.face_encodings(small, locs)
            out   = []
            for (t,r,b,l), enc in zip(locs, encs):
                t2,r2,b2,l2 = t*2,r*2,b*2,l*2
                name  = "Unknown"; color = (0,0,255)
                if len(known_encodings) > 0:
                    dists = face_recognition.face_distance(known_encodings, enc)
                    best  = int(np.argmin(dists))
                    if dists[best] < 0.50:
                        name  = known_names[best]; color = (0,255,0)
                        now = time.time()
                        if name != _last_logged["name"] or now-_last_logged["time"] > LOG_COOLDOWN:
                            log_entry(name)
                            _last_logged["name"] = name; _last_logged["time"] = now
                out.append((t2,r2,b2,l2,name,color))
            face_result_buf.set(out)
        except Exception as e:
            print(f"Face worker: {e}")

def _encode_faces_thread():
    global known_encodings, known_names, encoding_status
    encoding_status.update({"running":True,"done":False,"error":"","total":0})
    new_encs, new_names = [], []
    dp = "dataset"
    if not os.path.exists(dp):
        encoding_status.update({"running":False,"error":"dataset/ not found"}); return
    for person in [d for d in os.listdir(dp) if os.path.isdir(os.path.join(dp,d))]:
        folder = os.path.join(dp,person)
        for fname in [f for f in os.listdir(folder) if f.lower().endswith(('.jpg','.jpeg','.png'))]:
            try:
                img  = face_recognition.load_image_file(os.path.join(folder,fname))
                encs = face_recognition.face_encodings(img)
                if encs: new_encs.append(encs[0]); new_names.append(person)
            except: pass
    with open("encodings.pkl","wb") as f: pickle.dump((new_encs,new_names),f)
    known_encodings = [np.array(e,dtype=np.float64) for e in new_encs]
    known_names     = new_names
    encoding_status.update({"running":False,"done":True,"total":len(new_names)})
    print(f"✅ Encoded {len(new_names)} faces")

# =============================================================
# UNIQUE FEATURE: FATIGUE SCORE
# Combines EAR + blink rate + session uptime into 0-100 score
# Not just "is drowsy" — gives a continuous risk level
# =============================================================
session_start = time.time()

def compute_fatigue_score(ear_val, blink_rate, drowsy):
    score = 0
    # EAR component (max 40 pts): lower EAR = more fatigued
    if ear_val < 0.35:
        score += max(0, min(40, int((0.35 - ear_val) / 0.35 * 40)))
    # Blink rate (max 30 pts): <8/min = microsleeps, >25 = irritation
    if   blink_rate < 8:   score += 30
    elif blink_rate < 12:  score += 15
    elif blink_rate > 25:  score += 10
    # Time on task (max 20 pts)
    score += min(20, int((time.time() - session_start) / 180))
    # Drowsy flag (10 pts)
    if drowsy: score += 10
    score = min(100, score)
    if   score < 30: level, color = "LOW",      "#00c853"
    elif score < 60: level, color = "MODERATE", "#ff8f00"
    else:            level, color = "HIGH",     "#d32f2f"
    return score, level

# =============================================================
# CAMERA
# =============================================================
class CameraStream:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS,          30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # KEY: kills buffer lag
        time.sleep(0.8)
        self.lock  = threading.Lock()
        self.frame = None; self.ok = False; self.running = True
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                with self.lock:
                    self.frame = frame; self.ok = True
            time.sleep(0.005)

    def read(self):
        with self.lock:
            if self.frame is None: return False, None
            return self.ok, self.frame.copy()

    def release(self):
        self.running = False; time.sleep(0.1); self.cap.release()

cam = CameraStream(0)

# =============================================================
# FRAME DISPATCH — feeds workers at different rates
# =============================================================
_fc = 0

def frame_dispatch():
    global _fc
    while True:
        ok, frame = cam.read()
        if not ok or frame is None:
            time.sleep(0.03); continue
        _fc += 1
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Face: every 3rd frame
        if _fc % 3 == 0 and not face_q.full():
            face_q.put_nowait(rgb)
        # Drowsiness+pose: every 2nd frame
        if _fc % 2 == 0 and not drowsy_q.full():
            drowsy_q.put_nowait(gray)
        # YOLO reads cam directly in its own tight loop
        time.sleep(0.01)

# =============================================================
# MJPEG STREAM — pure draw, no blocking
# =============================================================
alert_state = {
    "drowsy":False,"threats":[],"ear":1.0,
    "head_label":"FORWARD","distracted":False,
    "fatigue_score":0,"fatigue_level":"LOW",
    "blink_count":0,"blink_rate":0,
}
alert_lock = threading.Lock()

def blank_frame(msg="Camera not ready"):
    f = np.zeros((480,640,3),dtype=np.uint8)
    cv2.putText(f,msg,(120,240),cv2.FONT_HERSHEY_SIMPLEX,0.9,(80,80,80),2)
    _,buf = cv2.imencode('.jpg',f)
    return buf.tobytes()

def gen_frames():
    while True:
        ok, frame = cam.read()
        if not ok or frame is None:
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + blank_frame() + b'\r\n'
            time.sleep(0.03); continue

        faces   = face_result_buf.get()
        drowsy, ear_val = drowsy_result_buf.get()
        threats = threat_result_buf.get()
        pose    = head_pose_buf.get()
        blinks  = blink_result_buf.get()
        fatigue_score, fatigue_level = compute_fatigue_score(ear_val, blinks["rate"], drowsy)

        with alert_lock:
            alert_state.update({
                "drowsy":drowsy, "threats":[t["label"] for t in threats],
                "ear":ear_val, "head_label":pose["label"],
                "distracted":pose["distracted"],
                "fatigue_score":fatigue_score, "fatigue_level":fatigue_level,
                "blink_count":blinks["count"], "blink_rate":blinks["rate"],
            })

        # Draw face boxes
        for (t,r,b,l,name,color) in faces:
            cv2.rectangle(frame,(l,t),(r,b),color,2)
            cv2.putText(frame,name,(l,t-10),cv2.FONT_HERSHEY_SIMPLEX,0.75,color,2)

        # Draw threat boxes
        for thr in threats:
            x1,y1,x2,y2 = thr["box"]
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),3)
            cv2.putText(frame,f"{thr['label']} {thr['conf']:.0%}",
                        (x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)

        # HUD
        ear_color = (0,165,255) if drowsy else (0,255,0)
        cv2.putText(frame,f"EAR:{ear_val:.2f}",(10,frame.shape[0]-60),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,ear_color,2)
        cv2.putText(frame,f"BLINK:{blinks['rate']}/min",(10,frame.shape[0]-35),
                    cv2.FONT_HERSHEY_SIMPLEX,0.55,(180,180,255),2)
        pose_color = (0,165,255) if pose["distracted"] else (180,180,180)
        cv2.putText(frame,f"HEAD:{pose['label']}",(10,frame.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.55,pose_color,2)
        sc = (0,200,83) if fatigue_score<30 else (0,165,255) if fatigue_score<60 else (0,0,255)
        cv2.putText(frame,f"FATIGUE:{fatigue_score}%",(frame.shape[1]-210,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.65,sc,2)

        # Banners
        y_ban = 0
        if drowsy:
            ov = frame.copy()
            cv2.rectangle(ov,(0,0),(frame.shape[1],55),(0,0,180),-1)
            cv2.addWeighted(ov,0.5,frame,0.5,0,frame)
            cv2.putText(frame,"DROWSINESS ALERT — WAKE UP!",(20,38),
                        cv2.FONT_HERSHEY_SIMPLEX,0.9,(255,255,255),2)
            y_ban = 60

        if pose["distracted"] and not drowsy:
            ov = frame.copy()
            cv2.rectangle(ov,(0,0),(frame.shape[1],55),(0,80,200),-1)
            cv2.addWeighted(ov,0.5,frame,0.5,0,frame)
            cv2.putText(frame,f"DISTRACTED — {pose['label']}",(20,38),
                        cv2.FONT_HERSHEY_SIMPLEX,0.85,(255,255,255),2)
            y_ban = 60

        if threats:
            ov = frame.copy()
            cv2.rectangle(ov,(0,frame.shape[0]-55),(frame.shape[1],frame.shape[0]),(0,0,200),-1)
            cv2.addWeighted(ov,0.6,frame,0.4,0,frame)
            cv2.putText(frame,f"THREAT: {','.join(set(t['label'] for t in threats))}",
                        (20,frame.shape[0]-18),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)

        acc_name = faces[0][4] if faces else "Unknown"
        acc_text  = "ACCESS GRANTED" if acc_name != "Unknown" else "DETECTING..."
        acc_color = (0,255,0) if acc_name != "Unknown" else (100,100,100)
        cv2.putText(frame,acc_text,(20, y_ban+40),
                    cv2.FONT_HERSHEY_SIMPLEX,0.9,acc_color,2)

        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n'

def gen_reg_frames():
    while True:
        ok, frame = cam.read()
        if not ok or frame is None:
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + blank_frame() + b'\r\n'
            time.sleep(0.05); continue
        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n'

# =============================================================
# LOGGING
# =============================================================
def log_entry(name):
    with open("logs.txt","a") as f:
        f.write(f"{name},{datetime.now()}\n")

# =============================================================
# ROUTES
# =============================================================
@app.route("/")
def index(): return render_template("index.html")

@app.route("/register")
def register(): return render_template("register.html")

@app.route("/logs")
def view_logs(): return render_template("logs.html")

@app.route("/users")
def users(): return render_template("users.html")

@app.route("/video")
def video():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/reg_video")
def reg_video():
    return Response(gen_reg_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/alert_status")
def alert_status():
    with alert_lock: return jsonify(dict(alert_state))

@app.route("/logs_json")
def logs_json():
    logs = []
    if os.path.exists("logs.txt"):
        with open("logs.txt","r") as f:
            logs = [l.strip() for l in f if l.strip()]
    return jsonify(logs[-30:])

@app.route("/known_count")
def known_count():
    return jsonify({"count":len(set(known_names)),"names":list(set(known_names))})

@app.route("/users_list")
def users_list():
    if not os.path.exists("dataset"): return jsonify([])
    users = []
    for d in os.listdir("dataset"):
        folder = os.path.join("dataset",d)
        if os.path.isdir(folder):
            imgs = len([f for f in os.listdir(folder) if f.lower().endswith(('.jpg','.jpeg','.png'))])
            users.append({"name":d,"images":imgs})
    return jsonify(sorted(users,key=lambda x:x["name"]))

@app.route("/delete_user",methods=["POST"])
def delete_user():
    name = request.json.get("name","").strip()
    if not name: return jsonify({"error":"No name"}),400
    folder = os.path.join("dataset",name)
    if os.path.exists(folder):
        shutil.rmtree(folder)
        global known_encodings, known_names
        idx = [i for i,n in enumerate(known_names) if n!=name]
        known_encodings = [known_encodings[i] for i in idx]
        known_names     = [known_names[i] for i in idx]
        with open("encodings.pkl","wb") as f: pickle.dump((known_encodings,known_names),f)
        return jsonify({"success":True})
    return jsonify({"error":"User not found"}),404

@app.route("/register_face",methods=["POST"])
def register_face():
    data = request.json
    name = data.get("name","").strip()
    image_data = data.get("image","")
    if not name or not image_data: return jsonify({"error":"Invalid"}),400
    if "," in image_data: image_data = image_data.split(",")[1]
    image_bytes = base64.b64decode(image_data)
    folder = os.path.join("dataset",name)
    os.makedirs(folder,exist_ok=True)
    count = len([f for f in os.listdir(folder) if f.lower().endswith('.jpg')])
    with open(os.path.join(folder,f"{count+1}.jpg"),"wb") as f: f.write(image_bytes)
    return jsonify({"message":"saved","count":count+1})

@app.route("/finalize_registration",methods=["POST"])
def finalize_registration():
    if encoding_status["running"]: return jsonify({"message":"already_running"})
    encoding_status["done"] = False
    threading.Thread(target=_encode_faces_thread,daemon=True).start()
    return jsonify({"message":"started"})

@app.route("/rebuild_encodings")
def rebuild_encodings():
    if encoding_status["running"]: return jsonify({"message":"already_running"})
    encoding_status["done"] = False
    threading.Thread(target=_encode_faces_thread,daemon=True).start()
    return jsonify({"message":"started"})

@app.route("/encoding_status")
def get_encoding_status():
    return jsonify(encoding_status)

@app.route("/clear_logs",methods=["POST"])
def clear_logs():
    if os.path.exists("logs.txt"): open("logs.txt","w").close()
    return jsonify({"success":True})

# =============================================================
# STARTUP
# =============================================================
if __name__ == "__main__":
    threading.Thread(target=load_yolo,  daemon=True).start()
    threading.Thread(target=load_dlib,  daemon=True).start()
    time.sleep(1.5)

    threading.Thread(target=face_worker,            daemon=True).start()
    threading.Thread(target=drowsy_and_pose_worker, daemon=True).start()
    threading.Thread(target=threat_worker,          daemon=True).start()
    threading.Thread(target=frame_dispatch,         daemon=True).start()

    print("🚀 All workers started — running on http://127.0.0.1:5000")
    app.run(debug=False, threaded=True, use_reloader=False)