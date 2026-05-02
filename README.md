# 🛡️ Driver Safety Monitoring System

> Real-time AI-powered driver monitoring system with face recognition, drowsiness detection, head pose estimation, fatigue scoring, and weapon/threat detection — built with Flask, OpenCV, dlib, face_recognition, and YOLOv8.
# 🛡️ Driver Safety Monitoring System

> Real-time AI-powered driver monitoring system with face recognition, drowsiness detection, head pose estimation, fatigue scoring, and weapon/threat detection — built with Flask, OpenCV, dlib, face_recognition, and YOLOv8.

## ✨ Features

| Feature | Description |
|---|---|
| 🪪 **Face Recognition** | Identifies registered drivers in real-time using `face_recognition` (dlib HOG) |
| 😴 **Drowsiness Detection** | Eye Aspect Ratio (EAR) via 68-point dlib landmarks — alerts after 15 consecutive low-EAR frames |
| 👁️ **Blink Rate Monitoring** | Counts blinks per minute — abnormal rate (< 8 or > 25/min) contributes to fatigue score |
| 🧭 **Head Pose Estimation** | Yaw/pitch estimation via `solvePnP` — triggers distraction alert if driver looks away > 20° |
| 🧠 **Fatigue Score (0–100)** | Custom composite index: EAR deviation + blink rate + session uptime → LOW / MODERATE / HIGH risk |
| 🔫 **Threat Detection** | YOLOv8n detects knives, scissors, firearms in real-time at 320×240 for maximum speed |
| 📊 **Live Web Dashboard** | Flask MJPEG stream with session stats, recent access log, EAR gauge, and alert banners |
| 🔔 **Audio Alerts** | Web Audio API beeps — different tones for drowsiness vs threat events |
| 📋 **Access Logs** | All recognition events timestamped and stored in `logs.txt`, viewable in `/logs` page |
| 👤 **User Management** | Register new drivers via webcam capture, delete users, view enrolled face count |

---

## 🏗️ Architecture

```
Camera (CSI / USB)
    │
    ▼
CameraStream thread  ──────────────────────────────────────────┐
    │                                                           │
    ├──[every 3rd frame]──▶  face_worker thread                │
    │                         face_recognition (50% scale)     │
    │                         → face_result_buf                │
    │                                                           │
    ├──[every 2nd frame]──▶  drowsy_and_pose_worker thread     │
    │                         dlib EAR + solvePnP head pose    │
    │                         → drowsy_result_buf              │
    │                         → head_pose_buf                  │
    │                         → blink_result_buf               │
    │                                                           │
    └──[continuous]────────▶  threat_worker thread             │
                              YOLOv8n @ 320×240                │
                              → threat_result_buf              │
                                                               │
MJPEG stream thread  ◀─── reads all buffers, only DRAWS ───────┘
Flask /video route        never blocks on detection
```

All detection runs in dedicated background threads. The MJPEG stream thread only reads pre-computed results and draws overlays — this is what keeps the video smooth even while YOLO is running.

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/driver-safety-monitor.git
cd driver-safety-monitor
```

### 2. Create virtual environment

```bash
python -m venv env
# Windows
env\Scripts\activate
# Linux / macOS
source env/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download dlib landmark model (required for drowsiness)

```bash
# Option A — Python one-liner (no extra tools needed)
python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/italojs/facial-landmarks-recognition/raw/master/shape_predictor_68_face_landmarks.dat', 'shape_predictor_68_face_landmarks.dat'); print('Done!')"

# Option B — if you have the .bz2 file
python -c "import bz2; open('shape_predictor_68_face_landmarks.dat','wb').write(bz2.open('shape_predictor_68_face_landmarks.dat.bz2').read())"
```

Place `shape_predictor_68_face_landmarks.dat` in the project root.

### 5. YOLOv8 model

Downloaded automatically on first run (`yolov8n.pt` ~6 MB). No manual step needed.

### 6. Run

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## 📁 Project Structure

```
driver-safety-monitor/
├── app.py                              # Main Flask app — all detection logic
├── requirements.txt
├── encodings.pkl                       # Auto-generated face encodings
├── logs.txt                            # Auto-generated access log
├── shape_predictor_68_face_landmarks.dat  # dlib model (download separately)
├── yolov8n.pt                          # YOLOv8 nano (auto-downloaded)
├── dataset/                            # Registered driver face images
│   └── Driver_Name/
│       ├── 1.jpg
│       ├── 2.jpg
│       └── ...
├── templates/
│   ├── index.html                      # Main dashboard
│   ├── register.html                   # Register new driver
│   ├── users.html                      # Manage registered drivers
│   └── logs.html                       # Full access log viewer
└── static/
    ├── script.js
    └── style.css
```

---

## 🧠 How Each Feature Works

### Face Recognition
Uses `face_recognition` library (dlib HOG model). Frames are downscaled 50% before detection for 4× speed improvement. Euclidean distance threshold of 0.50 used for matching.

### Drowsiness Detection (EAR)
Eye Aspect Ratio formula:
```
EAR = (||p2-p6|| + ||p3-p5||) / (2 × ||p1-p4||)
```
Where p1–p6 are the 6 eye landmark points from dlib's 68-point predictor.
Alert triggers when EAR < 0.25 for 15+ consecutive frames (~0.5 seconds).

### Fatigue Score (Custom)
A composite 0–100 risk index not available in any pretrained model:
```
Score = EAR_component (max 40pts)
      + Blink_rate_component (max 30pts)   ← <8/min = microsleeps
      + Time_on_task (max 20pts)            ← fatigue grows with session
      + Drowsy_flag (10pts)
```
Levels: LOW (0–29) | MODERATE (30–59) | HIGH (60–100)

### Head Pose Estimation
Uses OpenCV `solvePnP` with a 3D face model and 6 dlib landmarks (nose tip, chin, eye corners, mouth corners). Yaw > 20° or pitch > 15° triggers a distraction alert.

### Threat Detection
YOLOv8n runs on frames downscaled to 320×240. Confidence threshold 0.35. Detected objects are scaled back to original frame coordinates for bounding box overlay. Runs in a tight continuous loop for minimum latency.

---

## 🖥️ Dashboard Pages

| Route | Description |
|---|---|
| `/` | Live dashboard — camera feed, fatigue score, EAR gauge, head pose, threat list |
| `/register` | Register a new driver (captures 20+ face images via webcam) |
| `/users` | View and delete registered drivers |
| `/logs` | Full access log with search, filter by granted/denied, stats |
| `/video` | Raw MJPEG stream |
| `/alert_status` | JSON API — current drowsy/threat/EAR/fatigue state (polled by dashboard) |
| `/known_count` | JSON — number of enrolled faces |
| `/rebuild_encodings` | Re-encode all faces in dataset/ |

---

## ⚙️ Configuration

Edit these constants in `app.py`:

```python
EAR_THRESHOLD      = 0.25   # Lower = less sensitive to drowsiness
EAR_CONSEC_FRAMES  = 15     # Frames before drowsy alert fires
LOG_COOLDOWN       = 3      # Seconds between duplicate log entries
FACE_DISTANCE_THR  = 0.50   # Face match threshold (lower = stricter)
YOLO_CONF          = 0.35   # Threat detection confidence (lower = more sensitive)
```

---

## 🍓 Raspberry Pi Deployment

### Hardware needed
- Raspberry Pi 4 (4GB RAM recommended)
- Pi Camera Module v2 (CSI — faster than USB)
- 12V → USB-C car adapter (5V 3A minimum)
- Piezo buzzer on GPIO pin 18 (optional hardware alert)

### Pi-specific setup

```bash
# Install picamera2 for CSI camera
sudo apt install python3-picamera2

# Install gunicorn for production server
pip install gunicorn

# Run
gunicorn -w 1 -b 0.0.0.0:5000 app:app
```

### Auto-start on boot

```bash
sudo nano /etc/systemd/system/driver_safety.service
```

```ini
[Unit]
Description=Driver Safety Monitor
After=network.target

[Service]
ExecStart=/home/pi/env/bin/gunicorn -w 1 -b 0.0.0.0:5000 app:app
WorkingDirectory=/home/pi/driver-safety-monitor
Restart=always
User=pi

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable driver_safety
sudo systemctl start driver_safety
```

### Speed tip
Add a **Coral USB Accelerator** (`~₹3,500`) and use `yolov8n_edgetpu.tflite` — gives ~10× faster YOLO inference on Pi.

---

## 📦 Requirements

```
flask
face_recognition
opencv-python
numpy
Pillow
scipy
dlib
ultralytics
```

---

## 🛣️ Roadmap

- [ ] Picamera2 integration for CSI camera on Raspberry Pi
- [ ] GPIO buzzer hardware alert
- [ ] Custom in-car dataset training for improved in-vehicle face angles
- [ ] Yawn detection via Mouth Aspect Ratio (MAR)
- [ ] SMS/WhatsApp alert via Twilio on critical fatigue score

---

## 🤝 Contributing

Pull requests welcome. For major changes, open an issue first.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👨‍💻 Author

**Shashi** — Final Year B.Tech Project  
Built with Python, Flask, OpenCV, dlib, face_recognition, and YOLOv8.

## ✨ Features

| Feature | Description |
|---|---|
| 🪪 **Face Recognition** | Identifies registered drivers in real-time using `face_recognition` (dlib HOG) |
| 😴 **Drowsiness Detection** | Eye Aspect Ratio (EAR) via 68-point dlib landmarks — alerts after 15 consecutive low-EAR frames |
| 👁️ **Blink Rate Monitoring** | Counts blinks per minute — abnormal rate (< 8 or > 25/min) contributes to fatigue score |
| 🧭 **Head Pose Estimation** | Yaw/pitch estimation via `solvePnP` — triggers distraction alert if driver looks away > 20° |
| 🧠 **Fatigue Score (0–100)** | Custom composite index: EAR deviation + blink rate + session uptime → LOW / MODERATE / HIGH risk |
| 🔫 **Threat Detection** | YOLOv8n detects knives, scissors, firearms in real-time at 320×240 for maximum speed |
| 📊 **Live Web Dashboard** | Flask MJPEG stream with session stats, recent access log, EAR gauge, and alert banners |
| 🔔 **Audio Alerts** | Web Audio API beeps — different tones for drowsiness vs threat events |
| 📋 **Access Logs** | All recognition events timestamped and stored in `logs.txt`, viewable in `/logs` page |
| 👤 **User Management** | Register new drivers via webcam capture, delete users, view enrolled face count |

---

## 🏗️ Architecture

```
Camera (CSI / USB)
    │
    ▼
CameraStream thread  ──────────────────────────────────────────┐
    │                                                           │
    ├──[every 3rd frame]──▶  face_worker thread                │
    │                         face_recognition (50% scale)     │
    │                         → face_result_buf                │
    │                                                           │
    ├──[every 2nd frame]──▶  drowsy_and_pose_worker thread     │
    │                         dlib EAR + solvePnP head pose    │
    │                         → drowsy_result_buf              │
    │                         → head_pose_buf                  │
    │                         → blink_result_buf               │
    │                                                           │
    └──[continuous]────────▶  threat_worker thread             │
                              YOLOv8n @ 320×240                │
                              → threat_result_buf              │
                                                               │
MJPEG stream thread  ◀─── reads all buffers, only DRAWS ───────┘
Flask /video route        never blocks on detection
```

All detection runs in dedicated background threads. The MJPEG stream thread only reads pre-computed results and draws overlays — this is what keeps the video smooth even while YOLO is running.

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/driver-safety-monitor.git
cd driver-safety-monitor
```

### 2. Create virtual environment

```bash
python -m venv env
# Windows
env\Scripts\activate
# Linux / macOS
source env/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download dlib landmark model (required for drowsiness)

```bash
# Option A — Python one-liner (no extra tools needed)
python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/italojs/facial-landmarks-recognition/raw/master/shape_predictor_68_face_landmarks.dat', 'shape_predictor_68_face_landmarks.dat'); print('Done!')"

# Option B — if you have the .bz2 file
python -c "import bz2; open('shape_predictor_68_face_landmarks.dat','wb').write(bz2.open('shape_predictor_68_face_landmarks.dat.bz2').read())"
```

Place `shape_predictor_68_face_landmarks.dat` in the project root.

### 5. YOLOv8 model

Downloaded automatically on first run (`yolov8n.pt` ~6 MB). No manual step needed.

### 6. Run

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## 📁 Project Structure

```
driver-safety-monitor/
├── app.py                              # Main Flask app — all detection logic
├── requirements.txt
├── encodings.pkl                       # Auto-generated face encodings
├── logs.txt                            # Auto-generated access log
├── shape_predictor_68_face_landmarks.dat  # dlib model (download separately)
├── yolov8n.pt                          # YOLOv8 nano (auto-downloaded)
├── dataset/                            # Registered driver face images
│   └── Driver_Name/
│       ├── 1.jpg
│       ├── 2.jpg
│       └── ...
├── templates/
│   ├── index.html                      # Main dashboard
│   ├── register.html                   # Register new driver
│   ├── users.html                      # Manage registered drivers
│   └── logs.html                       # Full access log viewer
└── static/
    ├── script.js
    └── style.css
```

---

## 🧠 How Each Feature Works

### Face Recognition
Uses `face_recognition` library (dlib HOG model). Frames are downscaled 50% before detection for 4× speed improvement. Euclidean distance threshold of 0.50 used for matching.

### Drowsiness Detection (EAR)
Eye Aspect Ratio formula:
```
EAR = (||p2-p6|| + ||p3-p5||) / (2 × ||p1-p4||)
```
Where p1–p6 are the 6 eye landmark points from dlib's 68-point predictor.
Alert triggers when EAR < 0.25 for 15+ consecutive frames (~0.5 seconds).

### Fatigue Score (Custom)
A composite 0–100 risk index not available in any pretrained model:
```
Score = EAR_component (max 40pts)
      + Blink_rate_component (max 30pts)   ← <8/min = microsleeps
      + Time_on_task (max 20pts)            ← fatigue grows with session
      + Drowsy_flag (10pts)
```
Levels: LOW (0–29) | MODERATE (30–59) | HIGH (60–100)

### Head Pose Estimation
Uses OpenCV `solvePnP` with a 3D face model and 6 dlib landmarks (nose tip, chin, eye corners, mouth corners). Yaw > 20° or pitch > 15° triggers a distraction alert.

### Threat Detection
YOLOv8n runs on frames downscaled to 320×240. Confidence threshold 0.35. Detected objects are scaled back to original frame coordinates for bounding box overlay. Runs in a tight continuous loop for minimum latency.

---

## 🖥️ Dashboard Pages

| Route | Description |
|---|---|
| `/` | Live dashboard — camera feed, fatigue score, EAR gauge, head pose, threat list |
| `/register` | Register a new driver (captures 20+ face images via webcam) |
| `/users` | View and delete registered drivers |
| `/logs` | Full access log with search, filter by granted/denied, stats |
| `/video` | Raw MJPEG stream |
| `/alert_status` | JSON API — current drowsy/threat/EAR/fatigue state (polled by dashboard) |
| `/known_count` | JSON — number of enrolled faces |
| `/rebuild_encodings` | Re-encode all faces in dataset/ |

---

## ⚙️ Configuration

Edit these constants in `app.py`:

```python
EAR_THRESHOLD      = 0.25   # Lower = less sensitive to drowsiness
EAR_CONSEC_FRAMES  = 15     # Frames before drowsy alert fires
LOG_COOLDOWN       = 3      # Seconds between duplicate log entries
FACE_DISTANCE_THR  = 0.50   # Face match threshold (lower = stricter)
YOLO_CONF          = 0.35   # Threat detection confidence (lower = more sensitive)
```

---

## 🍓 Raspberry Pi Deployment

### Hardware needed
- Raspberry Pi 4 (4GB RAM recommended)
- Pi Camera Module v2 (CSI — faster than USB)
- 12V → USB-C car adapter (5V 3A minimum)
- Piezo buzzer on GPIO pin 18 (optional hardware alert)

### Pi-specific setup

```bash
# Install picamera2 for CSI camera
sudo apt install python3-picamera2

# Install gunicorn for production server
pip install gunicorn

# Run
gunicorn -w 1 -b 0.0.0.0:5000 app:app
```

### Auto-start on boot

```bash
sudo nano /etc/systemd/system/driver_safety.service
```

```ini
[Unit]
Description=Driver Safety Monitor
After=network.target

[Service]
ExecStart=/home/pi/env/bin/gunicorn -w 1 -b 0.0.0.0:5000 app:app
WorkingDirectory=/home/pi/driver-safety-monitor
Restart=always
User=pi

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable driver_safety
sudo systemctl start driver_safety
```

### Speed tip
Add a **Coral USB Accelerator** (`~₹3,500`) and use `yolov8n_edgetpu.tflite` — gives ~10× faster YOLO inference on Pi.

---

## 📦 Requirements

```
flask
face_recognition
opencv-python
numpy
Pillow
scipy
dlib
ultralytics
```

---

## 🛣️ Roadmap

- [ ] Picamera2 integration for CSI camera on Raspberry Pi
- [ ] GPIO buzzer hardware alert
- [ ] Custom in-car dataset training for improved in-vehicle face angles
- [ ] Yawn detection via Mouth Aspect Ratio (MAR)
- [ ] SMS/WhatsApp alert via Twilio on critical fatigue score

---

## 🤝 Contributing

Pull requests welcome. For major changes, open an issue first.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👨‍💻 Author

**Shashi** 
Built with Python, Flask, OpenCV, dlib, face_recognition, and YOLOv8.
