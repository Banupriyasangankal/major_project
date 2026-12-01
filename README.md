# Road Safety Detection System

A shared Python inference backend with a React dashboard, PostgreSQL persistence, Windows desktop packaging, and a separate Linux/Jetson edge runtime.

## Included integrations

- **Lane model:** exact U-Net architecture and preprocessing from the supplied `road-safety-lane-detection-demo (1).ipynb`. Expected checkpoint key: `model_state_dict`. Input: RGB, resized to 320x256, float32 [0,1], NCHW. Threshold: 0.5.
- **Obstacle model:** Ultralytics YOLO weights supplied by you (`obstacle.pt`).
- **Pothole model:** Ultralytics YOLO weights supplied by you (`pothole.pt`).
- **Database:** PostgreSQL. SQLite is not used as the production database.
- **Frontend:** React + Vite.
- **Windows:** React web UI and FastAPI backend run locally; optional Electron shell is included.
- **Vehicle edge:** FastAPI is not required for camera inference; `edge/run_camera.py` uses OpenCV directly and runs the same detector service on a Jetson/Linux device.

## Important model status

The lane architecture is implemented from your notebook, but the trained `lane_best.pt` weights are not bundled. Copy your actual checkpoint into `backend/models/lane_best.pt`.
The obstacle and pothole weights were not present in the previously supplied lane notebook. Add your own trained YOLO weights as `backend/models/obstacle.pt` and `backend/models/pothole.pt`. Do not rename unrelated weights to these names.

The YOLO adapters are implemented, but the classes detected depend on the labels used to train your model. Review `OBSTACLE_CLASS_NAMES` and `POTHOLE_CLASS_NAMES` in `.env`.

## 1. Requirements

- Python 3.10 or 3.11
- Node.js 20+
- PostgreSQL 15+
- Windows 10/11 for desktop; Ubuntu/JetPack-compatible Linux for Jetson
- NVIDIA GPU is optional on Windows; Jetson uses its installed CUDA/PyTorch stack

## 2. Configure environment

From the project root:

```powershell
copy .env.example .env
```

Edit `.env`. Set a strong `SECRET_KEY`, PostgreSQL credentials, and the model paths. Example local PostgreSQL URL:

```env
DATABASE_URL=postgresql+psycopg://roadguard:change_me@localhost:5432/road_safety
```

Create the PostgreSQL database and user (run in `psql` as an administrator):

```sql
CREATE USER roadguard WITH PASSWORD 'change_me';
CREATE DATABASE road_safety OWNER roadguard;
```

## 3. Install and start backend (Windows PowerShell)

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-windows.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Health endpoint: http://127.0.0.1:8000/api/health
API docs: http://127.0.0.1:8000/docs

If using CPU-only PyTorch, install the CPU wheel from the official PyTorch installation selector before installing the remaining requirements. GPU wheel selection depends on the installed CUDA runtime and driver.

## 4. Start React frontend

Open another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the URL printed by Vite (normally http://localhost:5173).

The frontend sends images to `POST /api/detections/image`. The backend stores a session and individual detections in PostgreSQL and returns an annotated JPEG as base64.

## 5. Add model checkpoints

Place files here:

```text
backend/models/lane_best.pt
backend/models/obstacle.pt
backend/models/pothole.pt
```

Then restart the backend. Missing model files are reported as unavailable; the server still starts so that the API health endpoint and UI can be checked. An unavailable module is not silently represented as a successful detection.

### Lane checkpoint compatibility

The lane class in `backend/app/detectors/lane.py` matches the `DoubleConv` and `UNet` class in your notebook. It loads `checkpoint["model_state_dict"]`. If your checkpoint is a plain state dictionary instead, change the loading line accordingly. The expected checkpoint input is 320x256 and the probability threshold is 0.5.

### YOLO labels

Check your training dataset YAML / `model.names`. Set the `.env` class names to the labels actually present in your trained weights. Confidence thresholds are configurable. A generic COCO model is not a trained pothole detector.

## 6. Windows desktop build

The simplest reliable first release is a local web app (backend + React). For a desktop window:

1. Start the backend separately (or package it with PyInstaller).
2. In `frontend`, run `npm run build`.
3. Install Electron: `npm install`.
4. Run `npm run electron`.
5. For a distributable installer, configure electron-builder in `package.json` and run `npm run dist` after the local API/backend launch strategy is configured.

For a self-contained installer, bundle the backend with PyInstaller and include the model files, then configure Electron to launch that executable. PostgreSQL must be installed locally or hosted on a reachable server. Do not ship database passwords in frontend code.

## 7. Jetson / car edge setup

Use a Jetson-compatible Ubuntu/JetPack image and install the PyTorch build that matches the installed JetPack version. Do not blindly install Windows/PyPI CUDA wheels on Jetson.

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-edge.txt
```

Copy the model files to `backend/models/`, then from project root:

```bash
python edge/run_camera.py --camera 0 --width 1280 --height 720
```

For a USB camera, `--camera 0` is typical; CSI camera pipelines may need a GStreamer pipeline configured for the exact camera and JetPack release. Use `--display` to show the annotated camera view.

For edge logging to PostgreSQL, set `DATABASE_URL` to a reachable database and run the backend schema once (or start the API service). If the vehicle has no network, run a local PostgreSQL instance on the edge device or spool events locally before syncing. The camera script can run without database persistence.

## 8. API

- `GET /api/health` – backend and model availability
- `POST /api/detections/image` – multipart image upload
- `POST /api/detections/video` – multipart recorded video upload (sampled frames)
- `GET /api/history` – recent detection sessions
- `GET /api/history/{session_id}` – one session and detections

## 9. Safety and deployment limits

This is an academic driver-assistance prototype. It displays detections and warnings only. It does not control steering, brakes, throttle, or other vehicle systems. Validate camera placement, latency, lighting, model accuracy, false positives/negatives, thermal behavior, and power supply before any in-vehicle demonstration. Do not use it as a safety-critical driving aid.

## 10. Next integration items

- Copy in the actual three model weights.
- Verify obstacle and pothole class labels and confidence thresholds.
- Test the exact lane checkpoint against sample images from your notebook.
- Add calibration and distance estimation only after camera intrinsics and mounting are measured.
- Perform offline and on-device performance tests before a vehicle demonstration.
