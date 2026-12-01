# Road Safety Detection System — Project Context

## Project purpose
Academic road-safety detection prototype with a React dashboard, FastAPI backend,
trained computer-vision models, PostgreSQL storage, and live camera support.

## Current verified environment
- OS environment: Ubuntu on WSL2
- Python: 3.12.3
- Node.js: 22.23.5
- npm: 10.9.9
- Docker: 29.9.3
- Docker Compose: 5.7.0
- Python virtual environment: ~/road-safety-venv
- PyTorch: 2.15.0
- Torchvision: 0.29.2
- Ultralytics: 8.4.121
- Full installed Python package list: backend/requirements-working-environment.txt

## Project structure
- backend/: FastAPI application and inference services
- backend/app/main.py: API and WebSocket application
- backend/app/config.py: database, model paths and application configuration
- backend/app/database.py: SQLAlchemy database engine/session
- backend/app/models.py: database models
- backend/app/detectors/: lane, obstacle, pothole and detector engine code
- backend/requirements.txt: application Python dependencies
- backend/requirements-working-environment.txt: frozen current environment
- frontend/: React + Vite user interface
- frontend/src/App.jsx: main dashboard UI
- frontend/src/style.css: dashboard styling
- database/schema.sql: database schema reference
- teammate-models/: active trained model checkpoints
- docker-compose.yml: PostgreSQL 16 service definition

## Active trained models
The current backend/app/config.py uses these paths:
- ../teammate-models/best_dynamic_model_FIXED.pt
- ../teammate-models/best_static_model_FIXED.pt
- ../teammate-models/lane_best_FIXED.pt
- ../teammate-models/pothole_best.pt

Keep teammate-models/ beside backend/. Do not rename these files without
updating backend/app/config.py. Other checkpoint files in the repository may
not be used by the active configuration.

## Technologies and responsibilities
- FastAPI + Uvicorn: backend HTTP API and application server
- React: dashboard interface
- Vite: frontend development server and build tool
- OpenCV: image, video and camera frame handling
- PyTorch: neural-network model execution
- Ultralytics: YOLO model support
- SQLAlchemy: Python database ORM
- PostgreSQL: persistent detection/session/alert storage
- Docker Compose: repeatable PostgreSQL service
- WebSockets: continuous live-camera communication
- Android IP Webcam: phone camera stream over local Wi-Fi/hotspot

## Verified local run configuration
Project root:
  /mnt/c/project/road_safety_detection_system

Database:
  docker compose up -d
  docker compose ps
PostgreSQL container:
  road-safety-postgres
  PostgreSQL 16
  port 5432

Backend terminal:
  cd /mnt/c/project/road_safety_detection_system/backend
  source ~/road-safety-venv/bin/activate
  uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

Frontend terminal:
  cd /mnt/c/project/road_safety_detection_system/frontend
  npm run dev -- --host 0.0.0.0 --port 5180 --strictPort

Browser:
  http://localhost:5180
API docs:
  http://localhost:8000/docs
WebSocket endpoint:
  /ws/live

Stop backend/frontend with Ctrl+C. Stop database from project root with:
  docker compose stop
Start database again with:
  docker compose up -d

## Implemented and tested features
- Image detection with annotated output
- Recorded video detection and annotated video playback
- Laptop/PC live camera option
- Android IP Webcam live camera option
- Live detection boxes and labels
- WebSocket live inference
- Detection sessions and detection records saved to PostgreSQL
- Obstacle and pothole alert records
- Dashboard summary and session/alert data APIs
- Frontend production build completed successfully during project verification
- Backend Python syntax compilation completed successfully during project verification

## Android phone camera
Laptop and phone must be connected to the same Wi-Fi network or phone hotspot.
Start the IP Webcam server on Android and use its current IP address in the UI.
Typical stream URL format:
  http://PHONE_IP:8080/video
The phone IP may change after reconnecting. Do not rely on an old IP address.

## Important limitations and presentation notes
- This is an academic prototype, not a certified safety-critical driving system.
- It does not control steering, brakes, throttle or vehicle systems.
- Lane-drift estimation is experimental: it estimates camera position relative
  to detected lane boundaries. Synthetic-mask tests checked the calculation,
  but do not prove real-world lane-departure reliability.
- Do not present the lane-drift estimate as a validated lane departure warning.
- Model accuracy, false positives/negatives, lighting sensitivity and latency
  require further systematic evaluation.

## Configuration and privacy
- Never share the real .env file or database passwords.
- Share .env.example as a template only.
- Backend model paths are defined in backend/app/config.py.
- The root README.md contains older setup/model/port notes in places. Use the
  current configuration and the verified run commands in this context file.

## Packaging notes
Preserve backend/, frontend/, database/, teammate-models/, docker-compose.yml,
.env.example, and the project documentation. Exclude .env, virtual environments,
node_modules, build output, caches, and generated upload videos.
