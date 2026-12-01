import time

import json
import base64
import cv2
import numpy as np
import torch

# CPU performance optimization
# Configure PyTorch before loading the detection models.
torch.set_num_threads(4)

from datetime import datetime, timezone
from pathlib import Path
import uuid
import subprocess

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    WebSocket,
    WebSocketDisconnect,
    Depends,
    HTTPException,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from .config import (
    CORS_ORIGINS,
    MAX_UPLOAD_MB,
    VIDEO_FRAME_STRIDE,
    UPLOAD_DIR,
)
from .database import Base, engine as db_engine, get_db, SessionLocal
from .models import DetectionSession, Detection, Alert
from .detectors.engine import engine as detector_engine
from .annotation import annotate_image


# Create upload directory if it does not exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# Create database tables
Base.metadata.create_all(bind=db_engine)


# Initialize FastAPI
app = FastAPI(
    title="Road Safety Detection API",
    version="1.0.0"
)


# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Serve generated videos through /uploads
app.mount(
    "/uploads",
    StaticFiles(directory=str(UPLOAD_DIR)),
    name="uploads",
)


# Convert detection data into JSON-compatible format
def serialize_detection(d):
    return {
        "type": d.get("type"),
        "label": d.get("label"),
        "confidence": d.get("confidence"),
        "bbox": d.get("bbox"),
    }


# Save detection results in the database
def save_session(db, input_type, source_name, detections, frame_index=None):
    session = DetectionSession(
        input_type=input_type,
        source_name=source_name,
        status="completed",
        ended_at=datetime.now(timezone.utc),
    )

    db.add(session)
    db.flush()

    for detection in detections:
        bbox = detection.get("bbox") or [None, None, None, None]

        row = Detection(
            session_id=session.id,
            detection_type=detection.get("type", "unknown"),
            label=detection.get("label", "detection"),
            confidence=detection.get("confidence"),
            x1=bbox[0],
            y1=bbox[1],
            x2=bbox[2],
            y2=bbox[3],
            frame_index=detection.get("frame_index", frame_index),
        )

        db.add(row)

        db.add(
            Alert(
                session_id=session.id,
                severity="warning",
                message=(
                    f"{detection.get('type')}: "
                    f"{detection.get('label')} detected"
                ),
            )
        )

    db.commit()

    return session.id


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "road-safety-api",
        "models": "configured",
        "pytorch_cpu_threads": torch.get_num_threads(),
    }


# --------------------------------------------------
# IMAGE DETECTION
# --------------------------------------------------

@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    # Read uploaded image
    raw = await file.read()

    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large")

    # Convert uploaded bytes into an OpenCV image
    arr = np.frombuffer(raw, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image",
        )

    # Run all four detection models
    detections, meta = detector_engine.predict(image)

    # Draw lane markings, obstacle boxes and pothole boxes
    annotated = annotate_image(
        image,
        detections,
        lane_mask=detector_engine.lane.last_mask,
    )

    # Encode the annotated image as JPEG
    success, buffer = cv2.imencode(".jpg", annotated)

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Could not generate annotated image",
        )

    # Convert JPEG image into Base64
    annotated_base64 = base64.b64encode(buffer).decode("utf-8")

    # Save detection results in database
    session_id = save_session(
        db,
        "image",
        file.filename,
        detections,
    )

    # Return detection results and annotated image
    return {
        "session_id": session_id,
        "input_type": "image",
        "detections": [
            serialize_detection(detection)
            for detection in detections
        ],
        "annotated_image": annotated_base64,
        "meta": meta,
    }


# --------------------------------------------------
# VIDEO DETECTION WITH ANNOTATED VIDEO EXPORT
# --------------------------------------------------

@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    raw = await file.read()

    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large")

    # Generate unique filenames so existing videos are not overwritten
    video_id = uuid.uuid4().hex

    original_suffix = Path(file.filename or "").suffix.lower()

    if not original_suffix:
        original_suffix = ".mp4"

    temp_video = UPLOAD_DIR / f"input_{video_id}{original_suffix}"
    output_video = UPLOAD_DIR / f"annotated_{video_id}.mp4"

    # Save uploaded video temporarily
    temp_video.write_bytes(raw)

    cap = cv2.VideoCapture(str(temp_video))

    if not cap.isOpened():
        temp_video.unlink(missing_ok=True)

        raise HTTPException(
            status_code=400,
            detail="Could not read uploaded video",
        )

    # Read video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Use a fallback FPS if the source does not report a valid value
    if fps <= 0 or not np.isfinite(fps):
        fps = 25.0

    if width <= 0 or height <= 0:
        cap.release()
        temp_video.unlink(missing_ok=True)

        raise HTTPException(
            status_code=400,
            detail="Invalid video dimensions",
        )

    # Create MP4 video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_video),
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        temp_video.unlink(missing_ok=True)
        output_video.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Could not create annotated video. Check video codec support.",
        )

    all_detections = []

    frame_index = 0
    frames_processed = 0

    inference_time = 0.0
    annotation_time = 0.0
    video_write_time = 0.0

    # Keep the most recent detections between inference frames
    current_detections = []
    current_lane_mask = None

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            # Run the models at the configured frame interval
            if frame_index % VIDEO_FRAME_STRIDE == 0:

                inference_start = time.perf_counter()
                detections, _ = detector_engine.predict(frame)
                inference_time += time.perf_counter() - inference_start

                current_detections = detections

                # Preserve the lane mask until the next inference frame
                lane_mask = detector_engine.lane.last_mask

                current_lane_mask = (
                    lane_mask.copy()
                    if lane_mask is not None
                    else None
                )

                frames_processed += 1

                # Store detections with their original frame number
                all_detections.extend(
                    [
                        {
                            **detection,
                            "frame_index": frame_index,
                        }
                        for detection in detections
                    ]
                )

            # Annotate every frame using the latest available detections
            annotation_start = time.perf_counter()
            annotated_frame = annotate_image(
                frame,
                current_detections,
                lane_mask=current_lane_mask,
            )
            annotation_time += time.perf_counter() - annotation_start

            # Write the annotated frame to the output video
            write_start = time.perf_counter()
            writer.write(annotated_frame)
            video_write_time += time.perf_counter() - write_start

            frame_index += 1

    except Exception:
        output_video.unlink(missing_ok=True)
        raise

    finally:
        cap.release()
        writer.release()
        temp_video.unlink(missing_ok=True)

    # Check whether the annotated video was generated successfully
    if not output_video.exists() or output_video.stat().st_size == 0:
        output_video.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Annotated video generation failed",
        )

    # Convert the annotated video to H.264 for browser-compatible playback.
    # OpenCV's mp4v output may not play in browsers such as Chrome.
    h264_video = output_video.with_name(
        f"{output_video.stem}_h264.mp4"
    )

    ffmpeg_start = time.perf_counter()

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i", str(output_video),
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-an",
                str(h264_video),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

        if not h264_video.exists() or h264_video.stat().st_size == 0:
            raise RuntimeError("FFmpeg produced an empty video file")

        # Replace the original only after the H.264 file is complete.
        h264_video.replace(output_video)

    except FileNotFoundError:
        h264_video.unlink(missing_ok=True)
        output_video.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="FFmpeg is not installed or is not available in PATH.",
        )

    except subprocess.CalledProcessError as exc:
        h264_video.unlink(missing_ok=True)
        output_video.unlink(missing_ok=True)
        error_message = (exc.stderr or "")[-1000:]
        raise HTTPException(
            status_code=500,
            detail=(
                "Could not convert annotated video to browser-compatible "
                f"H.264: {error_message}"
            ),
        )

    except RuntimeError as exc:
        h264_video.unlink(missing_ok=True)
        output_video.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Could not create browser-compatible video: {exc}",
        )

    ffmpeg_time = time.perf_counter() - ffmpeg_start

    print("\n========== VIDEO PROCESSING TIMING ==========")
    print(f"Model inference:  {inference_time:.2f} seconds")
    print(f"Frame annotation: {annotation_time:.2f} seconds")
    print(f"Video writing:    {video_write_time:.2f} seconds")
    print(f"FFmpeg encoding:  {ffmpeg_time:.2f} seconds")
    print("=============================================\n")
    with open("app/video_timing.log", "a") as log:
        log.write(
            f"Frames processed: {frames_processed}\n"
            f"Model inference: {inference_time:.2f} seconds\n"
            f"Frame annotation: {annotation_time:.2f} seconds\n"
            f"Video writing: {video_write_time:.2f} seconds\n"
            f"FFmpeg encoding: {ffmpeg_time:.2f} seconds\n"
            "---------------------------------------------\n"
        )


    # Save video detection results in the database
    session_id = save_session(
        db,
        "video",
        file.filename,
        all_detections,
    )

    # URL used by the frontend to play the annotated video
    annotated_video_url = f"/uploads/{output_video.name}"

    return {
        "session_id": session_id,
        "input_type": "video",
        "frames_processed": frames_processed,
        "total_frames": frame_index,
        "detections": [
            serialize_detection(detection)
            for detection in all_detections
        ],
        "annotated_video_url": annotated_video_url,
        "meta": {
            "message": "Annotated video generated successfully.",
            "note": (
                f"Detection runs every {VIDEO_FRAME_STRIDE} frames. "
                "The latest detections are displayed between inference frames."
            ),
        },
    }


# --------------------------------------------------
# LIVE CAMERA DETECTION
# --------------------------------------------------

@app.websocket("/ws/live")
async def live_socket(ws: WebSocket):
    await ws.accept()

    db = SessionLocal()
    live_session = None
    frame_index = 0
    last_saved_at = 0.0

    try:
        # Create one history session for this camera connection
        live_session = DetectionSession(
            input_type="live",
            source_name="live_camera",
            status="processing",
        )
        db.add(live_session)
        db.commit()
        db.refresh(live_session)

        while True:
            data = await ws.receive_bytes()

            arr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

            if frame is None:
                await ws.send_text(
                    json.dumps({"error": "Invalid frame"})
                )
                continue

            frame_index += 1

            # Run all detection models
            detections, meta = detector_engine.predict(frame)

            # Experimental camera-centre lane-drift estimate
            lane_drift = detector_engine.lane.estimate_lane_drift()
            meta["lane_drift"] = lane_drift

            # Save actual detections and warnings every 2 seconds
            current_time = time.monotonic()

            has_lane_warning = (
                lane_drift is not None
                and lane_drift.get("status") == "possible_lane_drift"
            )

            if (
                (detections or has_lane_warning)
                and current_time - last_saved_at >= 2.0
            ): 
                try:
                    for detection in detections:
                        bbox = detection.get("bbox") or [
                            None, None, None, None
                        ]

                        detection_type = detection.get(
                            "type", "unknown"
                        )
                        label = detection.get(
                            "label", "detection"
                        )

                        db.add(Detection(
                            session_id=live_session.id,
                            detection_type=detection_type,
                            label=label,
                            confidence=detection.get("confidence"),
                            x1=bbox[0],
                            y1=bbox[1],
                            x2=bbox[2],
                            y2=bbox[3],
                            frame_index=frame_index,
                        ))

                        # Only actual obstacle and pothole detections
                        # create warning records.
                        category = str(detection_type).lower()

                        if (
                            "obstacle" in category
                            or "pothole" in category
                        ):
                            db.add(Alert(
                                session_id=live_session.id,
                                severity="warning",
                                message=f"{detection_type}: {label} detected",
                            ))

                    if has_lane_warning:
                        db.add(Alert(
                            session_id=live_session.id,
                            severity="warning",
                            message=(
                                "lane_drift: possible camera-centre "
                                "offset detected (experimental)"
                            ),
                        ))

                    db.commit()
                    last_saved_at = current_time

                except Exception as db_error:
                    db.rollback()
                    print(
                        "Live detection database save failed:",
                        db_error,
                    )

            # Annotate the camera frame
            annotated = annotate_image(
                frame,
                detections,
                lane_mask=detector_engine.lane.last_mask,
            )

            success, buffer = cv2.imencode(".jpg", annotated)

            if not success:
                await ws.send_text(
                    json.dumps({
                        "error": "Could not encode annotated frame"
                    })
                )
                continue

            annotated_base64 = base64.b64encode(
                buffer
            ).decode("utf-8")

            response = {
                "detections": [
                    serialize_detection(detection)
                    for detection in detections
                ],
                "annotated_image": annotated_base64,
                "meta": meta,
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
            }

            await ws.send_text(json.dumps(response))

    except WebSocketDisconnect:
        print("Live camera disconnected.")

    finally:
        if live_session is not None:
            try:
                live_session.status = "completed"
                live_session.ended_at = datetime.now(timezone.utc)
                db.commit()
            except Exception as db_error:
                db.rollback()
                print("Could not close live session:", db_error)

        db.close()


# --------------------------------------------------
# DETECTION HISTORY
# --------------------------------------------------

@app.get("/api/sessions")
def sessions(
    limit: int = 50,
    db: Session = Depends(get_db),
):
    rows = (
        db.query(DetectionSession)
        .order_by(DetectionSession.id.desc())
        .limit(min(limit, 200))
        .all()
    )

    return [
        {
            "id": session.id,
            "input_type": session.input_type,
            "source_name": session.source_name,
            "started_at": (
                session.started_at.isoformat()
                if session.started_at
                else None
            ),
            "status": session.status,
            "detection_count": len(session.detections),
        }
        for session in rows
    ]


@app.get("/api/sessions/{session_id}")
def session_detail(
    session_id: int,
    db: Session = Depends(get_db),
):
    session = db.get(DetectionSession, session_id)

    if not session:
        raise HTTPException(
            status_code=404,
            detail="Session not found",
        )

    return {
        "id": session.id,
        "input_type": session.input_type,
        "source_name": session.source_name,
        "detections": [
            {
                "type": detection.detection_type,
                "label": detection.label,
                "confidence": detection.confidence,
                "bbox": [
                    detection.x1,
                    detection.y1,
                    detection.x2,
                    detection.y2,
                ],
            }
            for detection in session.detections
        ],
    }


@app.get("/api/alerts")
def recent_alerts(
    limit: int = 20,
    db: Session = Depends(get_db),
):
    alerts = (
        db.query(Alert)
        .filter(
            Alert.message.ilike("%obstacle%")
            | Alert.message.ilike("%pothole%")
            | Alert.message.ilike("%lane_drift%")
        )
        .order_by(Alert.created_at.desc())
        .limit(min(limit, 100))
        .all()
    )

    return [
        {
            "id": alert.id,
            "session_id": alert.session_id,
            "severity": alert.severity,
            "message": alert.message,
            "created_at": (
                alert.created_at.isoformat()
                if alert.created_at else None
            ),
        }
        for alert in alerts
    ]


# --------------------------------------------------
# DASHBOARD SUMMARY
# --------------------------------------------------

@app.get("/api/dashboard/summary")
def summary(db: Session = Depends(get_db)):
    total_sessions = db.query(DetectionSession).count()
    total_detections = db.query(Detection).count()

    by_type = {}

    rows = db.query(
        Detection.detection_type,
        Detection.id,
    ).all()

    for row in rows:
        detection_type = row[0]

        by_type[detection_type] = (
            by_type.get(detection_type, 0) + 1
        )

    return {
        "sessions": total_sessions,
        "detections": total_detections,
        "by_type": by_type,
    }
