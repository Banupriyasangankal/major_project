class PotholeDetector:
    """YOLO detector for potholes and manholes."""

    def __init__(self, checkpoint_path):
        from ultralytics import YOLO

        self.name = "pothole"
        self.model = YOLO(str(checkpoint_path))

        print(f"Pothole model loaded: {checkpoint_path}")
        print(f"Classes: {self.model.names}")

    def predict(self, image):
        results = self.model.predict(
            source=image,
            device="cpu",
            conf=0.25,
            verbose=False
        )

        output = []

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                cls = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                bbox = box.xyxy[0].cpu().tolist()

                label = result.names.get(cls, str(cls))

                output.append({
                    "type": "pothole",
                    "label": str(label),
                    "confidence": confidence,
                    "bbox": [float(v) for v in bbox]
                })

        return output
