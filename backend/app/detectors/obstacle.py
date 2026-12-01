class ObstacleDetector:
    """YOLO detector for dynamic or static road obstacles."""

    def __init__(self, checkpoint_path, detection_type="obstacle"):
        from ultralytics import YOLO

        self.name = detection_type
        self.detection_type = detection_type
        self.model = YOLO(str(checkpoint_path))

        print(f"{self.name} model loaded: {checkpoint_path}")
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

            names = result.names

            for box in result.boxes:
                cls = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                bbox = box.xyxy[0].cpu().tolist()

                label = names.get(cls, str(cls))

                output.append({
                    "type": self.detection_type,
                    "label": str(label),
                    "confidence": confidence,
                    "bbox": [float(v) for v in bbox]
                })

        return output


class DynamicObstacleDetector(ObstacleDetector):
    def __init__(self, checkpoint_path):
        super().__init__(checkpoint_path, "dynamic_obstacle")


class StaticObstacleDetector(ObstacleDetector):
    def __init__(self, checkpoint_path):
        super().__init__(checkpoint_path, "static_obstacle")
