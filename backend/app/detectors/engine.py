import time

from .lane import LaneDetector
from .obstacle import DynamicObstacleDetector, StaticObstacleDetector
from .pothole import PotholeDetector

from ..config import (
    DYNAMIC_MODEL_PATH,
    STATIC_MODEL_PATH,
    LANE_MODEL_PATH,
    POTHOLE_MODEL_PATH,
)


class DetectionEngine:

    def __init__(self):
        print("\nLoading Road Safety Detection Models...")

        self.dynamic = DynamicObstacleDetector(DYNAMIC_MODEL_PATH)
        self.static = StaticObstacleDetector(STATIC_MODEL_PATH)
        self.lane = LaneDetector(LANE_MODEL_PATH)
        self.pothole = PotholeDetector(POTHOLE_MODEL_PATH)

        print("\nAll four detection models initialized.")

    def predict(self, image):

        detections = []

        start = time.perf_counter()
        detections.extend(self.dynamic.predict(image))
        dynamic_time = time.perf_counter() - start

        start = time.perf_counter()
        detections.extend(self.static.predict(image))
        static_time = time.perf_counter() - start

        start = time.perf_counter()
        detections.extend(self.pothole.predict(image))
        pothole_time = time.perf_counter() - start

        start = time.perf_counter()
        detections.extend(self.lane.predict(image))
        lane_time = time.perf_counter() - start

        print(
            f"MODEL TIMES | Dynamic: {dynamic_time:.3f}s | "
            f"Static: {static_time:.3f}s | "
            f"Pothole: {pothole_time:.3f}s | "
            f"Lane: {lane_time:.3f}s"
        )

        return detections, {
            "mode": "models",
            "message": "Model inference completed.",
            "models": {
                "dynamic_obstacle": "loaded",
                "static_obstacle": "loaded",
                "lane": "loaded",
                "pothole": "loaded",
            },
        }


engine = DetectionEngine()
