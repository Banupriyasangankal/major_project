import cv2
import time
import statistics

from app.detectors.engine import engine

IMAGE_PATH = (
    "../teammate-datasets/datasets/lane_bdd100k_small/"
    "training/kaggle/working/tusimple_preprocessed/"
    "training/frames/0313-1_10000.jpg"
)

REPEATS = 5

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(f"Could not read image: {IMAGE_PATH}")

print("\nImage dimensions:", image.shape)
print("Starting model benchmark...\n")


def benchmark(name, predict_function):
    # Warm-up run
    predict_function(image)

    timings = []

    for _ in range(REPEATS):
        start = time.perf_counter()
        predict_function(image)
        elapsed = time.perf_counter() - start
        timings.append(elapsed)

    print(f"{name}:")
    print(f"  Average: {statistics.mean(timings):.3f} seconds")
    print(f"  Median:  {statistics.median(timings):.3f} seconds")
    print(f"  Fastest: {min(timings):.3f} seconds")
    print(f"  Slowest: {max(timings):.3f} seconds\n")


benchmark("Dynamic obstacle", engine.dynamic.predict)
benchmark("Static obstacle", engine.static.predict)
benchmark("Pothole", engine.pothole.predict)
benchmark("Lane detection", engine.lane.predict)
benchmark("All four models", engine.predict)

print("Benchmark completed.")
