"""Dump every frame of a video as 0000.jpg, 0001.jpg, ... (OpenCV; decord has no macOS arm64 wheel)."""
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pose.script.video_io import iter_video_frames  # noqa: E402


def save_frames(video_path, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    n = 0
    for n, frame in enumerate(iter_video_frames(video_path), start=1):  # BGR, as cv2.imwrite expects
        cv2.imwrite(os.path.join(output_folder, f"{n - 1:04d}.jpg"), frame)
    print(f"Saved {n} frames to {output_folder}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python dump_video_images.py VIDEO OUTPUT_FOLDER")
    save_frames(sys.argv[1], sys.argv[2])
