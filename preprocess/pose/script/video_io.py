"""Video frame reading with OpenCV (decord has no macOS arm64 wheel)."""
import itertools

import cv2

__all__ = ["iter_video_frames", "read_video_frames", "video_fps"]


def iter_video_frames(path, rgb=False):
    """Yield frames in order as uint8 HxWx3 arrays (BGR unless ``rgb``) without holding them all."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if rgb else frame
    finally:
        cap.release()


def read_video_frames(path, max_frames=None, rgb=False):
    return list(itertools.islice(iter_video_frames(path, rgb=rgb), max_frames))


def video_fps(path):
    cap = cv2.VideoCapture(path)
    try:
        return cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
