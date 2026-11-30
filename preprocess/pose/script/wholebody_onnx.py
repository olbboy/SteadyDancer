"""Whole-body pose (person detector + DWPose) on ONNX Runtime, without mmcv/mmdet/mmpose.

mmcv needs compiled CUDA ops and has no macOS arm64 build, so the upstream ``Wholebody``
cannot be installed on Apple silicon. DWPose publishes ONNX exports of the same pose
weights (``yzd-v/DWPose``: ``dw-ll_ucoco_384.onnx`` and the YOLOX-L detector
``yolox_l.onnx``). This module reproduces mmpose's top-down inference around them:

* detection: YOLOX letterbox at 640, person class only, score > 0.5, NMS 0.65;
* crop: bbox centre/scale with padding 1.25, aspect fixed to 288:384, affine warp;
* input: BGR -> RGB, ImageNet mean/std (the mmpose ``data_preprocessor``);
* test-time flip averaged as in ``RTMCCHead.predict`` (``flip_test=True`` in the config);
* SimCC decode: arg-max per axis / 2, score = min of the two maxima;
* output: the same 134-point OpenPose-ordered layout upstream ``Wholebody`` returns.
"""
import cv2
import numpy as np

__all__ = ["WholebodyOnnx", "to_openpose_layout", "letterbox", "yolox_decode", "nms",
           "bbox_to_center_scale", "simcc_decode", "merge_flip", "COCO_WHOLEBODY_FLIP"]

# keypoint i <-> its left/right mirror, from mmpose configs/_base_/datasets/coco_wholebody.py
COCO_WHOLEBODY_FLIP = [
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 20, 21, 22, 17, 18, 19,
    39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23,
    49, 48, 47, 46, 45, 44, 43, 42, 41, 40, 50, 51, 52, 53, 58, 57, 56, 55, 54,
    68, 67, 66, 65, 70, 69, 62, 61, 60, 59, 64, 63, 77, 76, 75, 74, 73, 72, 71,
    82, 81, 80, 79, 78, 87, 86, 85, 84, 83, 90, 89, 88,
    *range(112, 133), *range(91, 112),
]

PIXEL_MEAN = np.array([123.675, 116.28, 103.53], np.float32)
PIXEL_STD = np.array([58.395, 57.12, 57.375], np.float32)
POSE_INPUT = (288, 384)      # (w, h)
SIMCC_SPLIT = 2.0
DET_INPUT = (640, 640)       # (h, w)


# ---- detector -----------------------------------------------------------------------
def letterbox(img, size=DET_INPUT):
    """YOLOX preprocessing: keep aspect, paste top-left on a 114-grey canvas, NCHW float32."""
    ratio = min(size[0] / img.shape[0], size[1] / img.shape[1])
    h, w = int(img.shape[0] * ratio), int(img.shape[1] * ratio)
    canvas = np.full((size[0], size[1], 3), 114, np.uint8)
    canvas[:h, :w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    return canvas.transpose(2, 0, 1)[None].astype(np.float32), ratio


def _grids(size, strides=(8, 16, 32)):
    grids, step = [], []
    for s in strides:
        hs, ws = size[0] // s, size[1] // s
        xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        step.append(np.full((hs * ws, 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(step).astype(np.float32)


def nms(boxes, scores, iou_thr):
    """Greedy NMS on xyxy boxes; returns kept indices, highest score first."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-12)
        order = order[1:][iou <= iou_thr]
    return np.array(keep, dtype=np.int64)


def yolox_decode(raw, size, ratio, score_thr=0.5, nms_thr=0.65):
    """Raw YOLOX head output [N, 5 + classes] -> person boxes (xyxy, original image pixels).

    Mirrors mmdet's YOLOXHead (label = arg-max class, score = objectness * class score)
    followed by upstream's ``labels == 0 and score > 0.5`` filter.
    """
    grid, stride = _grids(size)
    xy = (raw[:, :2] + grid) * stride
    wh = np.exp(raw[:, 2:4]) * stride
    cls = raw[:, 5:]
    label = cls.argmax(1)
    score = raw[:, 4] * cls.max(1)
    keep = (label == 0) & (score > score_thr)
    if not keep.any():
        return np.zeros((0, 4), np.float32)
    xy, wh, score = xy[keep], wh[keep], score[keep]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1) / ratio
    return boxes[nms(boxes, score, nms_thr)].astype(np.float32)


# ---- pose ---------------------------------------------------------------------------
def bbox_to_center_scale(bbox, aspect, padding=1.25):
    x1, y1, x2, y2 = bbox[:4]
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32)
    w, h = (x2 - x1) * padding, (y2 - y1) * padding
    scale = np.array([w, w / aspect] if w > h * aspect else [h * aspect, h], np.float32)
    return center, scale


def _warp_matrix(center, scale, out_size):
    """mmpose get_warp_matrix with rot = 0, shift = 0."""
    dst_w, dst_h = out_size
    src = np.stack([center, center + [0, -0.5 * scale[0]], center + [-0.5 * scale[0], 0]])
    dst_c = np.array([dst_w * 0.5, dst_h * 0.5])
    dst = np.stack([dst_c, dst_c + [0, -0.5 * dst_w], dst_c + [-0.5 * dst_w, 0]])
    return cv2.getAffineTransform(src.astype(np.float32), dst.astype(np.float32))


def merge_flip(sx, sy, sx_flip, sy_flip, flip_indices=COCO_WHOLEBODY_FLIP):
    return (0.5 * (sx + sx_flip[:, flip_indices][..., ::-1]),
            0.5 * (sy + sy_flip[:, flip_indices]))


def simcc_decode(simcc_x, simcc_y, center, scale, input_size=POSE_INPUT, split_ratio=SIMCC_SPLIT):
    """SimCC vectors [N, K, W*r] -> keypoints in image pixels [N, K, 2] and scores [N, K]."""
    locs = np.stack([simcc_x.argmax(-1), simcc_y.argmax(-1)], -1).astype(np.float32)
    scores = np.minimum(simcc_x.max(-1), simcc_y.max(-1))
    locs[scores <= 0] = -1
    kps = locs / split_ratio
    size = np.asarray(input_size, np.float32)
    kps = kps / size * scale[:, None] + center[:, None] - 0.5 * scale[:, None]
    return kps, scores


def to_openpose_layout(keypoints, scores):
    """133 COCO-WholeBody points -> 134 points: neck inserted at 17, body reordered like OpenPose."""
    info = np.concatenate((keypoints, scores[..., None], scores[..., None]), axis=-1)
    neck = np.mean(info[:, [5, 6]], axis=1)
    neck[:, 2:4] = np.logical_and(info[:, 5, 2:4] > 0.3, info[:, 6, 2:4] > 0.3).astype(int)
    info = np.insert(info, 17, neck, axis=1)
    mmpose_idx = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3]
    openpose_idx = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17]
    info[:, openpose_idx] = info[:, mmpose_idx]
    return info[..., :2], info[..., 2]


# CoreML as an ML Program on CPU+GPU with fp32 accumulation: body joints identical to the CPU
# provider (0 px over the sample video) at ~43 ms/frame instead of ~166 ms. CoreML's default
# (fp16 accumulation) drifts ~1.7 px. Measured in plans/261130-1628-macos-mps-port/spikes.
DEFAULT_PROVIDERS = (
    ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU",
                                 "AllowLowPrecisionAccumulationOnGPU": "0"}),
    "CPUExecutionProvider",
)


def _session(path, providers):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    available = ort.get_available_providers()
    chosen = [p for p in providers if (p[0] if isinstance(p, tuple) else p) in available]
    return ort.InferenceSession(path, sess_options=opts, providers=chosen or ["CPUExecutionProvider"])


class WholebodyOnnx:
    """Drop-in replacement for ``pose.script.wholebody.Wholebody`` (BGR image in, same outputs)."""

    def __init__(self, det_model, pose_model, providers=DEFAULT_PROVIDERS, flip_test=True):
        self.det = _session(det_model, providers)
        self.pose = _session(pose_model, providers)
        self.flip_test = flip_test

    def to(self, device):  # parity with the torch backend; ONNX Runtime picks its own device
        return self

    def detect(self, img):
        blob, ratio = letterbox(img)
        raw = self.det.run(None, {self.det.get_inputs()[0].name: blob})[0][0]
        return yolox_decode(raw, DET_INPUT, ratio)

    def _pose_batch(self, crops):
        name = self.pose.get_inputs()[0].name
        outs = [self.pose.run(None, {name: c[None]}) for c in crops]
        return np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs])

    def __call__(self, img):
        boxes = self.detect(img)
        if len(boxes) == 0:  # upstream falls back to the whole frame as one box
            boxes = np.array([[0, 0, img.shape[1], img.shape[0]]], np.float32)
        aspect = POSE_INPUT[0] / POSE_INPUT[1]
        centers, scales, crops = [], [], []
        for box in boxes:
            c, s = bbox_to_center_scale(box, aspect)
            crop = cv2.warpAffine(img, _warp_matrix(c, s, POSE_INPUT), POSE_INPUT, flags=cv2.INTER_LINEAR)
            crop = (crop[..., ::-1].astype(np.float32) - PIXEL_MEAN) / PIXEL_STD
            centers.append(c), scales.append(s), crops.append(crop.transpose(2, 0, 1))
        crops = np.ascontiguousarray(np.stack(crops), dtype=np.float32)
        sx, sy = self._pose_batch(crops)
        if self.flip_test:
            fx, fy = self._pose_batch(np.ascontiguousarray(crops[..., ::-1]))
            sx, sy = merge_flip(sx, sy, fx, fy)
        kps, scores = simcc_decode(sx, sy, np.stack(centers), np.stack(scales))
        return to_openpose_layout(kps, scores)


ONNX_DET_NAME = "yolox_l.onnx"
ONNX_POSE_NAME = "dw-ll_ucoco_384.onnx"


def mmpose_importable():
    try:
        import mmdet.apis  # noqa: F401
        import mmpose.apis  # noqa: F401
    except Exception:
        return False
    return True


def choose_backend(det_ckpt, pose_ckpt, mmpose_available=None):
    """Pick ("mmpose" | "onnx", det, pose). ONNX files given explicitly always win; otherwise the
    upstream mmpose path is kept where it can run, and ONNX exports next to the .pth are used
    where it cannot (macOS)."""
    if str(det_ckpt).endswith(".onnx") and str(pose_ckpt).endswith(".onnx"):
        return "onnx", det_ckpt, pose_ckpt
    if mmpose_available is None:
        mmpose_available = mmpose_importable()
    if mmpose_available:
        return "mmpose", det_ckpt, pose_ckpt
    import os
    folder = os.path.dirname(str(pose_ckpt or det_ckpt)) or "."
    det, pose = os.path.join(folder, ONNX_DET_NAME), os.path.join(folder, ONNX_POSE_NAME)
    missing = [p for p in (det, pose) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "mmpose is not installed (it cannot be on macOS), and the ONNX pose models are missing: "
            + ", ".join(missing)
            + ". Download them with: hf download yzd-v/DWPose yolox_l.onnx dw-ll_ucoco_384.onnx --local-dir "
            + folder)
    return "onnx", det, pose
