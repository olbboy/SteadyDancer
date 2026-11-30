"""Whole-body pose (YOLOX + DWPose) through ONNX Runtime instead of mmcv/mmdet/mmpose.

mmcv's compiled CUDA ops have no macOS build; DWPose ships official ONNX exports of the
same pose weights. These tests pin the decoding maths to mmpose's definitions.
"""
import os

import cv2
import numpy as np
import pytest

from conftest import ROOT

WEIGHTS = os.path.join(ROOT, "preprocess", "pretrained_weights", "dwpose")
HAS_ONNX_MODELS = all(os.path.exists(os.path.join(WEIGHTS, f)) for f in ("yolox_l.onnx", "dw-ll_ucoco_384.onnx"))
needs_models = pytest.mark.skipif(not HAS_ONNX_MODELS, reason="DWPose ONNX weights not downloaded")


def upstream_openpose_reorder(keypoints, scores, visible):
    """Verbatim block from upstream Wholebody.__call__ (mmpose backend)."""
    keypoints_info = np.concatenate((keypoints, scores[..., None], visible[..., None]), axis=-1)
    neck = np.mean(keypoints_info[:, [5, 6]], axis=1)
    neck[:, 2:4] = np.logical_and(keypoints_info[:, 5, 2:4] > 0.3, keypoints_info[:, 6, 2:4] > 0.3).astype(int)
    new_keypoints_info = np.insert(keypoints_info, 17, neck, axis=1)
    mmpose_idx = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3]
    openpose_idx = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17]
    new_keypoints_info[:, openpose_idx] = new_keypoints_info[:, mmpose_idx]
    keypoints_info = new_keypoints_info
    return keypoints_info[..., :2], keypoints_info[..., 2]


def test_openpose_reorder_matches_upstream():
    from pose.script.wholebody_onnx import to_openpose_layout
    rng = np.random.default_rng(0)
    kps = rng.uniform(0, 500, (2, 133, 2))
    scores = rng.uniform(0, 1, (2, 133))
    exp_k, exp_s = upstream_openpose_reorder(kps, scores, scores.copy())
    got_k, got_s = to_openpose_layout(kps, scores)
    np.testing.assert_allclose(got_k, exp_k)
    np.testing.assert_allclose(got_s, exp_s)
    assert got_k.shape == (2, 134, 2)


def test_letterbox_pads_bottom_right_with_114():
    from pose.script.wholebody_onnx import letterbox
    img = np.full((100, 200, 3), 7, np.uint8)
    blob, ratio = letterbox(img, (640, 640))
    assert blob.shape == (1, 3, 640, 640) and blob.dtype == np.float32
    assert ratio == pytest.approx(3.2)
    assert blob[0, 0, 0, 0] == 7 and blob[0, 0, 639, 639] == 114


def test_yolox_decode_recovers_a_planted_box():
    from pose.script.wholebody_onnx import yolox_decode
    n = (640 // 8) ** 2 + (640 // 16) ** 2 + (640 // 32) ** 2
    out = np.zeros((n, 85), np.float32)   # export emits sigmoid scores in [0, 1]; 0 = nothing here
    # anchor at stride-8 grid cell (x=10, y=20): centre offset 0.5, size exp(log 4)*8 = 32 px
    i = 20 * 80 + 10
    out[i, :4] = [0.5, 0.5, np.log(4.0), np.log(4.0)]
    out[i, 4] = 0.95   # objectness (already sigmoided by the export)
    out[i, 5] = 0.9    # person score
    boxes = yolox_decode(out, (640, 640), ratio=2.0, score_thr=0.5, nms_thr=0.65)
    assert boxes.shape == (1, 4)
    cx, cy = (10.5 * 8) / 2.0, (20.5 * 8) / 2.0
    np.testing.assert_allclose(boxes[0], [cx - 8, cy - 8, cx + 8, cy + 8], atol=1e-4)


def test_nms_drops_overlaps():
    from pose.script.wholebody_onnx import nms
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    assert list(nms(boxes, scores, 0.5)) == [0, 2]


def test_bbox_center_scale_uses_mmpose_padding_and_aspect():
    from pose.script.wholebody_onnx import bbox_to_center_scale
    center, scale = bbox_to_center_scale(np.array([10, 20, 110, 220], np.float32), aspect=288 / 384)
    np.testing.assert_allclose(center, [60, 120])
    # 100x200 box padded by 1.25 -> 125x250, then widened to 288:384 aspect -> 187.5x250
    np.testing.assert_allclose(scale, [187.5, 250])


def test_simcc_decode_takes_min_of_axis_maxima_and_maps_back():
    from pose.script.wholebody_onnx import simcc_decode
    k = 2
    sx = np.zeros((1, k, 576), np.float32)
    sy = np.zeros((1, k, 768), np.float32)
    sx[0, 0, 288] = 0.8; sy[0, 0, 384] = 0.6     # centre of the crop
    sx[0, 1, 0] = 0.0; sy[0, 1, 0] = 0.0          # no response -> invisible
    kps, scores = simcc_decode(sx, sy, center=np.array([[50.0, 60.0]]), scale=np.array([[144.0, 192.0]]),
                               input_size=(288, 384), split_ratio=2.0)
    np.testing.assert_allclose(kps[0, 0], [50.0, 60.0], atol=1e-4)
    assert scores[0, 0] == pytest.approx(0.6)
    assert scores[0, 1] == 0.0


def test_video_frames_reader_matches_frame_count():
    from pose.script.video_io import read_video_frames
    path = os.path.join(ROOT, "data", "videos", "00001", "video.mp4")
    frames = read_video_frames(path, max_frames=5)
    assert len(frames) == 5 and frames[0].shape == (1280, 720, 3) and frames[0].dtype == np.uint8


@needs_models
def test_detects_one_person_on_the_bundled_reference_image():
    from pose.script.wholebody_onnx import WholebodyOnnx
    model = WholebodyOnnx(os.path.join(WEIGHTS, "yolox_l.onnx"), os.path.join(WEIGHTS, "dw-ll_ucoco_384.onnx"))
    img = cv2.imread(os.path.join(ROOT, "data", "images", "00001.png"))
    kps, scores = model(img)
    assert kps.shape[1:] == (134, 2) and scores.shape[1] == 134
    assert len(kps) >= 1
    h, w = img.shape[:2]
    body = kps[0, :18][scores[0, :18] > 0.3]
    assert len(body) >= 10, "most body joints should be confidently found on a clear full-body photo"
    # joints cut off by the frame edge are extrapolated slightly outside it, as upstream does
    margin = 0.05
    assert (body[:, 0] > -margin * w).all() and (body[:, 0] < (1 + margin) * w).all()
    assert (body[:, 1] > -margin * h).all() and (body[:, 1] < (1 + margin) * h).all()
    nose, neck, hip_r, hip_l = kps[0, 0], kps[0, 1], kps[0, 8], kps[0, 11]
    assert nose[1] < neck[1] < min(hip_r[1], hip_l[1]), "OpenPose order: nose above neck above hips"
    assert hip_r[0] < hip_l[0], "OpenPose right hip (8) is on the image left for a person facing the camera"


def test_flip_indices_are_the_coco_wholebody_symmetry():
    from pose.script.wholebody_onnx import COCO_WHOLEBODY_FLIP
    assert len(COCO_WHOLEBODY_FLIP) == 133
    assert all(COCO_WHOLEBODY_FLIP[COCO_WHOLEBODY_FLIP[i]] == i for i in range(133))
    assert COCO_WHOLEBODY_FLIP[5] == 6 and COCO_WHOLEBODY_FLIP[91] == 112   # shoulders, hand roots


def test_flip_test_averaging_matches_mmpose_rtmcc_head():
    # mmpose: pred = 0.5 * (f(x) + flip_vectors(f(flip(x))))
    from pose.script.wholebody_onnx import COCO_WHOLEBODY_FLIP, merge_flip
    rng = np.random.default_rng(1)
    x, y = rng.random((1, 133, 576)), rng.random((1, 133, 768))
    xf, yf = rng.random((1, 133, 576)), rng.random((1, 133, 768))
    gx, gy = merge_flip(x, y, xf, yf)
    np.testing.assert_allclose(gx, 0.5 * (x + xf[:, COCO_WHOLEBODY_FLIP][..., ::-1]))
    np.testing.assert_allclose(gy, 0.5 * (y + yf[:, COCO_WHOLEBODY_FLIP]))


# ---- backend choice: mmpose when it is installed and the .pth weights are asked for, else ONNX
def test_backend_is_onnx_when_mmpose_is_missing(tmp_path):
    from pose.script.wholebody_onnx import choose_backend
    for f in ("yolox_l.onnx", "dw-ll_ucoco_384.onnx"):
        (tmp_path / f).write_bytes(b"")
    kind, det, pose = choose_backend(str(tmp_path / "yolox_l_8x8_300e_coco.pth"),
                                     str(tmp_path / "dw-ll_ucoco_384.pth"), mmpose_available=False)
    assert kind == "onnx"
    assert det == str(tmp_path / "yolox_l.onnx") and pose == str(tmp_path / "dw-ll_ucoco_384.onnx")


def test_backend_respects_explicit_onnx_and_mmpose_paths(tmp_path):
    from pose.script.wholebody_onnx import choose_backend
    d, p = str(tmp_path / "a.onnx"), str(tmp_path / "b.onnx")
    assert choose_backend(d, p, mmpose_available=True) == ("onnx", d, p)
    d, p = str(tmp_path / "a.pth"), str(tmp_path / "b.pth")
    assert choose_backend(d, p, mmpose_available=True) == ("mmpose", d, p)


def test_backend_error_names_the_missing_onnx_files(tmp_path):
    from pose.script.wholebody_onnx import choose_backend
    with pytest.raises(FileNotFoundError, match="yolox_l.onnx"):
        choose_backend(str(tmp_path / "x.pth"), str(tmp_path / "y.pth"), mmpose_available=False)


def test_dump_video_images_writes_every_frame(tmp_path):
    import subprocess, sys
    src = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(7):
        w.write(np.full((48, 64, 3), i * 30, np.uint8))
    w.release()
    out = tmp_path / "frames"
    subprocess.run([sys.executable, os.path.join(ROOT, "preprocess", "dump_video_images.py"), str(src), str(out)],
                   check=True, capture_output=True)
    assert sorted(os.listdir(out)) == [f"{i:04d}.jpg" for i in range(7)]


@needs_models
def test_default_providers_match_the_cpu_provider():
    # CoreML's default fp16 accumulation moves joints by ~2 px; the shipped options must not
    from pose.script.wholebody_onnx import WholebodyOnnx
    det, pose = os.path.join(WEIGHTS, "yolox_l.onnx"), os.path.join(WEIGHTS, "dw-ll_ucoco_384.onnx")
    img = cv2.imread(os.path.join(ROOT, "data", "images", "00001.png"))
    k_fast, s_fast = WholebodyOnnx(det, pose)(img)
    k_cpu, s_cpu = WholebodyOnnx(det, pose, providers=("CPUExecutionProvider",))(img)
    ok = (s_fast[0] > 0.3) & (s_cpu[0] > 0.3)
    assert np.abs(k_fast[0][ok] - k_cpu[0][ok]).max() < 0.5
