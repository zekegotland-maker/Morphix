#!/usr/bin/env python3
"""
Real-time webcam face swap with neural identity, expression and lighting transfer.

What this version does differently from the old geometric overlay:
  * Identity, skin texture, teeth, pose and lighting come from the InsightFace
    InSwapper model (run through ONNX Runtime: DirectML on Windows, CUDA if
    available, otherwise CPU).  It is still ring-framed around the live face,
    but it no longer looks like a warped 2D sticker.
  * The source face's cheek / jaw proportions are gently transferred onto the
    target before the swap, so a wider source face is not squeezed into a
    narrower live face.
  * A low-frequency relight pass transfers the live illumination direction and
    local colour spill onto the generated face.
  * Live blink and inner-mouth pixels are locked in as a safety net, so closed
    eyes stay closed and an open mouth shows *your* teeth/tongue.
  * Fingers touching the face stay in front: the hair segmenter's body-skin
    class (plus MediaPipe Hands) builds a hand matte, so swapped lips/cheeks are
    never painted across a hand held over the mouth.
  * Hair stays in front of the face: a tiny selfie-segmentation model (run in a
    background thread) marks the streamer's hair, and those live pixels are
    kept on top of the generated face.  A fringe / hairline lying over the
    forehead is never repainted as skin, and the matte follows head motion.
  * Smooth transitions: when a new face is sent (or `enabled` is set to false
    for "Normal Face"), the old and new face are morphed/dissolved over
    `fade_seconds` (default 0.45s) instead of snapping.
  * Turned heads keep the swap: 3/4 and side views are aligned with a yaw-aware
    weighted affine fit (so the face stays on the head instead of squashing or
    sliding off) and the swap stays fully visible; there is no side-view fade.
  * Crisp, line-free output: the 128px model result is upscaled with cubic
    filtering and sharpened (two-radius unsharp mask + live camera
    micro-detail).  Its outer rim is rebuilt from clean inner skin so dark hair
    strands / outlines from the source photo never show as lines on the cheek,
    and the paste mask matches the live face outline exactly (small when far,
    big when close) with no see-through halo.

Usage:
    py -3.10 obs_face_swap.py
    py -3.10 obs_face_swap.py --camera 1 --shape-strength 0.55
    (or just double-click "Start Face Swap.bat" in this folder to launch the
    worker and the remote controller together without a terminal)

One-time dependency (the models download themselves on first start, ~750 MB,
into ./models; set FACE_SWAP_MODELS to store them elsewhere):
    py -3.10 -m pip install onnxruntime-directml==1.23.0 ai-edge-litert

Keys in the preview window:
    q / Esc : quit
    d       : toggle landmarks + FPS overlay
    r       : reload the image listed in swap_config.json immediately

The remote controller (remotefaceswap.py) keeps working the same way: it writes
swap_config.json and a new active_face_*.png file, which this script hot-reloads.
Its Settings tab edits the quality knobs below live (applied within ~0.15s, no
restart).  Any of them can also be put into swap_config.json directly (they are
preserved when the controller saves a new face):
    shape_strength   0..1.2  not used / no effect (swap matches live face) (default 0.0)
    relight_strength 0..1    live lighting gradient transfer (default 0.35)
    color_strength   0..1    live colour-spill transfer     (default 0.25)
    edge_feather     0.8..8  blend softness in 128px space  (default 1.5)
    sharpness        0..1.5  crispness of the swapped face  (default 1.0)
    eye_lock         0..1    closed-eye safety blend        (default 0.92)
    mouth_lock       0..1    open inner-mouth safety blend  (default 0.82)
    occlusion        0..1    hand/finger occlusion strength (default 1.0)
    hair_occlusion   0..1    live hair stays in front of the face (default 1.0)
    detail_transfer  0..1    removed / no effect (clean swap only)  (default 0.0)
    profile_guard    0..1    removed / no effect (face stays at side view) (default 0.0)
    enabled          bool    false = show the normal live face    (default true)
    fade_seconds     0..3    smooth switch / normal-face time     (default 0.45)
    min_smooth       0..0.9  minimum landmark smoothing (fast motion) (default 0.10)
    max_smooth       0..0.95 maximum landmark smoothing (holding still) (default 0.42)
    camera_index     0..9    webcam number (default 0)
    width, height            webcam resolution, e.g. 1920x1080 (default 1280x720)
    fps                      webcam frame rate (default 30)

The Settings tab in the remote controller edits all of these live (the worker
hot-reloads swap_config.json every 0.15s).  Resolution / frame-rate changes
reopen the webcam inside the running worker; no restart is needed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

# --------------------------------------------------------------------------- #
# Paths, models and defaults
# --------------------------------------------------------------------------- #

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = BASE_DIR / "swap_config.json"
PID_FILE = BASE_DIR / "worker.pid"
MODELS_DIR = Path(os.environ.get("FACE_SWAP_MODELS", BASE_DIR / "models"))

INSWAPPER_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/inswapper_128.onnx"
BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
INSWAPPER_PATH = MODELS_DIR / "inswapper_128.onnx"
ARCFACE_PATH = MODELS_DIR / "w600k_r50.onnx"
EMAP_PATH = MODELS_DIR / "inswapper_emap.npy"
# Selfie multiclass segmentation (classes: 0 background, 1 hair, 2 body-skin,
# 3 face-skin, 4 clothes, 5 others) used to keep live hair in front of the swap.
HAIR_SEG_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
)
HAIR_MODEL_PATH = MODELS_DIR / "selfie_multiclass_256x256.tflite"
HAIR_SEG_CLASS = 1
BODY_SKIN_SEG_CLASS = 2  # hands / fingers held in front of the face
# The 128px model paints the picture's hair strands / dark shadow along the
# outer rim of its face.  Those show up as dark "lines" hugging the cheek and
# outline.  The outer band (this many 128px pixels) is rebuilt from the clean
# inner face before pasting, so the skin meets the live hair without a seam.
FACE_EDGE_INSET = 12

DEFAULTS: Dict[str, object] = {
    "camera_index": 0,
    "width": 1280,
    "height": 720,
    "fps": 30,
    # 0.55 is a natural amount of source face shape. 1.0 is the full source
    # cheek/jaw shape; 0.0 uses the live face outline only.
    # Outer rim of the generated 128px face that is replaced by live camera
    # pixels (colour-matched).  InSwapper only paints the middle of the face;
    # this rim otherwise contains the source photo's hair/shadow and showed up
    # as dark lines on the cheeks.  Larger = cleaner skin edge, less of the
    # generated jaw shape.
    "shape_strength": 0.0,
    # Low-frequency lighting / colour-spill transfer from the live frame.
    "relight_strength": 0.35,
    "color_strength": 0.25,
    # Edge softness of the swapped face in the 128x128 aligned face space.
    # Kept tight so the face edge is crisp instead of a blurry halo.
    "edge_feather": 1.5,
    # 0..1.5: crispness of the swapped face after the 128px model output is
    # upscaled to webcam size (unsharp + a little live camera detail).
    "sharpness": 1.0,
    # How strongly live closed eyelids / open inner mouth are protected.
    "eye_lock": 0.92,
    "mouth_lock": 0.82,
    # 1.0 = fingers/hands fully cover the swapped face, 0.0 = disabled.
    "occlusion": 1.0,
    # 1.0 = live hair (fringe, hairline) stays fully in front of the swapped
    # face, 0.0 = disabled.
    "hair_occlusion": 1.0,
    # Smooth morph/dissolve time when switching faces or toggling Normal Face.
    "fade_seconds": 0.45,
    # 0.0 = identity-only swap.  The old beard / glasses copy layer has been
    # removed from the pipeline: pasted-on facial hair and frames looked fake,
    # so clean swapped faces are produced now.  The key is kept in DEFAULTS so
    # old configs still load; it has no effect.
    "detail_transfer": 0.0,
    # 0.0 = keep the swapped face fully visible when turning to the side
    # (the yaw-aware alignment handles turned heads).  Left in DEFAULTS so old
    # configs still load; the side-view fade was removed because the face
    # vanishing whenever the head turned looked like a bug.
    "profile_guard": 0.0,
    # Landmark smoothing: higher = steadier but slightly more delayed.
    "min_smooth": 0.10,
    "max_smooth": 0.42,
}

cv2.setUseOptimized(True)
cv2.setNumThreads(max(1, min(4, (os.cpu_count() or 4) // 2)))

# --------------------------------------------------------------------------- #
# MediaPipe Face Mesh landmark tables (468-point mesh)
# --------------------------------------------------------------------------- #

FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]

# Eyelid rings, used only for the blink safety mask.
LEFT_EYE_RING = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_RING = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

# Inner-lip ring. When the mouth opens this contains teeth/tongue.
INNER_MOUTH_IDX = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
    324, 318, 402, 317, 14, 87, 178, 88, 95,
]
# Outer lip ring, used to keep lips out of the extracted beard/moustache matte.
OUTER_MOUTH_IDX = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409,
    270, 269, 267, 0, 37, 39, 40, 185,
]
# Eyebrow chains, excluded from the glasses matte so source brows are not
# pasted on top of the live expression.
LEFT_BROW_IDX = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_BROW_IDX = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]

HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
HAND_PALM_IDX = [0, 1, 5, 9, 13, 17]

# Standard ArcFace 5-point template on a 112x112 crop (x, y).
ARC_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

ALIGNED_SIZE = 128
# 0.90 keeps the whole chin inside the 128px InSwapper crop while still being
# close to the alignment the model was trained on.
SWAP_ZOOM = 0.90


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #

def load_config(path: Optional[str]) -> Dict[str, object]:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # noqa: BLE001 - a half-written config is harmless
        print(f"[face_swap] Could not read config ({exc}); keeping previous settings.")
        return {}


def cfg_value(cfg: Dict[str, object], key: str, cli_value, default):
    if cli_value is not None:
        return cli_value
    return cfg.get(key, default)


def clamp(value: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, value)))


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def load_image_bgr(path: str) -> Optional[np.ndarray]:
    """Read jpg/png/webp (including webp/animated files OpenCV may not decode)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        with Image.open(path) as im:
            im.seek(0)  # first frame of an animated/webp image
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            rgb = np.asarray(bg, dtype=np.uint8)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as exc:  # noqa: BLE001
        print(f"[face_swap] Could not read image '{path}': {exc}")
        return None


def landmarks_to_points(landmarks, width: int, height: int) -> np.ndarray:
    return np.array([[lm.x * width, lm.y * height] for lm in landmarks], dtype=np.float32)


def face_bbox_area(pts: np.ndarray) -> float:
    return float(np.ptp(pts[:, 0]) * np.ptp(pts[:, 1]))


def detect_face_points(face_mesh, image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Return the largest face's 468 landmarks in image pixels."""
    h, w = image_bgr.shape[:2]
    result = face_mesh.process(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    if not result.multi_face_landmarks:
        return None
    candidates = [landmarks_to_points(face.landmark, w, h) for face in result.multi_face_landmarks]
    return max(candidates, key=face_bbox_area)


def five_keypoints(pts: np.ndarray) -> np.ndarray:
    """Five ArcFace keypoints: eye centres, nose tip, two mouth corners."""
    return np.array(
        [
            (pts[33] + pts[133]) * 0.5,
            (pts[362] + pts[263]) * 0.5,
            pts[1],
            pts[61],
            pts[291],
        ],
        dtype=np.float32,
    )


def umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """
    Least-squares similarity transform (rotation + uniform scale + translation)
    mapping src points to dst points.  This is the same alignment InsightFace
    uses for ArcFace / InSwapper crops.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    cov = (dst_demean.T @ src_demean) / len(src)
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(src.shape[1], dtype=np.float64)
    if np.linalg.det(u @ vt) < 0:
        d[-1] = -1.0
    rot = u @ np.diag(d) @ vt
    var_src = float(np.mean(np.sum(src_demean ** 2, axis=1)))
    scale = float(np.sum(s * d) / max(var_src, 1e-12))
    trans = dst_mean - scale * rot @ src_mean

    m = np.zeros((2, 3), dtype=np.float64)
    m[:, :2] = scale * rot
    m[:, 2] = trans
    return m.astype(np.float32)


def template_points(size: int, zoom: float = 1.0) -> np.ndarray:
    """ArcFace 5-point template scaled to a `size` px crop with optional zoom."""
    dst = ARC_TEMPLATE_112 * (float(size) / 112.0)
    if abs(zoom - 1.0) > 1e-4:
        # Shrink the template around the crop centre so the aligned crop holds
        # a little more of the face (InSwapper's standard 128px box otherwise
        # slices the bottom of the chin, leaving a visible horizontal seam).
        center = (size - 1) * 0.5
        dst = center + (dst - center) * float(zoom)
    return dst.astype(np.float32)


def alignment_matrix(kps: np.ndarray, size: int, zoom: float = 1.0) -> np.ndarray:
    return umeyama_similarity(kps, template_points(size, zoom))


def weighted_affine(kps: np.ndarray, dst: np.ndarray, weights: Sequence[float]) -> np.ndarray:
    """
    Weighted least-squares affine fit of the 5 keypoints to the template.
    An affine fit can absorb keystone / foreshortening of a turned head, and
    the weights let the stable points (eyes, mouth corners) dominate.
    """
    src = np.asarray(kps, dtype=np.float64)
    target = np.asarray(dst, dtype=np.float64)
    sw = np.sqrt(np.maximum(np.asarray(weights, dtype=np.float64), 1e-4))[:, None]
    design = np.hstack([src, np.ones((len(src), 1))]) * sw
    sol, *_ = np.linalg.lstsq(design, target * sw, rcond=None)
    return sol.T.astype(np.float32)


def transform_points(pts: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return (pts.astype(np.float32) @ matrix[:, :2].T + matrix[:, 2]).astype(np.float32)


# --------------------------------------------------------------------------- #
# Model download / preparation
# --------------------------------------------------------------------------- #

def _download(url: str, destination: Path, label: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    print(f"[face_swap] Downloading {label} -> {destination} (one time, please wait)...")
    last_report = [0.0]

    def report(blocks, block_size, total_size):  # noqa: ANN001
        now = time.time()
        if total_size <= 0 or now - last_report[0] < 2.0:
            return
        last_report[0] = now
        done = min(100.0, blocks * block_size * 100.0 / total_size)
        print(f"\r[face_swap] {label}: {done:5.1f}%", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, reporthook=report)
    print()
    tmp.replace(destination)


def _extract_emap_from_model() -> np.ndarray:
    """Only needed if models/inswapper_emap.npy is missing; requires `onnx`."""
    try:
        import onnx  # type: ignore
        from onnx import numpy_helper  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "models/inswapper_emap.npy is missing. Restore that small file, or "
            "`pip install onnx==1.17.0` once so it can be extracted from the model."
        ) from exc
    model = onnx.load(str(INSWAPPER_PATH), load_external_data=False)
    emap = numpy_helper.to_array(model.graph.initializer[-1]).astype(np.float32)
    if emap.shape != (512, 512):
        raise RuntimeError("Unexpected InSwapper model layout; cannot extract identity map.")
    return emap


def ensure_models() -> None:
    """Make sure the two model files and the small identity map are present."""
    if not INSWAPPER_PATH.exists():
        _download(INSWAPPER_URL, INSWAPPER_PATH, "inswapper_128.onnx")
    if not ARCFACE_PATH.exists():
        archive = MODELS_DIR / "buffalo_l.zip"
        _download(BUFFALO_URL, archive, "buffalo_l.zip")
        try:
            with zipfile.ZipFile(archive) as zf:
                member = next((n for n in zf.namelist() if n.lower().endswith("w600k_r50.onnx")), None)
                if member is None:
                    raise RuntimeError("w600k_r50.onnx was not found inside buffalo_l.zip")
                with zf.open(member) as src, open(ARCFACE_PATH, "wb") as dst:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        dst.write(chunk)
        finally:
            try:
                archive.unlink()
            except OSError:
                pass
    if not EMAP_PATH.exists():
        print("[face_swap] Building models/inswapper_emap.npy ...")
        np.save(EMAP_PATH, _extract_emap_from_model())
    if not HAIR_MODEL_PATH.exists():
        # Optional extra: without it the swap still runs, only hair occlusion is off.
        try:
            _download(HAIR_SEG_URL, HAIR_MODEL_PATH, "selfie_multiclass_256x256.tflite")
        except Exception as exc:  # noqa: BLE001
            print(f"[face_swap] Hair model download failed ({exc}); hair occlusion disabled.")


# --------------------------------------------------------------------------- #
# Neural swapper (ONNX Runtime)
# --------------------------------------------------------------------------- #

class NeuralFaceSwapper:
    """InSwapper identity swap plus ArcFace embedding, with hardware fallback."""

    def __init__(self) -> None:
        ensure_models()
        try:
            import onnxruntime as ort
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "ONNX Runtime is not installed. On Windows run:\n"
                "    py -3.10 -m pip install onnxruntime-directml==1.23.0\n"
                "Other systems: pip install onnxruntime  (or onnxruntime-gpu with CUDA)"
            ) from exc

        available = set(ort.get_available_providers())
        providers = [p for p in (
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        ) if p in available]
        if not providers:
            providers = ["CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.swap_session = ort.InferenceSession(str(INSWAPPER_PATH), sess_options=opts, providers=providers)
        self.arc_session = ort.InferenceSession(str(ARCFACE_PATH), sess_options=opts, providers=providers)
        self.swap_target_name = self.swap_session.get_inputs()[0].name
        self.swap_source_name = self.swap_session.get_inputs()[1].name
        self.arc_input_name = self.arc_session.get_inputs()[0].name
        self.emap = np.load(str(EMAP_PATH)).astype(np.float32)
        if self.emap.shape != (512, 512):
            raise RuntimeError("models/inswapper_emap.npy has an invalid shape.")
        self.providers = self.swap_session.get_providers()

        # Warm up both graphs once so the first camera frame does not stutter.
        self.swap_session.run(
            None,
            {
                self.swap_target_name: np.zeros((1, 3, 128, 128), dtype=np.float32),
                self.swap_source_name: np.zeros((1, 512), dtype=np.float32),
            },
        )
        self.arc_session.run(None, {self.arc_input_name: np.zeros((1, 3, 112, 112), dtype=np.float32)})

    def source_latent(self, image_bgr: np.ndarray, src_pts: np.ndarray) -> np.ndarray:
        """Compute the InSwapper identity vector for the uploaded source face."""
        kps = five_keypoints(src_pts)
        m = alignment_matrix(kps, 112)
        crop = cv2.warpAffine(
            image_bgr, m, (112, 112), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
        )
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        emb = self.arc_session.run(None, {self.arc_input_name: np.ascontiguousarray(blob)})[0]
        emb = emb.reshape(-1).astype(np.float32)
        emb /= max(float(np.linalg.norm(emb)), 1e-12)
        # InSwapper expects the ArcFace embedding projected through its identity map.
        latent = self.emap.T @ emb
        latent /= max(float(np.linalg.norm(latent)), 1e-12)
        return latent.reshape(1, 512).astype(np.float32)

    def swap_aligned(self, crop_128_bgr: np.ndarray, latent: np.ndarray) -> np.ndarray:
        """Swap an aligned 128x128 target crop and return the 128x128 BGR result."""
        blob = cv2.dnn.blobFromImage(crop_128_bgr, 1.0 / 255.0, (128, 128), (0, 0, 0), swapRB=True)
        pred = self.swap_session.run(
            None,
            {
                self.swap_target_name: np.ascontiguousarray(blob),
                self.swap_source_name: np.ascontiguousarray(latent),
            },
        )[0]
        fake = pred[0].transpose(1, 2, 0)
        fake = np.clip(fake * 255.0, 0.0, 255.0).astype(np.uint8)
        return np.ascontiguousarray(fake[:, :, ::-1])  # RGB -> BGR


# --------------------------------------------------------------------------- #
# Shape transfer: move the target face outline toward the source face outline
# --------------------------------------------------------------------------- #

def shape_displacement_field(
    tgt_canon: np.ndarray,
    adjusted_canon: np.ndarray,
    size: int = ALIGNED_SIZE,
    sigma: float = 2.4,
) -> np.ndarray:
    """
    Smooth 2D displacement field (size x size x 2) that moves `tgt_canon`
    points onto `adjusted_canon`.  Built with normalised Gaussian convolution:
    each control point drops a weighted impulse of its delta, and a coarse
    grid of zero-delta anchors keeps everything away from the outline fixed.
    This replaces a ~900-triangle Delaunay warp (50 ms) with two tiny blurs.
    """
    deltas = (adjusted_canon - tgt_canon).astype(np.float32)
    oval = np.asarray(FACE_OVAL_IDX, dtype=np.int32)

    # Zero-delta anchor grid (includes the border) so the field is stable and
    # fades to zero away from the outline.
    step = size / 8.0
    grid = np.linspace(step * 0.5, size - step * 0.5, 8, dtype=np.float32)
    ax, ay = np.meshgrid(grid, grid)

    xs = np.concatenate([tgt_canon[oval, 0], ax.ravel()])
    ys = np.concatenate([tgt_canon[oval, 1], ay.ravel()])
    dxs = np.concatenate([deltas[oval, 0] * 5.0, np.zeros(ax.size, dtype=np.float32)])
    dys = np.concatenate([deltas[oval, 1] * 5.0, np.zeros(ax.size, dtype=np.float32)])
    ws = np.full(xs.shape[0], 1.0, dtype=np.float32)
    ws[: oval.size] = 5.0

    ix = np.clip(np.rint(xs).astype(np.int32), 0, size - 1)
    iy = np.clip(np.rint(ys).astype(np.int32), 0, size - 1)
    num_x = np.zeros((size, size), dtype=np.float32)
    num_y = np.zeros((size, size), dtype=np.float32)
    den = np.zeros((size, size), dtype=np.float32)
    np.add.at(num_x, (iy, ix), dxs)
    np.add.at(num_y, (iy, ix), dys)
    np.add.at(den, (iy, ix), ws)

    k = (0, 0)
    fx = cv2.GaussianBlur(num_x, k, sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    fy = cv2.GaussianBlur(num_y, k, sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    fd = cv2.GaussianBlur(den, k, sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    fx = fx / np.maximum(fd, 1e-4)
    fy = fy / np.maximum(fd, 1e-4)
    return np.stack([fx, fy], axis=-1)


def adjust_aligned_crop(
    aligned_crop: np.ndarray,
    tgt_canon: np.ndarray,
    src_canon: np.ndarray,
    strength: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gently move the target's forehead/cheek/jaw/chin outline toward the source
    face's proportions in canonical 128px space.  Eyes, nose and mouth stay at
    their live positions so expression and alignment are preserved.

    The result is used as InSwapper's input.  Because the generated face follows
    that geometry and is pasted with the original alignment, wider source cheeks
    survive instead of being squeezed into the live face outline.
    """
    if strength <= 0.01:
        return aligned_crop, tgt_canon

    adjusted = tgt_canon.copy()
    eye_y = 0.5 * (float(tgt_canon[33, 1]) + float(tgt_canon[263, 1]))
    for idx in FACE_OVAL_IDX:
        q = tgt_canon[idx]
        # Forehead/hairline changes are kept subtle; cheek, jaw and chin follow
        # the source shape more strongly.
        weight = 0.25 if q[1] < eye_y - 2.0 else 1.0
        delta = src_canon[idx] - q
        length = float(np.linalg.norm(delta))
        if length > 8.0:  # never let one landmark make an extreme warp
            delta *= 8.0 / length
        adjusted[idx] = q + strength * weight * delta

    field = shape_displacement_field(tgt_canon, adjusted)
    grid_y, grid_x = np.mgrid[0:ALIGNED_SIZE, 0:ALIGNED_SIZE].astype(np.float32)
    map_x = grid_x - field[:, :, 0]
    map_y = grid_y - field[:, :, 1]
    warped = cv2.remap(
        aligned_crop, map_x, map_y, interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    # Where the generated face actually sits: original outline + its own field.
    moved = np.empty_like(adjusted)
    for i, (x, y) in enumerate(tgt_canon[FACE_OVAL_IDX]):
        ix = int(np.clip(round(x), 0, ALIGNED_SIZE - 1))
        iy = int(np.clip(round(y), 0, ALIGNED_SIZE - 1))
        moved[FACE_OVAL_IDX[i]] = tgt_canon[FACE_OVAL_IDX[i]] + field[iy, ix]
    adjusted[FACE_OVAL_IDX] = moved[FACE_OVAL_IDX]
    return warped, adjusted


def canonical_face_mask(adjusted_canon: np.ndarray, feather: float) -> np.ndarray:
    """Soft alpha mask for the swapped face in 128x128 canonical space."""
    hull = cv2.convexHull(adjusted_canon[FACE_OVAL_IDX].astype(np.float32))
    mask = np.zeros((ALIGNED_SIZE, ALIGNED_SIZE), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(hull * 16.0).astype(np.int32), 255, cv2.LINE_AA, shift=4)
    # Stay one pixel inside the landmark outline to hide any generated border.
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    return cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigmaX=max(0.5, feather))


def clean_swapped_edges(
    swapped_crop: np.ndarray,
    live_crop: np.ndarray,
    target_canon: np.ndarray,
    feather: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Only the middle of the 128px swap result is kept: the generated face is
    narrower than the aligned crop, and the rim between the generated face and
    the live outline is filled with the source photo's hair / shadow.  That
    rim is what showed up as thin dark lines along the cheeks and jaw.
    So the interior stays the generated face and the outer rim is rebuilt from
    the live camera pixels (colour-matched to the generated skin), keeping the
    full camera sharpness right up to the live face outline.  The swap is
    therefore exactly as small / big as the real face, with no dark rim.

    Returns (combined 128px crop, alpha mask covering the live outline).
    """
    hull = cv2.convexHull(target_canon[FACE_OVAL_IDX].astype(np.float32))
    base = np.zeros((ALIGNED_SIZE, ALIGNED_SIZE), dtype=np.uint8)
    cv2.fillConvexPoly(base, np.round(hull * 16.0).astype(np.int32), 255, cv2.LINE_AA, shift=4)
    # Defensive: never let the paste mask reach the crop border.  A mask that
    # touches the straight crop edge leaves dark box / line artifacts whenever
    # the alignment puts part of the face outline outside the 128px crop.
    _b = 3
    base[:_b, :] = 0
    base[-_b:, :] = 0
    base[:, :_b] = 0
    base[:, -_b:] = 0
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner = cv2.erode(base, ellipse, iterations=FACE_EDGE_INSET)
    if int(inner.sum()) == 0:
        # Degenerate / tiny face: nothing safe to blend from, keep the crop.
        return swapped_crop, canonical_face_mask(target_canon, feather)
    alpha = cv2.GaussianBlur(
        inner.astype(np.float32) / 255.0, (0, 0), sigmaX=max(0.8, 0.9 * float(feather))
    )
    # Seam ring just inside the generated face: match the live rim's mean Lab
    # colour to the generated skin there so the blend shows no tone step.
    seam = (inner > 0) & (cv2.erode(inner, ellipse, iterations=3) == 0)
    if int(seam.sum()) < 16:
        seam = inner > 0
    fake_lab = cv2.cvtColor(swapped_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    live_lab = cv2.cvtColor(live_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    delta = fake_lab[seam].mean(axis=0) - live_lab[seam].mean(axis=0)
    delta[0] = np.clip(delta[0], -70.0, 70.0)
    delta[1:] = np.clip(delta[1:], -30.0, 30.0)
    matched = cv2.cvtColor(
        np.clip(live_lab + delta, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2BGR
    )
    a = alpha[:, :, None]
    combined = (
        swapped_crop.astype(np.float32) * a + matched.astype(np.float32) * (1.0 - a) + 0.5
    ).astype(np.uint8)
    # Paste exactly up to the live face outline (no outward growth): growing
    # past it leaves a thin bright skin rim over dark hair / hood, which looks
    # like a glowing outline in side view.
    outer_alpha = cv2.GaussianBlur(
        base.astype(np.float32) / 255.0, (0, 0), sigmaX=max(0.6, 0.8 * float(feather))
    )
    return combined, outer_alpha


# --------------------------------------------------------------------------- #
# Source attribute transfer: beard / moustache / glasses
# --------------------------------------------------------------------------- #

def _landmark_poly_mask(points: np.ndarray, size: int, expand: float = 1.0, blur: float = 0.0) -> np.ndarray:
    """Anti-aliased filled convex hull of landmark points, optionally expanded/blurred."""
    p = np.asarray(points, dtype=np.float32)
    center = p.mean(axis=0, keepdims=True)
    p = center + (p - center) * float(expand)
    hull = cv2.convexHull(p)
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(hull * 16.0).astype(np.int32), 255, cv2.LINE_AA, shift=4)
    out = mask.astype(np.float32) / 255.0
    if blur > 0.0:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=float(blur))
    return out


def extract_source_attributes(
    image_bgr: np.ndarray,
    pts: np.ndarray,
    size: int = 256,
) -> Optional[Dict[str, np.ndarray]]:
    """
    Pull the source person's beard / moustache and glasses into a 256x256
    canonical RGBA-style layer (colour crop + soft alpha).

    The source face is aligned with the same zoomed template as the live face
    (256 = 2 x 128 canonical pixels, so the layer stays sharp).

      * glasses: the selfie-multiclass segmentation model (already used for
        live hair) has an "others" class that cleanly segments eyeglass frames
        and tinted lenses.  Only detections in the eye band are kept, so props
        or clothing in the source photo are ignored.
      * beard / moustache: candidates are dark, textured pixels within the
        beard zone (around the mouth, chin and along the jaw; lips and nose
        excluded).  The region is only accepted when it is both dense enough
        and its colour differs from the skin (median Lab chroma shift), which
        rejects cheekbone shadows, smile lines and clean-shaven faces.
    """
    kps = five_keypoints(pts)
    m = alignment_matrix(kps, size, SWAP_ZOOM)
    crop = cv2.warpAffine(
        image_bgr, m, (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    canon = transform_points(pts, m)

    face_m = _landmark_poly_mask(canon[FACE_OVAL_IDX], size, 1.0, 0.0)
    core = face_m > 0.5
    if int(core.sum()) < 100:
        return None

    lab8 = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab8[:, :, 0] * (100.0 / 255.0)
    A = lab8[:, :, 1] - 128.0
    B = lab8[:, :, 2] - 128.0
    vals_l, vals_a, vals_b = L[core], A[core], B[core]
    skin_l = float(np.median(vals_l))
    skin_a = float(np.median(vals_a))
    skin_b = float(np.median(vals_b))
    chroma_dist = np.sqrt((A - skin_a) ** 2 + (B - skin_b) ** 2)
    dark = np.clip((skin_l - L - 7.0) / 13.0, 0.0, 1.0)
    dark = dark * dark * (3.0 - 2.0 * dark)

    # Local texture: beard / moustache hairs produce strong high-frequency
    # luminance variance; smooth shading (even when dark) does not.
    hp = L - cv2.GaussianBlur(L, (0, 0), sigmaX=2.0)
    tex = cv2.GaussianBlur(np.abs(hp), (0, 0), sigmaX=1.3)
    tex_s = np.clip((tex - 1.2) / 3.0, 0.0, 1.0)
    tex_s = tex_s * tex_s * (3.0 - 2.0 * tex_s)

    eye_l = 0.5 * (canon[33] + canon[133])
    eye_r = 0.5 * (canon[362] + canon[263])
    iod = max(1.0, float(np.linalg.norm(eye_r - eye_l)))
    eye_y = 0.5 * float(eye_l[1] + eye_r[1])
    nose = canon[4]
    chin = canon[152]

    # ---- beard / moustache -------------------------------------------------
    chin_len = max(1.0, float(np.linalg.norm(chin - nose)))
    mouth_center = canon[OUTER_MOUTH_IDX].mean(axis=0)
    # Beard grows around the mouth and along the jaw / chin, not on the upper
    # cheeks: restricting the candidate zone keeps cheekbone shadows and
    # nasolabial shading from being mistaken for a beard.
    zone_mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(
        zone_mask,
        (int(round(float(mouth_center[0]))), int(round(float(mouth_center[1]) + 0.08 * chin_len))),
        (max(6, int(round(0.70 * iod))), max(6, int(round(0.58 * chin_len)))),
        0, 0, 360, 255, -1, cv2.LINE_AA,
    )
    oval_chain = canon[FACE_OVAL_IDX[8:29]].astype(np.float32)  # temple -> jaw -> chin -> jaw -> temple
    jaw_mask = np.zeros((size, size), dtype=np.uint8)
    thick = max(5, int(round(0.36 * iod)))
    for a, b in zip(oval_chain[:-1], oval_chain[1:]):
        cv2.line(
            jaw_mask,
            (int(round(float(a[0]))), int(round(float(a[1])))),
            (int(round(float(b[0]))), int(round(float(b[1])))),
            255, thickness=thick, lineType=cv2.LINE_AA,
        )
    jaw_mask = cv2.GaussianBlur(jaw_mask, (0, 0), sigmaX=max(1.0, 0.24 * thick))
    beard_zone = np.maximum(zone_mask.astype(np.float32), jaw_mask.astype(np.float32)) / 255.0
    mouth_m = _landmark_poly_mask(canon[OUTER_MOUTH_IDX], size, 1.10, 0.9)
    nose_mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(
        nose_mask,
        (int(round(float(nose[0]))), int(round(float(nose[1]) - 0.10 * iod))),
        (max(3, int(round(0.25 * iod))), max(3, int(round(0.15 * iod)))),
        0, 0, 360, 255, -1, cv2.LINE_AA,
    )
    nose_m = cv2.GaussianBlur(nose_mask.astype(np.float32) / 255.0, (0, 0), sigmaX=0.9)
    beard_ev = dark * (0.20 + 0.80 * tex_s)
    beard_raw = np.clip((beard_ev - 0.36) / 0.26, 0.0, 1.0)
    beard_raw = beard_raw * beard_raw * (3.0 - 2.0 * beard_raw)
    beard_cand = beard_raw * beard_zone * (face_m > 0.35).astype(np.float32) * (1.0 - mouth_m) * (1.0 - nose_m)

    # Verify the candidate region really is facial hair (not cheek/jaw shadow).
    # Real beards are dense in the zone AND their Lab chroma differs from the
    # person's skin; shadows mostly lower L only.
    sel = beard_cand > 0.30
    zone_area = max(1.0, float((beard_zone > 0.5).sum()))
    coverage = float(sel.sum()) / zone_area
    chroma_med = float(np.median(chroma_dist[sel])) if bool(sel.any()) else 0.0
    beard = np.zeros((size, size), dtype=np.float32)
    if coverage >= 0.085 and chroma_med >= 7.0:
        # Confirmed beard: collect the rest of it with a slightly wider cheek /
        # jaw zone (the strict zone above is only for the yes/no decision).
        full_zone = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(
            full_zone,
            (int(round(float(mouth_center[0]))), int(round(float(mouth_center[1]) + 0.08 * chin_len))),
            (max(6, int(round(0.84 * iod))), max(6, int(round(0.62 * chin_len)))),
            0, 0, 360, 255, -1, cv2.LINE_AA,
        )
        full_jaw = np.zeros((size, size), dtype=np.uint8)
        thick_full = max(5, int(round(0.42 * iod)))
        for a, b in zip(oval_chain[:-1], oval_chain[1:]):
            cv2.line(
                full_jaw,
                (int(round(float(a[0]))), int(round(float(a[1])))),
                (int(round(float(b[0]))), int(round(float(b[1])))),
                255, thickness=thick_full, lineType=cv2.LINE_AA,
            )
        full_jaw = cv2.GaussianBlur(full_jaw, (0, 0), sigmaX=max(1.0, 0.24 * thick_full))
        beard_zone_full = np.maximum(full_zone.astype(np.float32), full_jaw.astype(np.float32)) / 255.0
        # Now that a beard is confirmed, use the full "darker than skin" map
        # inside the wider zone (not the strict texture-gated map), so solid
        # beard masses are covered instead of speckled fragments.
        base = dark * beard_zone_full * (face_m > 0.35).astype(np.float32) * (1.0 - mouth_m) * (1.0 - nose_m)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats((base > 0.18).astype(np.uint8), 8)
        keep = np.zeros((size, size), dtype=np.float32)
        for lbl in range(1, n_lbl):
            if int(stats[lbl, cv2.CC_STAT_AREA]) >= 20:
                keep[labels == lbl] = 1.0
        base = base * keep
        core_mask = (base > 0.55).astype(np.uint8)
        core_mask = cv2.morphologyEx(core_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        closed = cv2.GaussianBlur(core_mask.astype(np.float32), (0, 0), sigmaX=1.1)
        beard = np.clip(np.maximum(base, closed * 0.90), 0.0, 1.0)
        beard = cv2.GaussianBlur(beard, (0, 0), sigmaX=0.55)

    # ---- glasses: "others" class of the selfie multiclass model ------------
    glasses = np.zeros((size, size), dtype=np.float32)
    gx0 = max(0.0, float(canon[[33, 133], 0].min()) - 0.38 * iod)
    gx1 = min(float(size), float(canon[[362, 263], 0].max()) + 0.38 * iod)
    gy0 = max(0.0, eye_y - 0.44 * iod)
    gy1 = min(float(size), eye_y + 0.52 * iod)
    band = np.zeros((size, size), dtype=np.float32)
    if gx1 - gx0 >= 4 and gy1 - gy0 >= 4:
        band[int(np.floor(gy0)):int(np.ceil(gy1)), int(np.floor(gx0)):int(np.ceil(gx1))] = 1.0
    interp = _create_hair_interpreter()
    if interp is not None:
        try:
            inp = interp.get_input_details()[0]
            out_idx = interp.get_output_details()[0]["index"]
            seg_size = int(inp["shape"][1])
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            x = cv2.resize(rgb, (seg_size, seg_size), interpolation=cv2.INTER_AREA)
            x = (x.astype(np.float32) * (1.0 / 255.0))[None, ...]
            interp.set_tensor(inp["index"], x)
            interp.invoke()
            out = interp.get_tensor(out_idx)
            if out.shape[:3] == (1, seg_size, seg_size) and out.shape[3] > 5:
                c5 = np.asarray(out[0, :, :, 5], dtype=np.float32)
                if c5.shape != (size, size):
                    c5 = cv2.resize(c5, (size, size), interpolation=cv2.INTER_LINEAR)
                # Logits: <0 is background for this class, >1.5 is a confident
                # accessory.  Soft ramp keeps anti-aliased frame edges.
                p5 = np.clip((c5 - 0.15) / 1.35, 0.0, 1.0)
                p5 = p5 * p5 * (3.0 - 2.0 * p5)
                # The model also marks the lens interior as "others".  Clear
                # lenses with glare / reflections would then paste a milky
                # patch over the swapped eye.  Inside the eye ellipses only
                # keep what is actually dark (dark / tinted lenses, dark rims
                # crossing the ellipse); bright lens glare and plain eyelid
                # skin are dropped so the swapped eyes stay visible.
                socket = np.zeros((size, size), dtype=np.uint8)
                for ec in (eye_l, eye_r):
                    cv2.ellipse(
                        socket,
                        (int(round(float(ec[0]))), int(round(float(ec[1])))),
                        (max(4, int(round(0.38 * iod))), max(3, int(round(0.29 * iod)))),
                        0, 0, 360, 255, -1, cv2.LINE_AA,
                    )
                socket_f = cv2.GaussianBlur(socket.astype(np.float32) / 255.0, (0, 0), sigmaX=1.0)
                l_ratio = L / max(float(skin_l), 1.0)
                dark_gate = np.clip((0.80 - l_ratio) / 0.30, 0.0, 1.0)
                dark_gate = dark_gate * dark_gate * (3.0 - 2.0 * dark_gate)
                lens_gate = 1.0 - socket_f * (1.0 - dark_gate)
                glasses = cv2.GaussianBlur(p5 * band * lens_gate, (0, 0), sigmaX=0.45)
        except Exception as exc:  # noqa: BLE001
            print(f"[face_swap] Source glasses detection failed: {exc}")

    alpha = np.clip(np.maximum(beard, glasses), 0.0, 1.0)
    alpha[alpha < 0.035] = 0.0
    if int((alpha > 0.15).sum()) < 12:
        return None
    return {
        "color": np.ascontiguousarray(crop),
        "alpha": np.ascontiguousarray(alpha, dtype=np.float32),
        "has_beard": np.asarray(bool(float(beard.max(initial=0.0)) > 0.2)),
        "has_glasses": np.asarray(bool(float(glasses.max(initial=0.0)) > 0.25)),
    }


# --------------------------------------------------------------------------- #
# Relighting, expression lock and hand occlusion
# --------------------------------------------------------------------------- #

def relight_swapped_face(
    swapped: np.ndarray,
    live: np.ndarray,
    alpha: np.ndarray,
    luma_strength: float,
    color_strength: float,
) -> np.ndarray:
    """
    Transfer low-frequency illumination from the live frame onto the generated
    face.  Only the *relative* light direction / shadow pattern and local colour
    spill are moved (the global mean is removed), so the source person's skin
    tone and identity are not washed out toward the streamer's skin tone.
    """
    if luma_strength <= 0.01 and color_strength <= 0.01:
        return swapped
    ys, xs = np.where(alpha > 0.004)
    if len(xs) < 100:
        return swapped
    h, w = alpha.shape
    pad = 16
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return swapped

    roi = (slice(y0, y1), slice(x0, x1))
    m = np.clip(alpha[roi], 0.0, 1.0).astype(np.float32)
    core = m > 0.55
    if int(core.sum()) < 50:
        return swapped
    bh, bw = m.shape

    # All lighting is low-frequency, so estimate it on a tiny copy (<= ~72 px)
    # and upsample the resulting gain / colour-offset fields.  This is ~40x
    # faster than blurring the full-resolution face with a huge kernel.
    k = max(1, int(round(max(bh, bw) / 72.0)))
    sw, sh = max(8, bw // k), max(8, bh // k)
    m_s = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA)
    core_s = (m_s > 0.55).astype(np.float32)
    if float(core_s.sum()) < 8.0:
        return swapped
    swap_s = cv2.resize(swapped[roi], (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    live_s = cv2.resize(live[roi], (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    swap_l_y = cv2.cvtColor(np.clip(swap_s, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    live_l_y = cv2.cvtColor(np.clip(live_s, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)

    # Wide blur -> only broad lighting gradients, not facial features.
    sigma = max(1.5, 0.16 * float(max(sw, sh)))
    den = cv2.GaussianBlur(m_s, (0, 0), sigmaX=sigma) + 1e-3

    out_roi = swapped[roi].astype(np.float32)

    if luma_strength > 0.01:
        s_l = cv2.GaussianBlur(swap_l_y * m_s, (0, 0), sigmaX=sigma) / den
        l_l = cv2.GaussianBlur(live_l_y * m_s, (0, 0), sigmaX=sigma) / den
        ratio = (l_l + 4.0) / (s_l + 4.0)
        mean_ratio = float((ratio * core_s).sum() / core_s.sum())
        local = np.clip(ratio / max(mean_ratio, 1e-3), 0.78, 1.26)
        gain = cv2.resize(1.0 + luma_strength * (local - 1.0), (bw, bh), interpolation=cv2.INTER_LINEAR)
        out_roi *= gain[:, :, None]

    if color_strength > 0.01:
        # Local colour spill (coloured light / screen glow) in BGR.
        for channel in range(3):
            s_c = cv2.GaussianBlur(swap_s[:, :, channel] * m_s, (0, 0), sigmaX=sigma) / den
            l_c = cv2.GaussianBlur(live_s[:, :, channel] * m_s, (0, 0), sigmaX=sigma) / den
            diff = l_c - s_c
            mean_diff = float((diff * core_s).sum() / core_s.sum())
            local_diff = np.clip(diff - mean_diff, -14.0, 14.0)
            delta = cv2.resize(color_strength * local_diff, (bw, bh), interpolation=cv2.INTER_LINEAR)
            out_roi[:, :, channel] += delta

    out = swapped.copy()
    out[roi] = np.clip(out_roi, 0.0, 255.0).astype(np.uint8)
    return out


def sharpen_swapped_face(
    swapped: np.ndarray,
    live: np.ndarray,
    alpha: np.ndarray,
    strength: float,
) -> np.ndarray:
    """
    Bring back the crispness the 128px InSwapper face loses when it is upscaled
    to webcam resolution.  Only luminance is touched (no colour fringing), and
    only inside the face (alpha interior), so the feathered border stays soft.

      1. unsharp mask at a radius that follows the actual upscale factor;
      2. add part of the live camera's fine detail (pores, lashes, lip edges).
    """
    if strength <= 0.01 or swapped.size == 0:
        return swapped
    # Keep the sharpening strictly inside the face: the outer rim is live
    # camera skin and a hard unsharp next to the live hair / face boundary
    # draws a dark halo that looks like a line around the cheek.
    interior = np.clip((alpha - 0.72) / 0.22, 0.0, 1.0).astype(np.float32)
    if float(interior.max(initial=0.0)) < 0.05:
        return swapped
    ys, xs = np.where(alpha > 0.5)
    if len(xs) < 64:
        return swapped
    face_px = float(max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)))
    # The face fills roughly 150 px of the 128 px alignment crop after zoom.
    upscale = max(0.6, face_px / 150.0)
    sigma = float(np.clip(0.55 * upscale, 0.7, 2.6))

    ycc_s = cv2.cvtColor(swapped, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    y = ycc_s[:, :, 0]
    # 1) edge crispness: sharp unsharp at ~1 px radius (overshoot clamped so
    #    dark/bright halos cannot form around eyes, nostrils or the face rim)
    blur = cv2.GaussianBlur(y, (0, 0), sigmaX=sigma, sigmaY=sigma)
    y = y + np.clip(y - blur, -16.0, 16.0) * (1.20 * float(strength))
    # 2) local contrast ("clarity"): coarser unsharp so eyes, brows, lips and
    #    the nose do not melt into a flat 128 px blur after upscaling.
    blur_wide = cv2.GaussianBlur(y, (0, 0), sigmaX=sigma * 2.2, sigmaY=sigma * 2.2)
    y = y + np.clip(y - blur_wide, -20.0, 20.0) * (0.55 * float(strength))

    ycc_l = cv2.cvtColor(live, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    live_y = ycc_l[:, :, 0]
    live_fine = live_y - cv2.GaussianBlur(live_y, (0, 0), sigmaX=1.0, sigmaY=1.0)
    y = y + np.clip(live_fine, -28.0, 28.0) * (0.70 * float(strength))

    ycc_s[:, :, 0] = np.clip(y, 0.0, 255.0)
    sharp = cv2.cvtColor(np.clip(ycc_s + 0.5, 0.0, 255.0).astype(np.uint8), cv2.COLOR_YCrCb2BGR)
    m = interior[:, :, None]
    out = sharp.astype(np.float32) * m + swapped.astype(np.float32) * (1.0 - m)
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def blend_live_region(
    output: np.ndarray,
    live: np.ndarray,
    pts: np.ndarray,
    indices: Sequence[int],
    expand: float,
    sigma: float,
    strength: float,
) -> np.ndarray:
    """Feathered blend of live pixels inside a convex landmark region."""
    if strength <= 0.01:
        return output
    p = pts[np.asarray(indices, dtype=np.int32)].astype(np.float32)
    center = p.mean(axis=0)
    p = center + (p - center) * expand
    hull = cv2.convexHull(p)
    x, y, bw, bh = cv2.boundingRect(hull)
    pad = int(3.0 * sigma) + 2
    h, w = output.shape[:2]
    x0, x1 = max(0, x - pad), min(w, x + bw + pad)
    y0, y1 = max(0, y - pad), min(h, y + bh + pad)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return output

    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillConvexPoly(
        mask, np.round((hull - np.array([x0, y0], dtype=np.float32)) * 16.0).astype(np.int32),
        255, cv2.LINE_AA, shift=4,
    )
    a = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigmaX=sigma)
    a = np.clip(a * strength, 0.0, 1.0)[:, :, None]
    roi = (slice(y0, y1), slice(x0, x1))
    merged = live[roi].astype(np.float32) * a + output[roi].astype(np.float32) * (1.0 - a)
    output[roi] = np.clip(merged + 0.5, 0.0, 255.0).astype(np.uint8)
    return output


def aperture_ratio(pts: np.ndarray, top: int, bottom: int, left: int, right: int) -> float:
    vertical = float(np.linalg.norm(pts[top] - pts[bottom]))
    horizontal = float(np.linalg.norm(pts[left] - pts[right])) + 1e-6
    return vertical / horizontal


def apply_expression_lock(
    output: np.ndarray,
    live: np.ndarray,
    raw_pts: np.ndarray,
    eye_lock: float,
    mouth_lock: float,
) -> np.ndarray:
    """
    InSwapper already follows the target expression well.  This adds a
    feathered live-pixel safety net for the two places where a 128px model can
    fail: a fully closed eye, and teeth/tongue inside a wide-open mouth.
    """
    # Per-eye blink protection (fades out completely while the eye is open).
    for ring, top, bottom, left, right in (
        (LEFT_EYE_RING, 159, 145, 33, 133),
        (RIGHT_EYE_RING, 386, 374, 362, 263),
    ):
        ratio = aperture_ratio(raw_pts, top, bottom, left, right)
        closure = 1.0 - smoothstep(0.085, 0.185, ratio)
        strength = eye_lock * closure
        if strength > 0.015:
            output = blend_live_region(output, live, raw_pts, ring, 1.10, 2.0, strength)

    # Inner mouth protection (only while the mouth is open enough to show inside).
    mouth_ratio = aperture_ratio(raw_pts, 13, 14, 78, 308)
    openness = smoothstep(0.055, 0.155, mouth_ratio)
    strength = mouth_lock * openness
    if strength > 0.015:
        output = blend_live_region(output, live, raw_pts, INNER_MOUTH_IDX, 1.04, 1.7, strength)
    return output


class HandOcclusion:
    """
    Detect hands in a background thread and return a soft matte so fingers stay
    in front of the swap.  MediaPipe Hands needs ~20 ms per frame on CPU; doing
    it on a worker keeps the main swap loop at full speed (the matte trails the
    hand by roughly one frame, which is imperceptible for occlusion).
    """

    def __init__(self, active: bool = True) -> None:
        # `active` is a live switch (the Settings tab can toggle occlusion
        # without restarting); the worker thread always exists.
        self.active = bool(active)
        self.hold_seconds = 0.20
        self._hands = None
        self._lock = threading.Lock()
        self._pending: Optional[Tuple[np.ndarray, int, int, float]] = None
        self._matte: Optional[Tuple[np.ndarray, int, int]] = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._thread = threading.Thread(target=self._run, name="hand-occlusion", daemon=True)
        self._thread.start()

    def submit(self, rgb_small: np.ndarray, width: int, height: int, now: float) -> None:
        """Hand the current frame to the worker (non-blocking)."""
        if not self.active:
            return
        with self._lock:
            self._pending = (rgb_small, width, height, now)
        self._wake.set()

    def latest(self) -> Optional[Tuple[np.ndarray, int, int]]:
        if not self.active:
            return None
        with self._lock:
            return self._matte

    def _run(self) -> None:
        # The MediaPipe graph is created and used only on this worker thread.
        hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,  # fastest model; enough for a touch/occlusion matte
            min_detection_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        last_hands: Optional[List[np.ndarray]] = None
        last_seen = 0.0
        try:
            while not self._stop.is_set():
                self._wake.wait(timeout=0.15)
                self._wake.clear()
                with self._lock:
                    job = self._pending
                    self._pending = None
                if not self.active:
                    last_hands = None
                    with self._lock:
                        self._matte = None
                    continue
                if job is None:
                    if last_hands is not None and time.perf_counter() - last_seen > self.hold_seconds:
                        last_hands = None
                        with self._lock:
                            self._matte = None
                    continue
                rgb, width, height, now = job
                if self._stop.is_set():
                    break
                result = hands.process(rgb)
                if result.multi_hand_landmarks:
                    last_hands = [
                        np.array([[lm.x * width, lm.y * height] for lm in hand.landmark], dtype=np.float32)
                        for hand in result.multi_hand_landmarks
                    ]
                    last_seen = now
                elif last_hands is not None and now - last_seen > self.hold_seconds:
                    last_hands = None
                matte = self._build_mask(last_hands, width, height) if last_hands else None
                with self._lock:
                    self._matte = matte
        finally:
            hands.close()

    @staticmethod
    def _build_mask(hands: List[np.ndarray], width: int, height: int) -> Optional[Tuple[np.ndarray, int, int]]:
        full_mask = np.zeros((height, width), dtype=np.uint8)
        drew_any = False
        for hand in hands:
            span = float(max(np.ptp(hand[:, 0]), np.ptp(hand[:, 1])))
            if span < 16.0:
                continue
            radius = max(4, int(span * 0.055))
            # Palm first, then one thick stroke per finger bone.
            palm = cv2.convexHull(hand[HAND_PALM_IDX].astype(np.float32))
            cv2.fillConvexPoly(
                full_mask, np.round(palm * 16.0).astype(np.int32), 255,
                lineType=cv2.LINE_AA, shift=4,
            )
            for a, b in HAND_BONES:
                pa = tuple(int(round(v * 16.0)) for v in hand[a])
                pb = tuple(int(round(v * 16.0)) for v in hand[b])
                cv2.line(full_mask, pa, pb, 255, thickness=radius * 2, lineType=cv2.LINE_AA, shift=4)
                cv2.circle(full_mask, pa, radius, 255, thickness=-1, lineType=cv2.LINE_AA, shift=4)
                cv2.circle(full_mask, pb, radius, 255, thickness=-1, lineType=cv2.LINE_AA, shift=4)
            drew_any = True
        if not drew_any:
            return None

        # Crop to the tight ROI right away; the matte is stored as
        # (alpha_roi, x0, y0) so later per-frame blending touches few pixels.
        ys, xs = np.where(full_mask > 0)
        pad = int(3 * 2.2) + 2
        x0, x1 = max(0, int(xs.min()) - pad), min(width, int(xs.max()) + pad + 1)
        y0, y1 = max(0, int(ys.min()) - pad), min(height, int(ys.max()) + pad + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        roi_mask = full_mask[y0:y1, x0:x1]
        roi_mask = cv2.dilate(roi_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
        alpha_roi = cv2.GaussianBlur(roi_mask.astype(np.float32) / 255.0, (0, 0), sigmaX=2.2)
        return np.clip(alpha_roi, 0.0, 1.0), x0, y0

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


def overlay_hand_occlusion(
    output: np.ndarray, live: np.ndarray, matte: Tuple[np.ndarray, int, int], strength: float
) -> np.ndarray:
    if strength <= 0.01:
        return output
    alpha_roi, x0, y0 = matte
    h, w = alpha_roi.shape
    a = (alpha_roi * strength)[:, :, None]
    roi = (slice(y0, y0 + h), slice(x0, x0 + w))
    merged = live[roi].astype(np.float32) * a + output[roi].astype(np.float32) * (1.0 - a)
    output[roi] = np.clip(merged + 0.5, 0.0, 255.0).astype(np.uint8)
    return output


# --------------------------------------------------------------------------- #
# Hair occlusion (live hair stays in front of the generated face)
# --------------------------------------------------------------------------- #

def _create_hair_interpreter():  # noqa: ANN202
    """Build the LiteRT/TFLite interpreter for the 256x256 selfie segmentation."""
    if not HAIR_MODEL_PATH.exists():
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                from ai_edge_litert.interpreter import Interpreter  # type: ignore
            except Exception:  # noqa: BLE001
                from tflite_runtime.interpreter import Interpreter  # type: ignore
    except Exception as exc:  # noqa: BLE001
        print(f"[face_swap] Hair occlusion disabled (run: py -3.10 -m pip install ai-edge-litert) [{exc}]")
        return None
    try:
        interp = Interpreter(model_path=str(HAIR_MODEL_PATH), num_threads=4)
        interp.allocate_tensors()
        return interp
    except Exception as exc:  # noqa: BLE001
        print(f"[face_swap] Hair occlusion disabled (model failed to load: {exc})")
        return None


class HairOcclusion:
    """
    Segment hair (the fringe / hairline that hangs over the face) in a
    background thread.  ~35-40 ms per frame on CPU, so it runs off the main
    loop; the matte is aligned to the current frame with the face keypoints
    before it is blended, which hides the one-frame delay even when the head
    moves.  Result: live hair pixels are drawn on top of the swapped face.
    """

    def __init__(self, active: bool = True) -> None:
        self._interp = _create_hair_interpreter()
        self.available = self._interp is not None
        # Live switch: the worker thread stays alive, Settings can toggle it.
        self.active = bool(active) and self.available
        self._lock = threading.Lock()
        self._pending: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
        self._matte: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._skin: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if self.available:
            self._thread = threading.Thread(target=self._run, name="hair-occlusion", daemon=True)
            self._thread.start()

    def submit(self, rgb_small: np.ndarray, kps_small: np.ndarray, now: float) -> None:
        """Hand the current small RGB frame + 5 face keypoints to the worker."""
        if not (self.active and self.available):
            return
        with self._lock:
            self._pending = (rgb_small, kps_small, now)
        self._wake.set()

    def latest(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Return (hair_alpha_256, keypoints_of_analysed_frame) or None."""
        if not (self.active and self.available):
            return None
        with self._lock:
            return self._matte

    def latest_skin(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Return (body_skin_alpha_256, keypoints_of_analysed_frame) or None.

        Body skin in front of the face is a hand / fingers covering the mouth
        or cheek; drawing the live pixels back there keeps the swap from
        painting lips/teeth across the hand.
        """
        if not (self.active and self.available):
            return None
        with self._lock:
            return self._skin

    def _run(self) -> None:
        interp = self._interp
        prev_alpha: Optional[np.ndarray] = None
        prev_skin: Optional[np.ndarray] = None
        prev_kps: Optional[np.ndarray] = None
        try:
            inp = interp.get_input_details()[0]  # type: ignore[union-attr]
            out_idx = interp.get_output_details()[0]["index"]  # type: ignore[union-attr]
            size = int(inp["shape"][1])
            while not self._stop.is_set():
                self._wake.wait(timeout=0.15)
                self._wake.clear()
                with self._lock:
                    job = self._pending
                    self._pending = None
                if job is None or self._stop.is_set():
                    continue
                if not self.active:
                    prev_alpha = prev_skin = prev_kps = None
                    with self._lock:
                        self._matte = None
                        self._skin = None
                    continue
                rgb, kps, now = job
                try:
                    x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
                    x = (x.astype(np.float32) * (1.0 / 255.0))[None, ...]
                    interp.set_tensor(inp["index"], x)  # type: ignore[union-attr]
                    interp.invoke()  # type: ignore[union-attr]
                    out = interp.get_tensor(out_idx)  # type: ignore[union-attr]
                except Exception as exc:  # noqa: BLE001
                    print(f"[face_swap] Hair segmentation failed: {exc}")
                    self.available = False
                    self.active = False
                    break
                logits = np.asarray(out[0], dtype=np.float32)
                hair = logits[:, :, HAIR_SEG_CLASS]
                # Keep soft strand edges, drop the model's low-confidence noise.
                alpha = np.clip((hair - 0.12) / 0.70, 0.0, 1.0).astype(np.float32)
                # Body-skin class = hands / fingers.  Convert logits to a
                # probability with a softmax so a single threshold works for
                # bright and dark skin alike.
                shifted = logits - logits.max(axis=-1, keepdims=True)
                exp = np.exp(shifted)
                body = exp[:, :, BODY_SKIN_SEG_CLASS] / np.maximum(exp.sum(axis=-1), 1e-6)
                skin = np.clip((body - 0.35) / 0.35, 0.0, 1.0).astype(np.float32)
                has_hair = float(alpha.max(initial=0.0)) >= 0.05
                has_skin = float(skin.max(initial=0.0)) >= 0.05
                if not has_hair:
                    alpha = np.zeros_like(alpha)
                    prev_alpha = None
                if not has_skin:
                    skin = np.zeros_like(skin)
                    prev_skin = None

                # Temporal smoothing in the 256x256 segmentation space.  The
                # previous matte is first moved onto the new head pose; if the
                # pose change is implausible (tracking jump / scale pop), skip
                # the blend so it can never smear old hair across the face.
                kps_arr = np.asarray(kps, dtype=np.float32)
                h_rgb, w_rgb = rgb.shape[:2]
                kps256 = kps_arr * np.array([size / max(1, w_rgb), size / max(1, h_rgb)], dtype=np.float32)
                smooth_hair = alpha
                smooth_skin = skin
                if prev_kps is not None and (has_hair or has_skin):
                    try:
                        sk = umeyama_similarity(prev_kps, kps256)
                        scale = float(np.hypot(sk[0, 0], sk[1, 0]))
                        shift = float(np.hypot(sk[0, 2], sk[1, 2]))
                        jump = float(np.linalg.norm(transform_points(prev_kps, sk) - kps256, axis=1).max())
                        plausible = 0.72 <= scale <= 1.38 and shift <= 30.0 and jump <= 34.0
                    except Exception:  # noqa: BLE001
                        plausible = False
                    if plausible:
                        if prev_alpha is not None and has_hair:
                            prev_w = cv2.warpAffine(
                                prev_alpha, sk, (size, size), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
                            )
                            smooth_hair = (0.45 * alpha + 0.55 * prev_w).astype(np.float32)
                        if prev_skin is not None and has_skin:
                            prev_s = cv2.warpAffine(
                                prev_skin, sk, (size, size), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
                            )
                            smooth_skin = (0.50 * skin + 0.50 * prev_s).astype(np.float32)
                prev_alpha = smooth_hair if has_hair else None
                prev_skin = smooth_skin if has_skin else None
                prev_kps = kps256
                with self._lock:
                    self._matte = (smooth_hair, kps_arr) if has_hair else None
                    self._skin = (smooth_skin, kps_arr) if has_skin else None
        finally:
            self._interp = None

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


def overlay_hair_occlusion(
    output: np.ndarray,
    live: np.ndarray,
    matte: Optional[Tuple[np.ndarray, np.ndarray]],
    new_kps_small: Optional[np.ndarray],
    proc_w: int,
    proc_h: int,
    strength: float,
    clip_bbox: Optional[Tuple[int, int, int, int]] = None,
    max_y: Optional[float] = None,
    coverage_cap: float = 0.58,
    soft_y: Optional[float] = None,
) -> np.ndarray:
    """
    Put the streamer's hair back in front of the swapped face.  The matte was
    computed for an earlier frame; it is warped with the similarity transform
    between the old and current face keypoints so it sticks to the head.

    Safety limits: implausible pose jumps are rejected, the overlay never goes
    below `max_y` (the current nose-tip line, in detection-frame pixels) so a
    bad hair mask cannot repaint the mouth / cheeks / chin, and its mean alpha
    inside the blended window is capped so it cannot cover the whole face.
    """
    if strength <= 0.01 or matte is None or new_kps_small is None:
        return output
    alpha256, old_kps = matte
    try:
        old_pts = np.asarray(old_kps, dtype=np.float32)
        new_pts = np.asarray(new_kps_small, dtype=np.float32)
        if (
            alpha256.ndim != 2 or old_pts.shape != new_pts.shape
            or old_pts.shape != (5, 2) or not np.isfinite(new_pts).all()
        ):
            return output
        span = float(max(np.ptp(new_pts[:, 0]), np.ptp(new_pts[:, 1])))
        if span < 8.0:
            return output
        if float(np.abs(old_pts - new_pts).max()) > max(85.0, 0.85 * span):
            return output  # tracking jumped; wait for the next matte
        m = umeyama_similarity(old_pts, new_pts)
        m_scale = float(np.hypot(m[0, 0], m[1, 0]))
        m_shift = float(np.hypot(m[0, 2], m[1, 2]))
        if not (0.55 <= m_scale <= 1.80) or m_shift > max(70.0, 0.70 * span):
            return output  # zoom pop / teleport; never smear the matte
    except Exception:  # noqa: BLE001
        return output
    h256, w256 = alpha256.shape[:2]
    sx, sy = proc_w / float(w256), proc_h / float(h256)
    # Combine "256 matte -> analysed frame" with "analysed frame -> current frame".
    combo = np.array(
        [
            [m[0, 0] * sx, m[0, 1] * sy, m[0, 2]],
            [m[1, 0] * sx, m[1, 1] * sy, m[1, 2]],
        ],
        dtype=np.float32,
    )
    alpha = cv2.warpAffine(
        alpha256, combo, (proc_w, proc_h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )
    alpha = np.clip(alpha, 0.0, 1.0)
    if max_y is not None:
        # Keep the hair layer on the upper face (fringe / hairline / temples).
        y_lim = int(np.floor(float(max_y)))
        if y_lim <= 0:
            return output
        # Landmarks can sit slightly below the frame on a low camera; keep the
        # limit inside the matte so the ramp and the alpha slice stay aligned.
        y_lim = min(y_lim, int(proc_h))
        if y_lim < proc_h:
            alpha[y_lim:, :] = 0.0
        if soft_y is not None and float(soft_y) > 1.0:
            # Feather the lower hair limit so a turned head never shows a hard
            # horizontal edge where the overlay was cut.
            y_ramp0 = max(0, int(np.floor(y_lim - float(soft_y))))
            if y_lim > y_ramp0:
                ramp = np.linspace(0.0, 1.0, y_lim - y_ramp0, dtype=np.float32)[:, None]
                alpha[y_ramp0:y_lim, :] *= ramp
    ys, xs = np.where(alpha > 0.004)
    if len(xs) == 0:
        return output
    # Blend only where hair overlaps the swapped face: the intersection of the
    # hair bounding box with the face box (everything outside the face oval is
    # live pixels already, so blending there would be a no-op anyway).
    fh, fw = output.shape[:2]
    rx, ry = fw / float(proc_w), fh / float(proc_h)
    x0 = max(0, int(np.floor(xs.min() * rx)) - 1)
    x1 = min(fw, int(np.ceil(xs.max() * rx)) + 2)
    y0 = max(0, int(np.floor(ys.min() * ry)) - 1)
    y1 = min(fh, int(np.ceil(ys.max() * ry)) + 2)
    if clip_bbox is not None:
        x0 = max(x0, int(clip_bbox[0]))
        y0 = max(y0, int(clip_bbox[1]))
        x1 = min(x1, int(clip_bbox[2]))
        y1 = min(y1, int(clip_bbox[3]))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return output
    if (proc_w, proc_h) == (fw, fh):
        alpha_roi = alpha[y0:y1, x0:x1]
    else:
        sx0, sx1 = int(np.floor(x0 / rx)), min(proc_w, int(np.ceil(x1 / rx)))
        sy0, sy1 = int(np.floor(y0 / ry)), min(proc_h, int(np.ceil(y1 / ry)))
        alpha_roi = cv2.resize(alpha[sy0:sy1, sx0:sx1], (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    # Cap the mean coverage inside the blended window: a fringe is a partial
    # band of hair, never a full-face curtain.  Scaling the soft alpha keeps
    # strand edges while stopping a false-positive mask from hiding the swap.
    alpha_roi = np.maximum(alpha_roi, 0.0)
    if alpha_roi.size:
        mean_alpha = float(alpha_roi.mean())
        if coverage_cap > 0.0 and mean_alpha > coverage_cap:
            alpha_roi = alpha_roi * (coverage_cap / mean_alpha)
    w1 = np.ascontiguousarray(np.clip(alpha_roi * np.float32(strength), 0.0, 1.0), dtype=np.float32)
    w2 = np.ascontiguousarray(1.0 - w1, dtype=np.float32)
    roi = (slice(y0, y1), slice(x0, x1))
    output[roi] = cv2.blendLinear(live[roi], output[roi], w1, w2)
    return output


# --------------------------------------------------------------------------- #
# Landmark smoother
# --------------------------------------------------------------------------- #

class LandmarkSmoother:
    """
    Adaptive exponential smoother: strong filtering while still, almost no
    filtering during fast head movement so the swapped mask does not lag.
    """

    def __init__(self, min_smooth: float, max_smooth: float) -> None:
        self.min_smooth = clamp(min_smooth, 0.0, 0.9)
        self.max_smooth = clamp(max_smooth, self.min_smooth, 0.95)
        self.pts: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.pts = None

    def update(self, raw: np.ndarray) -> np.ndarray:
        if self.pts is None or self.pts.shape != raw.shape:
            self.pts = raw.copy()
            return raw
        speed = float(np.linalg.norm(raw - self.pts, axis=1).mean())
        high_motion = clamp((speed - 1.5) / 9.0, 0.0, 1.0)
        old_weight = self.max_smooth * (1.0 - high_motion) + self.min_smooth * high_motion
        self.pts = self.pts * old_weight + raw * (1.0 - old_weight)
        return self.pts


# --------------------------------------------------------------------------- #
# Swap engine
# --------------------------------------------------------------------------- #

class FaceSwapEngine:
    def __init__(self, cfg: Dict[str, object], cli) -> None:  # noqa: ANN001
        self._cli = cli
        self.swapper = NeuralFaceSwapper()
        print(f"[face_swap] ONNX Runtime providers: {', '.join(self.swapper.providers)}")

        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            # Lower thresholds keep tracking alive while the head turns toward
            # a side profile (0.5/0.5 lost the face around 3/4 view).
            min_detection_confidence=0.35,
            min_tracking_confidence=0.30,
        )
        # Detector-only fallback used when the tracking graph drops the face on
        # a strong head turn.  Static mode re-detects from scratch every call.
        self.face_mesh_static = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.20,
        )
        self.source_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=4,
            refine_landmarks=False,
            min_detection_confidence=0.35,
        )
        # Threads always exist; `_apply_tunables` switches them on/off live.
        self.hand_occlusion = HandOcclusion(active=False)
        self.hair_occlusion = HairOcclusion(active=False)
        self.smoother = LandmarkSmoother(float(DEFAULTS["min_smooth"]), float(DEFAULTS["max_smooth"]))

        self.latent: Optional[np.ndarray] = None
        self.src_canon: Optional[np.ndarray] = None
        self.loaded_key: Optional[Tuple[str, int, int]] = None
        self.last_pts: Optional[np.ndarray] = None  # for debug drawing
        self._last_face_time = 0.0

        # --- profile guard state --------------------------------------------
        self.profile_visibility = 1.0
        self.last_profile_visibility = 1.0
        self.last_yaw = 0.0
        self._guard_time: Optional[float] = None

        # --- smooth switching state -----------------------------------------
        # `current` is the face we are showing (or fading to); None means the
        # live/normal face.  `previous` is what was on screen before the
        # ongoing transition began.  Transitions between two faces morph the
        # identities; transitions to/from the normal face dissolve the swap.
        self.enabled = True
        self.current: Optional[Dict[str, object]] = None
        self.previous: Optional[Dict[str, object]] = None
        self.trans_start: Optional[float] = None
        self._loaded: Optional[Dict[str, object]] = None
        self._failed_key: Optional[Tuple[object, ...]] = None
        self._missing_warned: Optional[str] = None
        self._apply_tunables(cfg)

    def _apply_tunables(self, cfg: Dict[str, object]) -> None:
        """
        (Re)read every quality knob from config, with explicit CLI flags still
        taking precedence.  Called at startup and on every hot-reload, so the
        remote Settings tab changes take effect within ~0.15s without losing
        the current face or restarting the worker.
        """
        cli = self._cli

        def num(key: str, cli_attr: Optional[str], lo: float, hi: float) -> float:
            default = float(DEFAULTS[key])  # type: ignore[arg-type]
            cli_val = getattr(cli, cli_attr, None) if (cli is not None and cli_attr) else None
            raw = cfg_value(cfg, key, cli_val, default)
            try:
                val = float(raw)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                val = default
            return clamp(val, lo, hi)

        shape_cli = None
        if cli is not None:
            shape_cli = getattr(cli, "shape_strength", None)
            if shape_cli is None:
                shape_cli = getattr(cli, "proportion_strength", None)
        shape_raw = cfg_value(cfg, "shape_strength", shape_cli, DEFAULTS["shape_strength"])
        try:
            shape_val = float(shape_raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            shape_val = float(DEFAULTS["shape_strength"])  # type: ignore[arg-type]
        # Shape transfer is disabled: warping the aligned crop moved the
        # generated face off the live landmarks, so the paste either left a
        # dark hair rim (source narrower) or painted past the real face
        # (source wider).  The swap now always uses the live face shape/size.
        self.shape_strength = 0.0
        self.relight_strength = num("relight_strength", "relight_strength", 0.0, 1.0)
        self.color_strength = num("color_strength", "color_strength", 0.0, 1.0)
        self.edge_feather = num("edge_feather", "edge_feather", 0.8, 8.0)
        self.sharpness = num("sharpness", "sharpness", 0.0, 1.5)
        self.eye_lock = num("eye_lock", "eye_lock", 0.0, 1.0)
        self.mouth_lock = num("mouth_lock", "mouth_lock", 0.0, 1.0)
        self.occlusion_strength = num("occlusion", "occlusion", 0.0, 1.0)
        self.hair_occlusion_strength = num("hair_occlusion", "hair_occlusion", 0.0, 1.0)
        self.detail_transfer = num("detail_transfer", "detail_transfer", 0.0, 1.0)
        self.profile_guard = num("profile_guard", "profile_guard", 0.0, 1.0)
        self.fade_seconds = num("fade_seconds", "fade_seconds", 0.0, 3.0)
        self.min_smooth = num("min_smooth", "min_smooth", 0.0, 0.9)
        self.max_smooth = clamp(num("max_smooth", "max_smooth", 0.0, 0.95), self.min_smooth, 0.95)
        if hasattr(self, "smoother"):
            self.smoother.min_smooth = self.min_smooth
            self.smoother.max_smooth = self.max_smooth
        if hasattr(self, "hand_occlusion"):
            self.hand_occlusion.active = self.occlusion_strength > 0.01
        if hasattr(self, "hair_occlusion"):
            self.hair_occlusion.active = (
                self.hair_occlusion_strength > 0.01 or self.occlusion_strength > 0.01
            ) and self.hair_occlusion.available

    # -------------------------- source image loading ----------------------- #

    def _ensure_source(self, path: str, force: bool = False) -> Optional[Dict[str, object]]:
        """Load the image at `path` if it changed; return its cached source dict."""
        if not path:
            return None
        try:
            abs_path = os.path.abspath(path)
            stat = os.stat(abs_path)
            key = (abs_path, int(stat.st_mtime_ns), int(stat.st_size))
        except OSError:
            if self._missing_warned != path:
                print(f"[face_swap] Source image not found yet: {path}")
                self._missing_warned = path
            return None
        if not force and key == self.loaded_key and self._loaded is not None:
            return self._loaded
        if not force and key == self._failed_key:
            return None

        img = load_image_bgr(abs_path)
        if img is None:
            self._failed_key = key
            return None
        pts = detect_face_points(self.source_mesh, img)
        if pts is None:
            print(f"[face_swap] No face found in source image: {os.path.basename(abs_path)}")
            self._failed_key = key
            return None

        latent = self.swapper.source_latent(img, pts)
        # Same zoomed canonical space the live face is aligned into.
        m = alignment_matrix(five_keypoints(pts), ALIGNED_SIZE, SWAP_ZOOM)
        # Beard / glasses copy layer removed: the swap is always a clean face.
        src: Dict[str, object] = {
            "latent": latent,
            "canon": transform_points(pts, m),
            "attrs": None,
            "name": os.path.basename(abs_path),
        }
        self._loaded = src
        self.loaded_key = key
        self._failed_key = None
        self._missing_warned = None
        print(
            f"[face_swap] Loaded source face: {os.path.basename(abs_path)} "
            f"({img.shape[1]}x{img.shape[0]})"
        )
        return src

    def _transition_s(self, now: float) -> float:
        """Eased transition progress 0..1 (smoothstep)."""
        if self.trans_start is None or self.fade_seconds <= 1e-3:
            return 1.0
        p = clamp((now - self.trans_start) / self.fade_seconds, 0.0, 1.0)
        if p >= 1.0:
            return 1.0
        return p * p * (3.0 - 2.0 * p)

    @staticmethod
    def _blend_identity(a: Dict[str, object], b: Dict[str, object], s: float) -> Dict[str, object]:
        lat = (1.0 - s) * a["latent"] + s * b["latent"]  # type: ignore[operator]
        lat = (lat / max(float(np.linalg.norm(lat)), 1e-9)).astype(np.float32)
        canon = (1.0 - s) * a["canon"] + s * b["canon"]  # type: ignore[operator]
        return {"latent": lat, "canon": canon, "name": "blend"}

    def _start_transition(self, target: Optional[Dict[str, object]], now: float) -> None:
        if target is self.current:
            return  # already showing / already fading toward this target
        prev = self.previous
        cur = self.current
        if self.trans_start is not None:
            s = self._transition_s(now)
            if prev is not None and cur is not None:
                # Mid-morph A -> B, now switching to C: continue from the blend.
                prev = self._blend_identity(prev, cur, s)
            elif prev is not None and cur is None:
                prev = prev  # mid fade-out to normal: fade from that identity
            elif prev is None and cur is not None:
                prev = None  # mid fade-in from normal: start again from normal
        else:
            prev = cur
        self.previous = prev
        self.current = target
        self.trans_start = now
        if target is None:
            print("[face_swap] Normal face: fading swap out.")
        elif prev is None:
            print(f"[face_swap] Face ON: fading in '{target['name']}'.")
        else:
            print(f"[face_swap] Switching face: '{prev.get('name', '?')}' -> '{target['name']}'.")

    def apply_config(self, cfg: Dict[str, object], now: float, force: bool = False) -> bool:
        """
        Apply the controller's config: `enabled` (bool, default true),
        `source_image`, and every live quality knob (Settings tab).
        Switching faces or toggling 'Normal Face' starts a smooth transition
        instead of a hard cut.  Returns True if any swapped face is currently
        displayed or fading.
        """
        self._apply_tunables(cfg)
        self.enabled = bool(cfg.get("enabled", True))
        if not self.enabled:
            self._start_transition(None, now)
        else:
            path = str(cfg.get("source_image", "") or "")
            src = self._ensure_source(path, force=force)
            if src is not None:
                self._start_transition(src, now)
            # If the path is missing/unreadable/face-less, keep what is shown.
        if self.trans_start is not None and self._transition_s(now) >= 1.0:
            self.previous = self.current
            self.trans_start = None
        return self.current is not None or self.previous is not None

    def reload_source(self, path: str, force: bool = False, now: Optional[float] = None) -> bool:
        """Legacy helper: enable swapping with the given image (kept for scripts)."""
        return self.apply_config(
            {"enabled": True, "source_image": path}, time.perf_counter() if now is None else now, force=force
        )

    # ------------------------------ pose guard ----------------------------- #

    @staticmethod
    def _profile_yaw(pts: np.ndarray) -> float:
        """
        0 = facing the camera, grows toward 1 as the head turns sideways.
        InSwapper's 128px face is trained mostly on frontal faces; on a strong
        yaw the warped crop folds and glitches.  Yaw is estimated from the
        offset of the nose tip from the eye midpoint, normalised by face width.
        """
        try:
            eye_l = 0.5 * (pts[33] + pts[133])
            eye_r = 0.5 * (pts[362] + pts[263])
            face_width = float(np.linalg.norm(pts[454] - pts[234]))
            if face_width < 8.0:
                return 0.0
            eye_mid_x = 0.5 * float(eye_l[0] + eye_r[0])
            return abs(float(pts[4, 0]) - eye_mid_x) / (0.5 * face_width)
        except Exception:  # noqa: BLE001
            return 0.0

    # Keypoint weights for the yaw-aware alignment: the eyes and mouth corners
    # anchor the face on the head; the nose tip is almost ignored because on a
    # turned head it slides toward the silhouette and would drag the frontal
    # face crop off the features (the old side-view sliding / folding glitch).
    YAW_ALIGN_WEIGHTS = (1.0, 1.0, 0.05, 1.0, 1.0)

    @staticmethod
    def _face_pose(pts: np.ndarray) -> Tuple[float, float]:
        """
        Two 0..1 head-turn measures from the landmark mesh:

        turn    how far the head is turned (drives the yaw-aware alignment).
                Uses the nose offset from the eye midpoint and the
                foreshortening of the far eye (narrower when turned away).

        profile how close the head is to a pure side view (drives the fade-out
                guard).  In a real profile the nose tip reaches the outline of
                the face and one eye is strongly foreshortened; both are added
                to the nose-offset estimate.
        """
        try:
            eye_l = 0.5 * (pts[33] + pts[133])
            eye_r = 0.5 * (pts[362] + pts[263])
            oval = pts[FACE_OVAL_IDX]
            xmin = float(oval[:, 0].min())
            xmax = float(oval[:, 0].max())
            face_w = xmax - xmin
            if face_w < 8.0:
                return 0.0, 0.0
            eye_mid_x = 0.5 * float(eye_l[0] + eye_r[0])
            nose_yaw = abs(float(pts[4, 0]) - eye_mid_x) / (0.5 * face_w)
            eye_l_w = float(np.linalg.norm(pts[133] - pts[33]))
            eye_r_w = float(np.linalg.norm(pts[263] - pts[362]))
            eye_ratio = min(eye_l_w, eye_r_w) / max(eye_l_w, eye_r_w, 1e-3)
            # Frontal faces have eye_ratio ~0.85-1.0; near profile ~0.5-0.6.
            eye_turn = clamp((0.90 - eye_ratio) / 0.32, 0.0, 1.0)
            turn = max(nose_yaw, 0.9 * eye_turn)
            nose_frac = (float(pts[4, 0]) - xmin) / face_w
            edge_reach = abs(nose_frac - 0.5) * 2.0  # 0 centred, 1 on the outline
            silhouette = smoothstep(0.55, 0.92, edge_reach)
            profile = max(
                nose_yaw,
                clamp((0.80 - eye_ratio) / 0.30, 0.0, 1.0),
                silhouette,
            )
            return float(turn), float(profile)
        except Exception:  # noqa: BLE001
            return 0.0, 0.0

    # How long last-known landmarks are reused when face detection drops out
    # (e.g. while the head is turned fully to the side).
    FACE_HOLD_SECONDS = 1.2

    # The live face outline must stay this many 128px-crop pixels away from
    # the crop border; otherwise the paste mask is cut by the crop edge.
    CANON_SAFE_MARGIN = 7.0

    @classmethod
    def _fit_alignment_to_crop(cls, m: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """
        Keep the whole live face outline inside the 128px canonical crop.

        On a strong head turn the yaw-aware affine stretches the face toward
        (and past) the crop border.  The paste mask then runs into the straight
        crop edge, which showed up as a dark box around the head plus thin
        vertical lines on the cheek / chin in side view.  When the transformed
        face oval leaves the safe area, shrink the mapping (never below a
        gentle floor) and move the oval to the crop centre so the full face is
        always inside the crop with a margin.
        """
        try:
            oval = transform_points(pts[FACE_OVAL_IDX], m)
            x0, y0 = (float(v) for v in oval.min(axis=0))
            x1, y1 = (float(v) for v in oval.max(axis=0))
            lo = float(cls.CANON_SAFE_MARGIN)
            hi = float(ALIGNED_SIZE - 1) - lo
            if x0 >= lo and y0 >= lo and x1 <= hi and y1 <= hi:
                return m
            w, h = x1 - x0, y1 - y0
            if w < 1.0 or h < 1.0:
                return m
            safe = hi - lo
            s = min(1.0, safe / w, safe / h)
            s = max(s, 0.62)
            cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            mid = (ALIGNED_SIZE - 1) * 0.5
            # q' = mid + s * (q - centre): shrink about the oval centre, then
            # centre it in the crop.
            post = np.array(
                [[s, 0.0, mid - s * cx], [0.0, s, mid - s * cy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            full = post @ np.vstack([m.astype(np.float64), [0.0, 0.0, 1.0]])
            out = full[:2].astype(np.float32)
            if not np.isfinite(out).all():
                return m
            return out
        except Exception:  # noqa: BLE001
            return m

    def _live_alignment(self, pts: np.ndarray) -> np.ndarray:
        """
        Similarity alignment for a frontal face, blending into a yaw-aware
        weighted affine fit as the head turns.  The affine part absorbs the
        foreshortening of a 3/4 view so the swapped face stays planted on the
        head instead of squashing, sliding or folding at the cheek.  In a
        strong turn the result is fitted back inside the crop so the face
        outline never touches the crop border.
        """
        kps = five_keypoints(pts)
        dst = template_points(ALIGNED_SIZE, SWAP_ZOOM)
        sim = umeyama_similarity(kps, dst)
        turn, _profile = self._face_pose(pts)
        t = smoothstep(0.22, 0.72, turn)
        if t <= 1e-3:
            return sim
        aff = weighted_affine(kps, dst, self.YAW_ALIGN_WEIGHTS)
        m = ((1.0 - t) * sim + t * aff).astype(np.float32)
        if not np.isfinite(m).all():
            return sim
        det_m = abs(float(np.linalg.det(m[:, :2])))
        det_s = abs(float(np.linalg.det(sim[:, :2])))
        # Never let a bad landmark frame explode or collapse the crop.
        if det_s > 1e-9 and not (0.45 * det_s <= det_m <= 2.2 * det_s):
            return self._fit_alignment_to_crop(sim, pts)
        return self._fit_alignment_to_crop(m, pts)

    def _update_profile_guard(self, pts: np.ndarray, now: float) -> float:
        """Return 0..1 swap visibility for the current pose (time-smoothed)."""
        _turn, pose = self._face_pose(pts)
        self.last_yaw = pose
        # Frontal and 3/4 views (up to roughly 50 degrees) keep the full swap
        # thanks to the yaw-aware alignment above.  Only when the nose reaches
        # the face outline and the far eye collapses -- a real, near side-on
        # profile where the 128px frontal model would fold or leave a seam --
        # does the composition fade back to the live face (pose 0.74 -> 0.92).
        pose_vis = 1.0 - smoothstep(0.74, 0.92, pose)
        target = 1.0 - self.profile_guard * (1.0 - pose_vis)
        if self._guard_time is None:
            self.profile_visibility = target
        else:
            dt = clamp(now - self._guard_time, 0.0, 0.25)
            if target < self.profile_visibility:
                tau = 0.055  # turn too far -> get out of the way quickly
            else:
                tau = 0.12   # turn back to camera -> come back promptly
            a = 1.0 - float(np.exp(-dt / tau)) if dt > 0.0 else 1.0
            self.profile_visibility += a * (target - self.profile_visibility)
        self._guard_time = now
        self.last_profile_visibility = self.profile_visibility
        return self.profile_visibility

    def _reset_profile_guard(self) -> None:
        self.profile_visibility = 1.0
        self.last_profile_visibility = 1.0
        self.last_yaw = 0.0
        self._guard_time = None

    # ------------------------------ one frame ------------------------------ #

    def _render_swap(
        self,
        frame: np.ndarray,
        raw_pts: np.ndarray,
        pts: np.ndarray,
        latent: np.ndarray,
        src_canon: np.ndarray,
        attrs: Optional[Dict[str, object]] = None,
    ) -> np.ndarray:
        """One full swap pass with the given identity / source shape (no hands)."""
        fh, fw = frame.shape[:2]

        # 3) Align the live face into canonical 128x128 space (yaw-aware: a
        #    weighted affine fit takes over as the head turns to the side).
        m = self._live_alignment(pts)
        crop = cv2.warpAffine(
            frame, m, (ALIGNED_SIZE, ALIGNED_SIZE), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        tgt_canon = transform_points(pts, m)

        # 4) Shape transfer: push the input outline toward the source outline.
        swap_input, adjusted_canon = adjust_aligned_crop(crop, tgt_canon, src_canon, self.shape_strength)

        # 5) Neural identity swap in aligned space.
        fake_crop = self.swapper.swap_aligned(swap_input, latent)

        # 6) Paste back with the original alignment (no inverse shape warp, so
        #    the generated cheeks/jaw keep the source proportions).  Work only
        #    on the canvas rectangle the 128x128 crop lands on.
        #    The blend mask follows the LIVE face outline, so the swapped face
        #    is always exactly the size of the real face (small when far, big
        #    when close).  Its outer rim is rebuilt from the clean inner skin
        #    (clean_swapped_edges) so the dark strands / outline the 128px model
        #    The outer rim of the generated face is replaced with live camera
        #    skin recoloured to the swapped skin (clean_swapped_edges), so the
        #    source photo's hair / shadow rim can never show up as lines.
        fake_crop, canon_alpha = clean_swapped_edges(
            fake_crop, crop, tgt_canon, self.edge_feather
        )
        inv_m = cv2.invertAffineTransform(m)
        crop_corners = np.array(
            [[0, 0], [ALIGNED_SIZE - 1, 0], [ALIGNED_SIZE - 1, ALIGNED_SIZE - 1], [0, ALIGNED_SIZE - 1]],
            dtype=np.float32,
        )
        full_corners = transform_points(crop_corners, inv_m)
        rx0 = max(0, int(np.floor(full_corners[:, 0].min())) - 1)
        ry0 = max(0, int(np.floor(full_corners[:, 1].min())) - 1)
        rx1 = min(fw, int(np.ceil(full_corners[:, 0].max())) + 2)
        ry1 = min(fh, int(np.ceil(full_corners[:, 1].max())) + 2)
        if rx1 - rx0 < 2 or ry1 - ry0 < 2:
            return frame.copy()
        inv_roi = inv_m.copy()
        inv_roi[0, 2] -= rx0
        inv_roi[1, 2] -= ry0
        rw, rh = rx1 - rx0, ry1 - ry0
        swapped_roi = cv2.warpAffine(
            fake_crop, inv_roi, (rw, rh), flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
        )
        alpha_roi = cv2.warpAffine(
            canon_alpha, inv_roi, (rw, rh), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        alpha_roi = np.clip(alpha_roi, 0.0, 1.0)
        live_roi = frame[ry0:ry1, rx0:rx1]

        # 7) Relight the generated face to the live lighting, restore crisp
        #    upscaled detail, then composite.
        swapped_roi = relight_swapped_face(
            swapped_roi, live_roi, alpha_roi, self.relight_strength, self.color_strength
        )
        swapped_roi = sharpen_swapped_face(swapped_roi, live_roi, alpha_roi, self.sharpness)
        a = alpha_roi[:, :, None]
        merged = swapped_roi.astype(np.float32) * a + live_roi.astype(np.float32) * (1.0 - a)
        output = frame.copy()
        output[ry0:ry1, rx0:rx1] = np.clip(merged + 0.5, 0.0, 255.0).astype(np.uint8)

        # 8) Eyes / inner mouth safety lock uses raw (non-smoothed) landmarks so
        #    blinks and speech do not trail behind.
        output = apply_expression_lock(output, frame, raw_pts, self.eye_lock, self.mouth_lock)
        return output

    def process(self, frame: np.ndarray, now: float) -> np.ndarray:
        # Advance the smooth transition clock.
        if self.trans_start is not None and self._transition_s(now) >= 1.0:
            self.previous = self.current
            self.trans_start = None

        prev_ident = self.previous
        cur_ident = self.current
        if prev_ident is None and cur_ident is None:
            self.last_pts = None
            self._reset_profile_guard()
            return frame

        s = self._transition_s(now) if self.trans_start is not None else 1.0
        morphing = (
            self.trans_start is not None and prev_ident is not None
            and cur_ident is not None and prev_ident is not cur_ident
        )
        fading_out = self.trans_start is not None and cur_ident is None and prev_ident is not None
        fading_in = self.trans_start is not None and prev_ident is None and cur_ident is not None

        fh, fw = frame.shape[:2]

        # Detect on a 640px-wide copy: MediaPipe's networks are fixed-size inside,
        # so this cuts colour-conversion and resize overhead without losing quality.
        if fw > 640:
            proc_w = 640
            proc_h = max(1, int(round(fh * proc_w / fw)))
            small = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        else:
            proc_w, proc_h = fw, fh
            small = frame
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        # 1) Hand matte is produced asynchronously from the current frame; the
        #    latest available matte is drawn on top further below.
        self.hand_occlusion.submit(rgb_small, fw, fh, now)
        hand_alpha = self.hand_occlusion.latest()

        # 2) Face landmarks in full-frame coordinates.  Tracking mode is fast
        #    but drops the face near a side profile; then retry with the
        #    detector-only mesh, and if that also misses, keep the last known
        #    landmarks for a short grace period so the swap does not blink off
        #    the moment the head turns to the side.
        result = self.face_mesh.process(rgb_small)
        lm_list = result.multi_face_landmarks if result is not None else None
        if not lm_list and self.face_mesh_static is not None:
            try:
                result_static = self.face_mesh_static.process(rgb_small)
            except Exception:  # noqa: BLE001
                result_static = None
            if result_static is not None and result_static.multi_face_landmarks:
                lm_list = result_static.multi_face_landmarks
        held = False
        if lm_list:
            raw_pts = landmarks_to_points(lm_list[0].landmark, fw, fh)
            self._last_face_time = now
        elif self.last_pts is not None and (now - self._last_face_time) <= self.FACE_HOLD_SECONDS:
            raw_pts = self.last_pts.copy()
            held = True
        else:
            self.smoother.reset()
            self.last_pts = None
            self._reset_profile_guard()
            return frame

        self.last_pts = raw_pts
        pts = raw_pts if held else self.smoother.update(raw_pts)
        # Head-turn estimate (drives hair / hand matte placement and the
        # yaw-aware alignment).  The swap is never faded out for pose: it stays
        # visible when looking to the side.
        _turn_now, pose_now = self._face_pose(pts)
        self.last_yaw = pose_now
        self.last_profile_visibility = 1.0

        # Face keypoints in the small (detection) frame: used to align the
        # hair matte with the current head pose when it comes back from the worker.
        kps_scale = np.array([proc_w / float(fw), proc_h / float(fh)], dtype=np.float32)
        kps_small = five_keypoints(raw_pts) * kps_scale
        self.hair_occlusion.submit(rgb_small, kps_small, now)

        # 3) Render the swapped face(s) for this frame.
        if morphing:
            mixed = self._blend_identity(prev_ident, cur_ident, s)  # type: ignore[arg-type]
            output = self._render_swap(frame, raw_pts, pts, mixed["latent"], mixed["canon"], None)  # type: ignore[arg-type]
        elif fading_out:
            swapped = self._render_swap(
                frame, raw_pts, pts, prev_ident["latent"], prev_ident["canon"], prev_ident.get("attrs"),  # type: ignore[arg-type]
            )
            # Dissolve the swapped face back into the live (normal) face.
            blended = frame.astype(np.float32) * s + swapped.astype(np.float32) * (1.0 - s)
            output = np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)
        elif fading_in:
            swapped = self._render_swap(
                frame, raw_pts, pts, cur_ident["latent"], cur_ident["canon"], cur_ident.get("attrs"),  # type: ignore[arg-type]
            )
            # Dissolve the live (normal) face into the swapped face.
            blended = frame.astype(np.float32) * (1.0 - s) + swapped.astype(np.float32) * s
            output = np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)
        else:
            if cur_ident is None:
                self.last_pts = None
                self._reset_profile_guard()
                return frame
            output = self._render_swap(
                frame, raw_pts, pts, cur_ident["latent"], cur_ident["canon"], cur_ident.get("attrs"),  # type: ignore[arg-type]
            )

        # 9) Hair (fringe / hairline) lies in front of the swapped face: put the
        #    streamer's live hair pixels back on top, aligned to the current head.
        #    The hair matte comes from a frontal-trained segmenter: on a turned
        #    head it starts marking the far cheek / eye as "hair", which ghosted
        #    the live face through the swap on the sides.  So the lower limit
        #    slides up from the nose-tip line (frontal) to just above the
        #    eyebrows (3/4 view), keeping only the actual fringe on top.
        oval = raw_pts[FACE_OVAL_IDX]
        ox0, oy0 = oval.min(axis=0)
        ox1, oy1 = oval.max(axis=0)
        pad = 0.5 * (self.edge_feather * 4.0) + 4.0
        face_box = (
            int(np.floor(ox0 - pad)), int(np.floor(oy0 - pad)),
            int(np.ceil(ox1 + pad)) + 1, int(np.ceil(oy1 + pad)) + 1,
        )
        if self.hair_occlusion_strength > 0.01:
            hair_max_y = float(kps_small[2, 1])  # nose-tip line
            eye_y = 0.5 * float(kps_small[0, 1] + kps_small[1, 1])
            eye_sep = float(np.linalg.norm(kps_small[1] - kps_small[0]))
            brow_y = eye_y - 0.10 * eye_sep
            turn = smoothstep(0.20, 0.48, self.last_yaw)
            hair_max_y = hair_max_y * (1.0 - turn) + brow_y * turn
            hair_soft_y = (0.08 + 0.14 * turn) * eye_sep
            hair_strength = self.hair_occlusion_strength * (1.0 - 0.35 * turn)
            output = overlay_hair_occlusion(
                output, frame, self.hair_occlusion.latest(), kps_small, proc_w, proc_h,
                hair_strength, clip_bbox=face_box, max_y=hair_max_y, soft_y=hair_soft_y,
            )

        # 9b) A hand / fingers held in front of the mouth or cheek: the same
        #     selfie segmenter's body-skin class gives a soft hand matte, so the
        #     live fingers stay in front and the swapped lips are not drawn over
        #     them (which looked like floating mouth lines on the hand).  Covers
        #     flat / curled fingers that the hand-landmark model misses.
        if self.occlusion_strength > 0.01:
            output = overlay_hair_occlusion(
                output, frame, self.hair_occlusion.latest_skin(), kps_small, proc_w, proc_h,
                self.occlusion_strength, clip_bbox=face_box, max_y=None, coverage_cap=0.0,
            )

        # 10) Hands/fingers are drawn on top, hiding the swapped face behind them.
        if hand_alpha is not None:
            output = overlay_hand_occlusion(output, frame, hand_alpha, self.occlusion_strength)

        return output

    def close(self) -> None:
        try:
            self.face_mesh.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            if self.face_mesh_static is not None:
                self.face_mesh_static.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.source_mesh.close()
        except Exception:  # noqa: BLE001
            pass
        self.hand_occlusion.close()
        self.hair_occlusion.close()


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time neural webcam face swap")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to swap_config.json")
    parser.add_argument("--camera", type=int, default=None, help="Webcam index (overrides config)")
    parser.add_argument("--shape-strength", type=float, default=None, help="0..1.2 source cheek/jaw shape transfer")
    parser.add_argument("--relight-strength", type=float, default=None, help="0..1 live lighting transfer")
    parser.add_argument("--color-strength", type=float, default=None, help="0..1 local live colour spill transfer")
    parser.add_argument("--edge-feather", type=float, default=None, help="Feather width in 128px face space")
    parser.add_argument("--sharpness", type=float, default=None, help="0..1.5 crispness of the swapped face")
    parser.add_argument("--eye-lock", type=float, default=None, help="0..1 closed-eye protection")
    parser.add_argument("--mouth-lock", type=float, default=None, help="0..1 open-mouth/teeth protection")
    parser.add_argument("--occlusion", type=float, default=None, help="0..1 hand/finger occlusion strength")
    parser.add_argument("--hair-occlusion", type=float, default=None, help="0..1 live hair staying in front of the face")
    parser.add_argument("--detail-transfer", type=float, default=None, help="0..1 keep source beard / glasses on the swap")
    parser.add_argument("--profile-guard", type=float, default=None, help="0..1 fade swap out on near-profile turns")
    parser.add_argument("--proportion-strength", type=float, default=None, help="Alias of --shape-strength")
    parser.add_argument("--min-smooth", type=float, default=None, help="0..0.9 minimum landmark smoothing (while moving fast)")
    parser.add_argument("--max-smooth", type=float, default=None, help="0..0.95 maximum landmark smoothing (when still)")
    parser.add_argument("--fade-seconds", type=float, default=None, help="Smooth face switch / normal-face transition time (default 0.45)")
    return parser.parse_args(argv)


def camera_request(cfg: Dict[str, object], cli_camera: Optional[int] = None) -> Tuple[int, int, int, int]:
    """
    Validated (camera_index, width, height, fps) from swap_config.json.
    Bad / missing values fall back to DEFAULTS so a typo can never stop the
    webcam from opening.
    """
    def as_int(key: str, lo: int, hi: int) -> int:
        raw = cfg.get(key, DEFAULTS[key])
        try:
            val = int(float(raw))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            val = int(DEFAULTS[key])  # type: ignore[arg-type]
        return max(lo, min(hi, val))

    cam = int(cli_camera) if cli_camera is not None else as_int("camera_index", 0, 9)
    width = as_int("width", 160, 3840)
    height = as_int("height", 120, 2160)
    fps = as_int("fps", 5, 120)
    # Webcam streams are always even-sized.
    width -= width % 2
    height -= height % 2
    return cam, width, height, fps


def preview_window_size(width: int, height: int, max_w: int = 1280, max_h: int = 800) -> Tuple[int, int]:
    """Preview window size that fits the screen while keeping the aspect ratio."""
    scale = min(1.0, max_w / float(max(1, width)), max_h / float(max(1, height)))
    return max(160, int(round(width * scale))), max(120, int(round(height * scale)))


def open_camera(index: int, width: int, height: int, fps: int, attempts: int = 5) -> cv2.VideoCapture:
    """
    Open the webcam reliably.

    Media Foundation (MSMF) is tried first: many webcams deliver 30 fps
    through MSMF but only 15 fps through DirectShow.  DirectShow / the default
    backend are kept as fallbacks because MSMF intermittently refuses to open
    a device (or a virtual camera) that DirectShow handles fine.

    Opening is retried a few times with a short pause: right after an old
    worker is closed or a resolution switch releases the camera, Windows can
    take a moment before the device is free again, which used to show up as
    an intermittent "Could not open webcam index 0" at startup.
    """
    backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    rounds = max(1, int(attempts))
    for attempt in range(rounds):
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FPS, fps)
                # Require a decoded frame before trusting the handle.  Do NOT
                # reject dark frames: a covered / dim camera is still working.
                ok = False
                frame = None
                for _ in range(6):
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size:
                        return cap
                    time.sleep(0.05)
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass
        if attempt + 1 < rounds:
            time.sleep(0.4)
    raise RuntimeError(
        f"Could not open webcam index {index}. Check that the camera is plugged in / "
        "connected and not held by another app (OBS, browser, camera app, or an old "
        "Face Swap Preview window that is still closing). Wait a second and start again, "
        "or pick a different camera in the remote Settings tab (Camera number)."
    )


def draw_debug(output: np.ndarray, engine: FaceSwapEngine, fps: float, proc_ms: float) -> None:
    pts = engine.last_pts
    if pts is not None:
        for idx in FACE_OVAL_IDX:
            cv2.circle(output, (int(pts[idx, 0]), int(pts[idx, 1])), 1, (0, 220, 0), -1, cv2.LINE_AA)
        for idx in (33, 133, 362, 263, 1, 61, 291):
            cv2.circle(output, (int(pts[idx, 0]), int(pts[idx, 1])), 3, (0, 255, 255), -1, cv2.LINE_AA)
    line = (
        f"{fps:4.1f} FPS  swap {proc_ms:4.1f} ms  shape {engine.shape_strength:.2f}  "
        f"sharp {engine.sharpness:.2f}  "
        f"prof {engine.last_profile_visibility:.2f}  det {engine.detail_transfer:.2f}  "
        f"occ {engine.occlusion_strength:.2f}  hair {engine.hair_occlusion_strength:.2f}"
    )
    cv2.putText(output, line, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(output, line, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)


def _show_fatal(title: str, message: str) -> None:
    """
    Report an error on the console, and when started without a console
    (double-clicked / launched through pythonw) show it in a message box and
    write the traceback to worker_crash.log so failures are never silent.
    """
    print(f"[face_swap] {message}")
    if sys.stderr is not None:
        return
    try:
        tb = traceback.format_exc() if sys.exc_info()[0] is not None else message
        (BASE_DIR / "worker_crash.log").write_text(tb, encoding="utf-8")
    except OSError:
        pass
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(title, message)
        root.destroy()
    except Exception:  # noqa: BLE001
        pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    config_path = os.path.abspath(args.config)
    cfg = load_config(config_path)

    cam_index, width, height, fps = camera_request(cfg, args.camera)
    current_cam = (cam_index, width, height, fps)
    failed_cam: Optional[Tuple[int, int, int, int]] = None

    try:
        engine = FaceSwapEngine(cfg, args)
    except Exception as exc:  # noqa: BLE001
        _show_fatal("Face Swap - startup failed", f"Startup failed: {exc}")
        return 1

    engine.apply_config(cfg, time.perf_counter(), force=True)

    try:
        cap = open_camera(*current_cam)
    except Exception as exc:  # noqa: BLE001
        engine.close()
        _show_fatal("Face Swap - camera", str(exc))
        return 1

    window_name = "Face Swap Preview"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, *preview_window_size(width, height))
    try:
        PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass

    print("[face_swap] Running. Keys: q quit, d debug/FPS overlay, r reload image/config.")
    print("[face_swap] 'Normal Face' / face switches from the remote controller fade smoothly.")
    print(f"[face_swap] Config file: {config_path}")
    show_debug = False
    last_cfg_check = 0.0
    last_time = time.perf_counter()
    fps_ema = 0.0
    proc_ms_ema = 0.0
    pending_cam_report: Optional[Tuple[int, int, int, int]] = None
    last_err_log = -10.0

    try:
        while True:
            # Clicking the X on the preview window must quit cleanly so the
            # webcam is released (otherwise the window vanishes but the process
            # keeps holding the camera).
            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            if pending_cam_report is not None:
                req = pending_cam_report
                pending_cam_report = None
                print(
                    f"[face_swap] Camera running at {req[1]}x{req[2]} @ {req[3]} fps "
                    f"(actual stream {frame.shape[1]}x{frame.shape[0]})."
                )

            now = time.perf_counter()
            if now - last_cfg_check > 0.15:
                last_cfg_check = now
                latest = load_config(config_path)
                try:
                    engine.apply_config(latest, now)
                except Exception as exc:  # noqa: BLE001 - bad config must not kill the preview
                    if now - last_err_log > 2.0:
                        last_err_log = now
                        print(f"[face_swap] Config update skipped ({type(exc).__name__}: {exc}).")
                # Camera resolution / frame rate changes from the Settings tab
                # are applied live by reopening the webcam, no restart needed.
                req = camera_request(latest, args.camera)
                if req != current_cam and req != failed_cam:
                    try:
                        new_cap = open_camera(*req)
                    except Exception as exc:  # noqa: BLE001
                        failed_cam = req
                        print(
                            f"[face_swap] Could not switch camera to {req[1]}x{req[2]} @ {req[3]} fps "
                            f"({exc}); keeping {current_cam[1]}x{current_cam[2]}."
                        )
                    else:
                        old_cap = cap
                        cap = new_cap
                        current_cam = req
                        failed_cam = None
                        try:
                            old_cap.release()
                        except Exception:  # noqa: BLE001
                            pass
                        cv2.resizeWindow(window_name, *preview_window_size(req[1], req[2]))
                        print(
                            f"[face_swap] Camera switched to {req[1]}x{req[2]} @ {req[3]} fps; "
                            "waiting for the first frame..."
                        )
                        pending_cam_report = req
                        last_time = time.perf_counter()
                        # The freshly opened camera may need a moment for its
                        # first frame; do not let that frame count as a FPS stall.
                        now = time.perf_counter()

            t0 = time.perf_counter()
            try:
                output = engine.process(frame, now)
            except Exception as exc:  # noqa: BLE001
                # One bad frame (odd landmarks at a side angle, a transient
                # compositing error) must never close the preview window:
                # show the live frame for this frame and keep running.
                output = frame
                if now - last_err_log > 2.0:
                    last_err_log = now
                    print(f"[face_swap] Frame skipped ({type(exc).__name__}: {exc}); preview kept alive.")
            proc_ms = (time.perf_counter() - t0) * 1000.0

            dt = max(1e-4, now - last_time)
            last_time = now
            fps_ema = (1.0 / dt) if fps_ema == 0.0 else (fps_ema * 0.90 + (1.0 / dt) * 0.10)
            proc_ms_ema = proc_ms if proc_ms_ema == 0.0 else (proc_ms_ema * 0.90 + proc_ms * 0.10)

            if show_debug:
                draw_debug(output, engine, fps_ema, proc_ms_ema)

            try:
                cv2.imshow(window_name, output)
                key = cv2.waitKey(1) & 0xFF
            except cv2.error:
                break
            if key in (ord("q"), 27):
                break
            if key == ord("d"):
                show_debug = not show_debug
            if key == ord("r"):
                latest = load_config(config_path)
                try:
                    engine.apply_config(latest, time.perf_counter(), force=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"[face_swap] Reload skipped ({type(exc).__name__}: {exc}).")
                last_cfg_check = time.perf_counter()
    finally:
        print("[face_swap] Preview closed; releasing camera and exiting.")
        cap.release()
        engine.close()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        try:
            if PID_FILE.exists() and PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
                PID_FILE.unlink()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        _show_fatal("Face Swap - unexpected error", traceback.format_exc().strip().splitlines()[-1])
        raise SystemExit(1)
