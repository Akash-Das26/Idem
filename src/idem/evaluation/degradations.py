"""Synthetic image degradations for robustness slices (clearly labelled synthetic)."""

from __future__ import annotations

import cv2
import numpy as np


def gaussian_blur(image: np.ndarray, ksize: int = 7) -> np.ndarray:
    k = max(1, int(ksize) | 1)
    return cv2.GaussianBlur(image, (k, k), 0)


def motion_blur(image: np.ndarray, size: int = 9) -> np.ndarray:
    size = max(1, int(size) | 1)
    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[size // 2, :] = 1.0 / size
    return cv2.filter2D(image, -1, kernel)


def brightness_contrast(image: np.ndarray, alpha: float = 1.2, beta: float = 20.0) -> np.ndarray:
    return np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


def downscale(image: np.ndarray, scale: float = 0.5) -> np.ndarray:
    h, w = image.shape[:2]
    small = cv2.resize(
        image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
    )
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def occlusion_patch(image: np.ndarray, fraction: float = 0.25) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    side = int(min(h, w) * fraction)
    y0, x0 = h // 2, w // 2
    out[y0 : y0 + side, x0 : x0 + side] = 0
    return out


def jpeg_compress(image: np.ndarray, quality: int = 25) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return image
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return image if decoded is None else decoded


def rotate(image: np.ndarray, angle_deg: float = 10.0) -> np.ndarray:
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def perspective(image: np.ndarray, strength: float = 0.08) -> np.ndarray:
    """Mild perspective warp (camera-angle / drone-oblique stress slice)."""
    h, w = image.shape[:2]
    dx, dy = w * strength, h * strength
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = np.array([[dx, dy], [w - 1 - dx, 0], [w - 1, h - 1], [0, h - 1 - dy]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


CAMERA_DEGRADATIONS = {
    "gaussian_blur": gaussian_blur,
    "brightness_contrast": brightness_contrast,
    "downscale": downscale,
    "occlusion": occlusion_patch,
    "jpeg": jpeg_compress,
    "rotate": rotate,
}

DRONE_DEGRADATIONS = {
    "motion_blur": motion_blur,
    "downscale": lambda img: downscale(img, 0.35),
    "jpeg": lambda img: jpeg_compress(img, 15),
    "rotate": lambda img: rotate(img, 18.0),
}

# Named slices used by the evaluation runner. Each name is one robustness slice.
EVAL_DEGRADATIONS: dict[str, object] = {
    "gaussian_blur": gaussian_blur,
    "motion_blur": motion_blur,
    "brightness_contrast": brightness_contrast,
    "downscale_0.5": lambda img: downscale(img, 0.5),
    "downscale_0.35": lambda img: downscale(img, 0.35),
    "occlusion": occlusion_patch,
    "jpeg_q25": lambda img: jpeg_compress(img, 25),
    "jpeg_q15": lambda img: jpeg_compress(img, 15),
    "rotate_10": lambda img: rotate(img, 10.0),
    "rotate_18": lambda img: rotate(img, 18.0),
    "perspective": perspective,
}

# Camera-like and stronger "drone-like" sets (see EVALUATION RUN INSTRUCTIONS §4 Step 5).
CAMERA_SLICE_SET = (
    "gaussian_blur",
    "brightness_contrast",
    "downscale_0.5",
    "occlusion",
    "jpeg_q25",
    "rotate_10",
    "perspective",
)
DRONE_SLICE_SET = (
    "motion_blur",
    "downscale_0.35",
    "jpeg_q15",
    "rotate_18",
    "perspective",
)
