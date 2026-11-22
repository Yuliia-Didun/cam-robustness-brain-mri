import numpy as np
import cv2

PERTURBATION_LEVELS = {
    "noise":      [0.02, 0.05, 0.10],
    "blur":       [1.0, 2.0, 3.0],
    "brightness": [0.10, 0.20, 0.30],
    "rotation":   [5, 10, 15],
}
PERTURBATION_NAMES = list(PERTURBATION_LEVELS)


def rotate_array(arr: np.ndarray, angle: float, interpolation=cv2.INTER_LINEAR) -> np.ndarray:
    h, w = arr.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(arr, m, (w, h), flags=interpolation,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def apply_perturbation(img_u8: np.ndarray, name: str, level_idx: int, seed: int = 0) -> np.ndarray:
    """img_u8: uint8 RGB (H,W,3). name: noise, blur, brightness, rotation. level_idx: 0..2."""
    value = PERTURBATION_LEVELS[name][level_idx]

    if name == "noise":
        rng = np.random.default_rng(seed)
        noisy = img_u8.astype(np.float32) + rng.normal(0.0, value * 255.0, img_u8.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)

    if name == "blur":
        return cv2.GaussianBlur(img_u8, (0, 0), sigmaX=value)

    if name == "brightness":
        return np.clip(img_u8.astype(np.float32) * (1.0 + value), 0, 255).astype(np.uint8)

    if name == "rotation":
        return rotate_array(img_u8, value)

    raise ValueError(f"Unknown perturbation: {name}")


def align_reference_heatmap(heatmap: np.ndarray, name: str, level_idx: int) -> np.ndarray:
    if name == "rotation":
        return rotate_array(heatmap.astype(np.float32), PERTURBATION_LEVELS["rotation"][level_idx])
    return heatmap