import numpy as np
import cv2

GENERAL_PERTURBATIONS = ["noise", "blur", "brightness", "rotation"]
MRI_PERTURBATIONS = ["rician_noise", "bias_field", "ghosting"]

PERTURBATION_LEVELS = {
    # General perturbations
    "noise":      [0.02, 0.05, 0.10],
    "blur":       [1.0, 2.0, 3.0],
    "brightness": [0.10, 0.20, 0.30],
    "rotation":   [5, 10, 15],
    # MRI-specific perturbations
    "rician_noise": [0.02, 0.05, 0.10],
    "bias_field": [0.05, 0.10, 0.20],
    "ghosting": [0.1, 0.2, 0.3],
}
PERTURBATION_NAMES = list(PERTURBATION_LEVELS)


def rotate_array(arr: np.ndarray, angle: float, interpolation=cv2.INTER_LINEAR) -> np.ndarray:
    # Same rotation for an image and its heatmap.
    h, w = arr.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(arr, m, (w, h), flags=interpolation,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _to_gray(img_u8: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 image to grayscale."""
    return img_u8.astype(np.float32).mean(axis=2) / 255.0


def _from_gray(g:np.ndarray) -> np.ndarray:
    """Convert grayscale float32 image to RGB uint8."""
    g8 = (np.clip(g, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return np.repeat(g8[..., None], 3, axis=2)


# --- General perturbations

def _noise(img, value, seed, level_idx):
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0.0, value * 255.0, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _blur(img, value, seed, level_idx):
    return cv2.GaussianBlur(img, (0, 0), sigmaX=value)


def _brightness(img, value, seed, level_idx):
    return np.clip(img.astype(np.float32) * (1.0 + value), 0, 255).astype(np.uint8)


def _rotation(img, value, seed, level_idx):
    return rotate_array(img, value)


# --- MRI-specific perturbations
def _rician_noise(img, sigma, seed, level_idx):
    """
    Add Rician noise to a grayscale image.
    img: uint8 RGB (H,W,3)
    sigma: standard deviation of the underlying Gaussian noise
    """
    rng = np.random.default_rng(seed)
    g = _to_gray(img)
    noise_real = g + rng.normal(0.0, sigma, g.shape)
    noise_imag = rng.normal(0.0, sigma, g.shape)
    return _from_gray(np.sqrt(noise_real**2 + noise_imag**2))


def _bias_field(img, amplitude, seed, level_idx):
    """
    Intensity non-uniformity (bias field) perturbation.
    img: uint8 RGB (H,W,3)
    amplitude: maximum relative intensity change
    """
    g = _to_gray(img)
    h, w = g.shape
    rng = np.random.default_rng((seed-level_idx) & 0xFFFFFFFF)
    coarse = rng.uniform(-1.0, 1.0, (4, 4)).astype(np.float32)
    coarse -= coarse.mean()
    field = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    field /= max(float(np.abs(field).max()), 1e-8)
    return _from_gray(g * (1.0 + amplitude * field))


def _ghosting(img, intensity, seed, level_idx):
    """
    Ghosting artifact perturbation.
    img: uint8 RGB (H,W,3)
    intensity: fraction of the image width to shift
    """
    g = _to_gray(img)
    shift = g.shape[0] // 4
    ghost = 0.5 * (np.roll(g, shift, axis=0) + np.roll(g, -shift, axis=0))
    return _from_gray((1.0 - intensity) * g + intensity * ghost)


_FUNCS = {
    "noise": _noise,
    "blur": _blur,
    "brightness": _brightness,
    "rotation": _rotation,
    "rician_noise": _rician_noise,
    "bias_field": _bias_field,
    "ghosting": _ghosting,
}

def apply_perturbation(img_u8: np.ndarray, name: str, level_idx: int, seed: int = 0) -> np.ndarray:
    """
    Apply a perturbation to an image.
    """
    if name not in _FUNCS:
        raise ValueError(f"Unknown perturbation name: {name}")
    value = PERTURBATION_LEVELS[name][level_idx]
    return _FUNCS[name](img_u8, value, seed, level_idx)


def align_reference_heatmap(heatmap: np.ndarray, name: str, level_idx: int) -> np.ndarray:
    """
    Align the reference heatmap with the perturbed image.
    This is necessary for perturbations that change the spatial arrangement of the image, such as rotation.
    """
    if name == "rotation":
        return rotate_array(heatmap.astype(np.float32), PERTURBATION_LEVELS["rotation"][level_idx])
    return heatmap
