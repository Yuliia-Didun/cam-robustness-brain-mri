import numpy as np
from scipy.stats import pearsonr, spearmanr
from skimage.metrics import structural_similarity


def is_flat(h: np.ndarray, eps: float = 1e-8) -> bool:
    return float(np.std(h)) < eps


def topk_mask(h: np.ndarray, k: float = 0.2) -> np.ndarray:
    """Return a mask of the top-k percentage of most active pixels."""
    flat = h.ravel()
    n = max(1, int(round(k * flat.size)))
    idx = np.argpartition(flat, -n)[-n:]
    mask = np.zeros(flat.size, dtype=bool)
    mask[idx] = True
    return mask.reshape(h.shape)


def iou_topk(a: np.ndarray, b: np.ndarray, k: float = 0.2) -> float:
    ma, mb = topk_mask(a, k), topk_mask(b, k)
    union = np.logical_or(ma, mb).sum()
    return float(np.logical_and(ma, mb).sum() / union) if union > 0 else 1.0


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if is_flat(a) or is_flat(b):
        return float("nan")
    return float(pearsonr(a.ravel(), b.ravel())[0])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if is_flat(a) or is_flat(b):
        return float("nan")
    return float(spearmanr(a.ravel(), b.ravel())[0])


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(structural_similarity(a, b, data_range=1.0))


def align_sign(ref: np.ndarray, pert: np.ndarray):
    """For EigenCAM: the sign of the principal component of SVD is arbitrary, so the heatmap may
    be "flipped". If flipping the heatmap improves its agreement with the reference, we flip it.
    Assumes heatmaps in [0, 1]. Returns (heatmap, whether_flipped)."""
    if is_flat(ref) or is_flat(pert):
        return pert, False
    if pearson(ref, pert) < pearson(ref, 1.0 - pert):
        return 1.0 - pert, True
    return pert, False


def compute_stability(ref: np.ndarray, pert: np.ndarray, k: float = 0.2,
                      sign_invariant: bool = False) -> dict:
    flipped = False
    if sign_invariant:
        pert, flipped = align_sign(ref, pert)
    return {
        "flat_map": bool(is_flat(ref) or is_flat(pert)),
        "sign_flipped": flipped,
        "iou_topk": iou_topk(ref, pert, k),
        "spearman": spearman(ref, pert),
        "pearson": pearson(ref, pert),
        "ssim": ssim(ref, pert),
    }