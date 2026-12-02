import time, zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, EigenCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.config import CLASS_NAMES, SEED, DATA_DIR
from src.perturbations import (PERTURBATION_NAMES, PERTURBATION_LEVELS,
                               apply_perturbation, align_reference_heatmap)
from src.stability import compute_stability

CAM_CLASSES = {"GradCAM": GradCAM, "GradCAM++": GradCAMPlusPlus, "EigenCAM": EigenCAM}
N_LEVELS = 3


def to_label_idx(x):
    return CLASS_NAMES.index(x) if isinstance(x, str) else int(x)


def load_rgb_u8(path, size=224):
    return np.array(Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR))


def to_batch(arrs, eval_transform, device):
    return torch.stack([eval_transform(Image.fromarray(a)) for a in arrs]).to(device)


def _flush(buf, out_csv):
    if not buf:
        return
    pd.DataFrame(buf).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
    buf.clear()


def run_experiment(model, df, eval_transform, out_csv, n_per_class=25, k=0.2,
                   seed=SEED, flush_every=5):
    """Run the experiment and save results to a CSV file."""
    out_csv = Path(out_csv)
    device = next(model.parameters()).device
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.layer4.parameters():
        p.requires_grad_(True)

    sample = (df.groupby("label", group_keys=False)
                .sample(n=n_per_class, random_state=seed).reset_index(drop=True))
    done = set(pd.read_csv(out_csv, usecols=["path"])["path"]) if out_csv.exists() else set()

    target_layers = [model.layer4[-1]]
    cams = {n: c(model=model, target_layers=target_layers) for n, c in CAM_CLASSES.items()}
    conditions = [(p, li) for p in PERTURBATION_NAMES for li in range(N_LEVELS)]

    buf, t0, n_new = [], time.time(), 0
    try:
        for i, row in sample.iterrows():
            path = str(row["path"])
            rel = Path(path).relative_to(DATA_DIR).as_posix()
            if rel in done:
                continue
            true_idx = to_label_idx(row["label"])
            base = load_rgb_u8(path)
            img_seed = zlib.crc32(rel.encode()) % (2**31 - 10)

            arrs = [base] + [apply_perturbation(base, p, li, seed=img_seed + li)
                             for p, li in conditions]
            batch = to_batch(arrs, eval_transform, device)

            with torch.no_grad():
                probs = torch.softmax(model(batch), dim=1).cpu().numpy()
            preds = probs.argmax(1)
            target = int(preds[0])
            targets = [ClassifierOutputTarget(target)] * len(arrs)

            for mname, cam in cams.items():
                maps = cam(input_tensor=batch, targets=targets)
                for j, (p, li) in enumerate(conditions, start=1):
                    ref = align_reference_heatmap(maps[0], p, li)
                    raw = compute_stability(ref, maps[j], k, sign_invariant=False)
                    al = compute_stability(ref, maps[j], k, sign_invariant=True)
                    buf.append({
                        "path": rel, "image_idx": i,
                        "true_class": CLASS_NAMES[true_idx],
                        "pred_orig": CLASS_NAMES[target],
                        "conf_orig": float(probs[0, target]),
                        "correct_orig": target == true_idx,
                        "xai_method": mname, "perturbation": p, "level": li,
                        "pred_pert": CLASS_NAMES[int(preds[j])],
                        "conf_pert": float(probs[j, preds[j]]),
                        "class_preserved": bool(preds[j] == target),
                        "flat_map": raw["flat_map"],
                        "iou_topk": raw["iou_topk"], "spearman": raw["spearman"],
                        "pearson": raw["pearson"], "ssim": raw["ssim"],
                        "iou_topk_al": al["iou_topk"], "spearman_al": al["spearman"],
                        "pearson_al": al["pearson"], "ssim_al": al["ssim"],
                        "sign_flipped": al["sign_flipped"],
                    })
            n_new += 1
            if n_new % flush_every == 0:
                _flush(buf, out_csv)
                print(f"{n_new} зображень, {time.time() - t0:.0f} с")
    finally:
        _flush(buf, out_csv)
        for cam in cams.values():
            ag = getattr(cam, "activations_and_grads", None)
            if ag is not None:
                ag.release()
    return pd.read_csv(out_csv)