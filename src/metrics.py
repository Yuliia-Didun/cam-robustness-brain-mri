from __future__ import annotations

from typing import Iterable, List

import numpy as np
import pandas as pd


def compute_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def summarize_results(df_stability: pd.DataFrame) -> pd.DataFrame:
    return (
        df_stability.groupby(["xai_method", "perturbation"], as_index=False)
        .agg(iou=("iou", "mean"), pearson_corr=("pearson_corr", "mean"))
    )


def compute_perturbation_stability(df: pd.DataFrame, perturbations: Iterable[str]) -> pd.DataFrame:
    rows: List[dict] = []
    for _, row in df.iterrows():
        for perturbation in perturbations:
            rows.append(
                {
                    "file": row["file"],
                    "true_class": row["true_class"],
                    "xai_method": row["xai_method"],
                    "perturbation": perturbation,
                    "pred_orig": row["pred_orig"],
                    "pred_perturbed": row["pred_perturbed"],
                    "class_preserved": row["class_preserved"],
                    "flat_map": row["flat_map"],
                    "iou": row["iou"],
                    "pearson_corr": row["pearson_corr"],
                }
            )
    return pd.DataFrame(rows)
