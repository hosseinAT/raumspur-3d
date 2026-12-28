"""Pooled pixel metrics, independent of how the evaluation is batched."""

from dataclasses import dataclass, field

import numpy as np

from . import LABELS


@dataclass
class Scores:
    table: np.ndarray = field(
        default_factory=lambda: np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    )
    n: int = 0
    rel: float = 0.0
    squared: float = 0.0
    skipped: int = 0

    def labels(self, truth, estimate):
        a, b = np.asarray(truth), np.asarray(estimate)
        k = len(LABELS)
        if a.shape != b.shape or a.dtype.kind not in "ui" or b.dtype.kind not in "ui":
            raise ValueError("Expected integer masks of identical shape")
        ok = a != 255
        if np.any((a[ok] < 0) | (a[ok] >= k) | (b[ok] < 0) | (b[ok] >= k)):
            raise ValueError("Unknown label")
        self.table += np.bincount(
            k * a[ok].astype(np.int64) + b[ok].astype(np.int64), minlength=k * k
        ).reshape(k, k)

    def distances(self, truth, estimate):
        a, b = np.asarray(truth, dtype="d"), np.asarray(estimate, dtype="d")
        if a.shape != b.shape:
            raise ValueError("Depth shape mismatch")
        keep = (a > 0) & np.isfinite(a)
        if np.any(keep & ((b <= 0) | ~np.isfinite(b))):
            raise ValueError("Invalid prediction")
        diff = np.abs(a[keep] - b[keep])
        self.n += diff.size
        self.skipped += a.size - diff.size
        self.rel += float((diff / a[keep]).sum())
        self.squared += float((diff**2).sum())

    def report(self):
        hit = np.diag(self.table)
        union = self.table.sum(1) + self.table.sum(0) - hit
        out = {}
        if union.any():
            iou = np.divide(hit, union, out=np.full(len(hit), np.nan), where=union > 0)
            out.update(
                miou=float(np.nanmean(iou)),
                iou={
                    c: float(v) if np.isfinite(v) else None
                    for c, v in zip(LABELS, iou, strict=True)
                },
                confusion=self.table.tolist(),
                label_pixels=int(self.table.sum()),
            )
        if self.n:
            out.update(
                abs_rel=self.rel / self.n,
                rmse_m=float(np.sqrt(self.squared / self.n)),
                depth_pixels=self.n,
                ignored_depth=self.skipped,
            )
        if not out:
            raise ValueError("No valid reference pixels")
        return out
