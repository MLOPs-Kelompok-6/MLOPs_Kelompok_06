"""Uji statistik drift: PSI dan KS-test (manual, deterministik)."""
from __future__ import annotations

import numpy as np
from scipy import stats

EPS = 1e-4


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index. Bin dari kuantil data referensi.
    Aturan praktis: < 0,1 stabil; 0,1-0,2 geser sedang; > 0,2 geser besar."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # referensi hampir konstan
        return 0.0 if np.allclose(ref.mean(), cur.mean()) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    ref_p = np.histogram(ref, bins=edges)[0] / len(ref)
    cur_p = np.histogram(cur, bins=edges)[0] / len(cur)
    ref_p, cur_p = np.clip(ref_p, EPS, None), np.clip(cur_p, EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def ks_test(reference, current) -> tuple[float, float]:
    res = stats.ks_2samp(np.asarray(reference, float), np.asarray(current, float))
    return float(res.statistic), float(res.pvalue)
