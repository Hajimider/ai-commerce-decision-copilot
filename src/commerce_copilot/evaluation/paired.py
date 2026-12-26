"""Paired statistical inference: exact two-sided McNemar test & 10,000-rep stratified Bootstrap CI."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from scipy.stats import binom

BOOTSTRAP_SEED = 2026
BOOTSTRAP_REPS = 10_000


def exact_mcnemar_test(a_pass: list[int], b_pass: list[int]) -> dict[str, Any]:
    """Compute exact two-sided McNemar test on paired binary outcomes.

    b = only_a (A=1, B=0)
    c = only_b (A=0, B=1)
    p = 1.0 when b + c == 0, else min(1.0, 2 * P[Bin(b+c, 0.5) <= min(b, c)]).
    """
    if len(a_pass) != len(b_pass):
        raise ValueError("Paired arrays must have equal length.")
    only_a = sum(1 for a, b in zip(a_pass, b_pass, strict=True) if a == 1 and b == 0)
    only_b = sum(1 for a, b in zip(a_pass, b_pass, strict=True) if a == 0 and b == 1)
    discordant = only_a + only_b
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(min(1.0, 2.0 * binom.cdf(min(only_a, only_b), discordant, 0.5)))
    return {
        "only_a": int(only_a),
        "only_b": int(only_b),
        "discordant": int(discordant),
        "mcnemar_p": round(p_val, 8),
    }


def stratified_bootstrap_ci(
    a_pass: list[int],
    b_pass: list[int],
    strata: list[str],
    *,
    n_boot: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Stratified paired bootstrap 95% CI (resampling within each stratum, paired A/B)."""
    n = len(a_pass)
    if not (n == len(b_pass) == len(strata)):
        raise ValueError("a_pass, b_pass, and strata must have equal length.")
    if n == 0:
        return {
            "rate_a": 0.0,
            "rate_b": 0.0,
            "delta_pp": 0.0,
            "ci_a": [0.0, 0.0],
            "ci_b": [0.0, 0.0],
            "ci_delta_pp": [0.0, 0.0],
        }

    arr_a = np.asarray(a_pass, dtype=np.float64)
    arr_b = np.asarray(b_pass, dtype=np.float64)

    stratum_indices: dict[str, np.ndarray] = {}
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(strata):
        groups[s].append(idx)
    for s in sorted(groups.keys()):
        stratum_indices[s] = np.asarray(groups[s], dtype=np.int64)

    rng = np.random.default_rng(seed)
    boot_sum_a = np.zeros(n_boot, dtype=np.float64)
    boot_sum_b = np.zeros(n_boot, dtype=np.float64)

    for s in sorted(stratum_indices.keys()):
        idxs = stratum_indices[s]
        k = len(idxs)
        sampled_pos = rng.integers(0, k, size=(n_boot, k))
        sampled_ids = idxs[sampled_pos]
        boot_sum_a += arr_a[sampled_ids].sum(axis=1)
        boot_sum_b += arr_b[sampled_ids].sum(axis=1)

    boot_rate_a = boot_sum_a / float(n)
    boot_rate_b = boot_sum_b / float(n)
    boot_delta_pp = (boot_rate_b - boot_rate_a) * 100.0

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    rate_a = float(arr_a.mean())
    rate_b = float(arr_b.mean())
    delta_pp = (rate_b - rate_a) * 100.0

    ci_a = [round(float(np.percentile(boot_rate_a, lo_q)), 6), round(float(np.percentile(boot_rate_a, hi_q)), 6)]
    ci_b = [round(float(np.percentile(boot_rate_b, lo_q)), 6), round(float(np.percentile(boot_rate_b, hi_q)), 6)]
    ci_delta = [
        round(float(np.percentile(boot_delta_pp, lo_q)), 4),
        round(float(np.percentile(boot_delta_pp, hi_q)), 4),
    ]

    return {
        "rate_a": round(rate_a, 6),
        "rate_b": round(rate_b, 6),
        "delta_pp": round(delta_pp, 4),
        "ci_a": ci_a,
        "ci_b": ci_b,
        "ci_delta_pp": ci_delta,
    }


def compute_paired_metric_block(
    a_vals: list[int],
    b_vals: list[int],
    strata: list[str],
    *,
    status: str = "completed",
    n_boot: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Build contract metrics.json entry for one evaluation metric."""
    mc = exact_mcnemar_test(a_vals, b_vals)
    bs = stratified_bootstrap_ci(a_vals, b_vals, strata, n_boot=n_boot, seed=seed)
    return {
        "n": len(a_vals),
        "rate_a": bs["rate_a"],
        "rate_b": bs["rate_b"],
        "delta_pp": bs["delta_pp"],
        "ci_a": bs["ci_a"],
        "ci_b": bs["ci_b"],
        "ci_delta_pp": bs["ci_delta_pp"],
        "only_a": mc["only_a"],
        "only_b": mc["only_b"],
        "mcnemar_p": mc["mcnemar_p"],
        "status": status,
    }
