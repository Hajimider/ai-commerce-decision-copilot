"""Offline subsidy and reroute policy sensitivity matrix simulation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_policy_matrix(
    probabilities: np.ndarray,
    threshold: float,
    capacity_ratio: float,
    policy_config: dict[str, Any],
) -> pd.DataFrame:
    """Evaluate offline expected net benefit over r in {0, 0.1, 0.2, 0.3} x C in {2, 5, 10} BRL.

    Selected set S: orders with p_i >= threshold, sorted by p_i desc, capped at floor(N * capacity_ratio).
    Formula: net_brl = sum_{i in S}(p_i * r * L - C). Baseline (no intervention) is 0.
    """
    probs = np.asarray(probabilities, dtype=float)
    n_total = len(probs)
    max_cap = max(1, int(np.floor(n_total * capacity_ratio))) if n_total > 0 else 0

    eligible = probs[probs >= threshold]
    eligible_sorted = np.sort(eligible)[::-1]
    selected = eligible_sorted[:max_cap]
    selected_n = int(len(selected))
    sum_p = float(selected.sum()) if selected_n > 0 else 0.0

    r_grid = [float(x) for x in policy_config["relative_risk_reductions"]]
    c_grid = [float(x) for x in policy_config["intervention_costs_brl"]]
    strategies: dict[str, dict[str, Any]] = policy_config["strategies"]

    rows: list[dict[str, Any]] = []
    for strategy_name, spec in strategies.items():
        loss_brl = float(spec["loss_per_delay_brl"])
        if loss_brl <= 0:
            raise ValueError(f"loss_per_delay_brl must be positive for {strategy_name}")
        for r in r_grid:
            for cost_brl in c_grid:
                expected_avoided = sum_p * r
                net_brl = sum_p * r * loss_brl - selected_n * cost_brl
                rows.append(
                    {
                        "strategy": strategy_name,
                        "r": round(r, 4),
                        "cost_brl": round(cost_brl, 2),
                        "loss_brl": round(loss_brl, 2),
                        "selected_n": selected_n,
                        "expected_avoided": round(expected_avoided, 4),
                        "net_brl": round(net_brl, 2),
                    }
                )

    return pd.DataFrame(
        rows,
        columns=[
            "strategy",
            "r",
            "cost_brl",
            "loss_brl",
            "selected_n",
            "expected_avoided",
            "net_brl",
        ],
    )
