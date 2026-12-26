"""Exact symmetric Kitagawa decomposition for delay_rate and gmv_brl."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, getcontext
from typing import Literal

import pandas as pd

from commerce_copilot.data.repository import DataRepository

# High precision for exact identity verification
getcontext().prec = 28

RESIDUAL_TOL = Decimal("1e-8")


class InsufficientDataError(ValueError):
    """Raised with reason code INSUFFICIENT_DATA when months are missing/incomplete or denominators are 0."""

    def __init__(self, message: str, reason_code: str = "INSUFFICIENT_DATA") -> None:
        super().__init__(message)
        self.reason_code = reason_code


class KitagawaResidualError(RuntimeError):
    """Raised if Kitagawa decomposition identity residual exceeds tolerance."""


@dataclass(frozen=True)
class KitagawaGroupEffect:
    key: str
    base_n: int
    current_n: int
    structure: Decimal
    within: Decimal
    total: Decimal
    imputed: bool


@dataclass(frozen=True)
class KitagawaResult:
    metric: Literal["delay_rate", "gmv_brl"]
    dimension: Literal["state", "category"]
    base_month: str
    current_month: str
    comparison: Literal["mom", "yoy"]
    base_total_n: int
    current_total_n: int
    base: Decimal
    current: Decimal
    delta: Decimal
    unit: str
    scale: Decimal
    groups: list[KitagawaGroupEffect]
    all_groups: list[KitagawaGroupEffect]
    residual: Decimal


def resolve_comparison_month(month: str, comparison: Literal["mom", "yoy"]) -> str:
    """Resolve base period YYYY-MM for MoM (previous month) or YoY (same month last year)."""
    parts = month.split("-")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        raise ValueError(f"Invalid YYYY-MM month format: {month!r}")
    year, m = int(parts[0]), int(parts[1])
    if not (1 <= m <= 12):
        raise ValueError(f"Invalid month number in {month!r}")
    if comparison == "mom":
        if m == 1:
            return f"{year - 1:04d}-12"
        return f"{year:04d}-{m - 1:02d}"
    if comparison == "yoy":
        return f"{year - 1:04d}-{m:02d}"
    raise ValueError(f"Unsupported comparison mode: {comparison!r}")


def _to_dec(val: object) -> Decimal:
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))


def compute_kitagawa(
    repository: DataRepository,
    *,
    metric: Literal["delay_rate", "gmv_brl"],
    dimension: Literal["state", "category"],
    month: str,
    comparison: Literal["mom", "yoy"],
    top_k: int = 8,
) -> KitagawaResult:
    """Compute symmetric Kitagawa decomposition over ALL aligned groups within a single snapshot.

    - delay_rate:
        w_g = delivered_g / delivered_total, r_g = late_g / delivered_g, R = sum(w_g * r_g)
        S_g = (w1 - w0) * (r1 + r0) / 2
        W_g = (w1 + w0) / 2 * (r1 - r0)
        Check: delta_R == sum(S_g + W_g), unit='pp' (values in ratio scale; displayed in percentage points)
    - gmv_brl:
        N = order_count, w_g = order_g / N, r_g = gmv_g / order_g, A = sum(w_g * r_g), GMV = N * A
        scale = (N1 - N0) * (A1 + A0) / 2
        S_g_gmv = ((N1 + N0) / 2) * (w1 - w0) * (r1 + r0) / 2
        W_g_gmv = ((N1 + N0) / 2) * (w1 + w0) / 2 * (r1 - r0)
        Check: delta_GMV == scale + sum(S_g_gmv + W_g_gmv), unit='BRL'
    - Single-period empty group: weight=0, rate inherited from the non-empty period, imputed=True.
    - Double-empty group: excluded.
    - Groups beyond top_k (sorted by |total| desc, key asc) are merged into '其他'; scale stays separate.
    """
    if metric not in ("delay_rate", "gmv_brl"):
        raise ValueError(f"Unsupported attribution metric: {metric!r}")
    if dimension not in ("state", "category"):
        raise ValueError(f"Unsupported attribution dimension: {dimension!r}")
    if not (1 <= top_k <= 20):
        raise ValueError("top_k must be between 1 and 20.")

    base_month = resolve_comparison_month(month, comparison)
    complete_months = repository.get_complete_months()
    if base_month not in complete_months or month not in complete_months:
        raise InsufficientDataError(
            f"Complete monthly data required for both {base_month} and {month}."
        )

    base_df, curr_df = repository.get_attribution_rows(dimension, base_month, month)
    if base_df.empty or curr_df.empty:
        raise InsufficientDataError(
            f"No attribution rows available for base={base_month} or current={month}."
        )

    return compute_kitagawa_from_frames(
        base_df=base_df,
        curr_df=curr_df,
        metric=metric,
        dimension=dimension,
        base_month=base_month,
        current_month=month,
        comparison=comparison,
        top_k=top_k,
    )


def compute_kitagawa_from_frames(
    *,
    base_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    metric: Literal["delay_rate", "gmv_brl"],
    dimension: Literal["state", "category"],
    base_month: str,
    current_month: str,
    comparison: Literal["mom", "yoy"],
    top_k: int = 8,
) -> KitagawaResult:
    """Core symmetric Kitagawa math operating on aligned base/current group DataFrames."""
    if metric == "delay_rate":
        denom_col = "delivered_count"
        num_col = "late_count"
        unit = "pp"
    else:
        denom_col = "order_count"
        num_col = "gmv_brl"
        unit = "BRL"

    def _agg_map(df: pd.DataFrame) -> dict[str, tuple[int, Decimal]]:
        out: dict[str, tuple[int, Decimal]] = {}
        for _, row in df.iterrows():
            key = str(row["group_key"]) if pd.notna(row["group_key"]) else "UNKNOWN"
            n_val = int(row[denom_col])
            v_val = _to_dec(row[num_col])
            prev_n, prev_v = out.get(key, (0, Decimal("0")))
            out[key] = (prev_n + n_val, prev_v + v_val)
        return out

    base_map = _agg_map(base_df)
    curr_map = _agg_map(curr_df)
    all_keys = sorted(set(base_map.keys()) | set(curr_map.keys()))

    n0_total = sum(v[0] for v in base_map.values())
    n1_total = sum(v[0] for v in curr_map.values())
    if n0_total <= 0 or n1_total <= 0:
        raise InsufficientDataError(
            f"Zero total denominator for {metric}: base_n={n0_total}, current_n={n1_total}."
        )

    n0_dec = Decimal(n0_total)
    n1_dec = Decimal(n1_total)
    num0_total = sum((v[1] for v in base_map.values()), Decimal("0"))
    num1_total = sum((v[1] for v in curr_map.values()), Decimal("0"))

    half = Decimal("0.5")
    avg_n = (n0_dec + n1_dec) * half

    if metric == "delay_rate":
        base_val = num0_total / n0_dec
        curr_val = num1_total / n1_dec
        delta_val = curr_val - base_val
        scale_effect = Decimal("0")
    else:
        base_val = num0_total
        curr_val = num1_total
        delta_val = curr_val - base_val
        a0 = num0_total / n0_dec
        a1 = num1_total / n1_dec
        scale_effect = (n1_dec - n0_dec) * ((a0 + a1) * half)

    effects: list[KitagawaGroupEffect] = []
    for key in all_keys:
        n0, v0 = base_map.get(key, (0, Decimal("0")))
        n1, v1 = curr_map.get(key, (0, Decimal("0")))

        # Exclude double-empty groups
        if n0 == 0 and n1 == 0:
            continue

        imputed = False
        w0 = Decimal(n0) / n0_dec
        w1 = Decimal(n1) / n1_dec

        if n0 == 0:
            r1 = v1 / Decimal(n1)
            r0 = r1
            imputed = True
        elif n1 == 0:
            r0 = v0 / Decimal(n0)
            r1 = r0
            imputed = True
        else:
            r0 = v0 / Decimal(n0)
            r1 = v1 / Decimal(n1)

        s_raw = (w1 - w0) * ((r0 + r1) * half)
        w_raw = ((w0 + w1) * half) * (r1 - r0)

        if metric == "delay_rate":
            s_eff = s_raw
            w_eff = w_raw
        else:
            s_eff = avg_n * s_raw
            w_eff = avg_n * w_raw

        tot_eff = s_eff + w_eff
        effects.append(
            KitagawaGroupEffect(
                key=key,
                base_n=n0,
                current_n=n1,
                structure=s_eff,
                within=w_eff,
                total=tot_eff,
                imputed=imputed,
            )
        )

    # Sort by |total| desc, key asc
    effects_sorted = sorted(effects, key=lambda g: (-abs(g.total), g.key))

    # Full-precision residual check BEFORE any top-k folding
    reconstructed = scale_effect + sum((g.total for g in effects_sorted), Decimal("0"))
    residual = delta_val - reconstructed
    tol = RESIDUAL_TOL * max(Decimal("1"), abs(delta_val))
    if abs(residual) > tol:
        raise KitagawaResidualError(
            f"Kitagawa identity residual {residual} exceeds tolerance {tol} for {metric}."
        )

    # Fold tail groups beyond top_k into "其他"
    if len(effects_sorted) > top_k:
        head = effects_sorted[:top_k]
        tail = effects_sorted[top_k:]
        other = KitagawaGroupEffect(
            key="其他",
            base_n=sum(g.base_n for g in tail),
            current_n=sum(g.current_n for g in tail),
            structure=sum((g.structure for g in tail), Decimal("0")),
            within=sum((g.within for g in tail), Decimal("0")),
            total=sum((g.total for g in tail), Decimal("0")),
            imputed=any(g.imputed for g in tail),
        )
        display_groups = [*head, other]
    else:
        display_groups = list(effects_sorted)

    return KitagawaResult(
        metric=metric,
        dimension=dimension,
        base_month=base_month,
        current_month=current_month,
        comparison=comparison,
        base_total_n=n0_total,
        current_total_n=n1_total,
        base=base_val,
        current=curr_val,
        delta=delta_val,
        unit=unit,
        scale=scale_effect,
        groups=display_groups,
        all_groups=effects_sorted,
        residual=residual,
    )
