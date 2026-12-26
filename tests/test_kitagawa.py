"""Regression tests for symmetric Kitagawa decomposition (delay_rate & gmv_brl)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from commerce_copilot.attribution.kitagawa import (
    InsufficientDataError,
    compute_kitagawa,
    compute_kitagawa_from_frames,
)
from commerce_copilot.data.repository import SnapshotRepository


def test_delay_rate_and_gmv_kitagawa_exact_identity_on_demo() -> None:
    repo = SnapshotRepository.from_demo(orders_per_month=120)
    latest_month = repo.get_available_months()[-1]

    for metric in ("delay_rate", "gmv_brl"):
        for dim in ("state", "category"):
            for comp in ("mom", "yoy"):
                res = compute_kitagawa(
                    repo,
                    metric=metric,  # type: ignore[arg-type]
                    dimension=dim,  # type: ignore[arg-type]
                    month=latest_month,
                    comparison=comp,  # type: ignore[arg-type]
                    top_k=5,
                )
                tol = Decimal("1e-8") * max(Decimal("1"), abs(res.delta))
                assert abs(res.residual) <= tol

                # Even after folding beyond top_k into "其他", scale + sum(groups) == delta!
                folded_sum = res.scale + sum((g.total for g in res.groups), Decimal("0"))
                assert abs(res.delta - folded_sum) <= tol

                if metric == "delay_rate":
                    assert res.scale == Decimal("0")
                    assert res.unit == "pp"
                else:
                    assert res.unit == "BRL"

                # Groups sorted by |total| desc, key asc (excluding trailing "其他")
                non_other = [g for g in res.groups if g.key != "其他"]
                expected_order = sorted(non_other, key=lambda g: (-abs(g.total), g.key))
                assert [g.key for g in non_other] == [g.key for g in expected_order]


def test_single_period_empty_group_imputation_and_double_empty_exclusion() -> None:
    base_df = pd.DataFrame(
        [
            {"group_key": "SP", "order_count": 100, "delivered_count": 100, "late_count": 10, "gmv_brl": 10000.00},
            {"group_key": "MG", "order_count": 50, "delivered_count": 50, "late_count": 5, "gmv_brl": 5000.00},
            {"group_key": "EMPTY", "order_count": 0, "delivered_count": 0, "late_count": 0, "gmv_brl": 0.00},
        ]
    )
    curr_df = pd.DataFrame(
        [
            {"group_key": "SP", "order_count": 100, "delivered_count": 100, "late_count": 15, "gmv_brl": 12000.00},
            {"group_key": "BA", "order_count": 60, "delivered_count": 60, "late_count": 18, "gmv_brl": 9000.00},
            {"group_key": "EMPTY", "order_count": 0, "delivered_count": 0, "late_count": 0, "gmv_brl": 0.00},
        ]
    )

    res_rate = compute_kitagawa_from_frames(
        base_df=base_df,
        curr_df=curr_df,
        metric="delay_rate",
        dimension="state",
        base_month="2026-01",
        current_month="2026-02",
        comparison="mom",
        top_k=10,
    )
    by_key = {g.key: g for g in res_rate.groups}
    assert "EMPTY" not in by_key
    assert by_key["MG"].imputed is True
    assert by_key["MG"].within == Decimal("0")
    assert by_key["BA"].imputed is True
    assert by_key["BA"].within == Decimal("0")
    assert abs(res_rate.residual) <= Decimal("1e-8")

    res_gmv = compute_kitagawa_from_frames(
        base_df=base_df,
        curr_df=curr_df,
        metric="gmv_brl",
        dimension="state",
        base_month="2026-01",
        current_month="2026-02",
        comparison="mom",
        top_k=10,
    )
    assert abs(res_gmv.residual) <= Decimal("1e-8") * max(Decimal("1"), abs(res_gmv.delta))
    assert res_gmv.scale != Decimal("0")


def test_insufficient_data_on_zero_denominator_or_missing_month() -> None:
    zero_fixture = Path(__file__).resolve().parents[1] / "eval" / "fixtures" / "fixture_zero_denom.json"
    repo = SnapshotRepository.from_fixture_file(zero_fixture)

    # 2026-04 has delivered_count == 0 -> INSUFFICIENT_DATA
    with pytest.raises(InsufficientDataError) as exc1:
        compute_kitagawa(
            repo,
            metric="delay_rate",
            dimension="state",
            month="2026-04",
            comparison="mom",
        )
    assert exc1.value.reason_code == "INSUFFICIENT_DATA"

    # YoY 2025-04 missing -> INSUFFICIENT_DATA
    with pytest.raises(InsufficientDataError) as exc2:
        compute_kitagawa(
            repo,
            metric="gmv_brl",
            dimension="state",
            month="2026-04",
            comparison="yoy",
        )
    assert exc2.value.reason_code == "INSUFFICIENT_DATA"
