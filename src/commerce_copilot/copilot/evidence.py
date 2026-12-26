"""RFC 6901 JSON Pointer evidence builder and strict numerical/attribution verifier."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from commerce_copilot.api.schemas import (
    AttributionResult,
    DelayResult,
    Evidence,
    QueryTable,
)
from commerce_copilot.copilot.tools import ToolEnvelope

FLOAT_TOL = Decimal("1e-8")


class EvidenceVerificationError(ValueError):
    """Raised when evidence pointers, values, signs, units, or identities fail verification (HTTP 502)."""


def format_display_value(raw: Decimal | float | int | None, unit: str) -> str:
    """Format values with distinct percentage (%) vs percentage-point (pp) templates."""
    if raw is None:
        return "null"
    dec = raw if isinstance(raw, Decimal) else Decimal(str(raw))
    if unit == "BRL":
        return f"R$ {dec:,.2f}"
    if unit == "count":
        return f"{int(round(float(dec))):,d}"
    if unit == "ratio":
        pct = dec * Decimal("100")
        return f"{pct:.2f}%"
    if unit == "pp":
        pp = dec * Decimal("100")
        return f"{pp:+.2f} pp"
    if unit == "log_odds":
        return f"{dec:+.4f}"
    return f"{dec:.4f}"


def resolve_json_pointer(document: Any, pointer: str) -> Any:
    """Resolve an RFC 6901 JSON Pointer (e.g. '/rows/0/value', '/groups/0/total')."""
    if not pointer.startswith("/"):
        raise EvidenceVerificationError(f"JSON Pointer must start with '/': {pointer!r}")
    parts = [p.replace("~1", "/").replace("~0", "~") for p in pointer.lstrip("/").split("/")]
    cur = document
    for part in parts:
        if isinstance(cur, dict):
            if part not in cur:
                raise EvidenceVerificationError(f"JSON Pointer key not found: {pointer!r} ({part!r})")
            cur = cur[part]
        elif isinstance(cur, list):
            if not part.isdigit():
                raise EvidenceVerificationError(f"JSON Pointer list index invalid: {pointer!r}")
            idx = int(part)
            if idx < 0 or idx >= len(cur):
                raise EvidenceVerificationError(f"JSON Pointer index out of range: {pointer!r}")
            cur = cur[idx]
        else:
            raise EvidenceVerificationError(f"Cannot traverse pointer {pointer!r} into {type(cur).__name__}")
    return cur


def _values_match(expected: Any, actual: Any, unit: str) -> bool:
    if expected is None and actual is None:
        return True
    if expected is None or actual is None:
        return False
    exp_d = expected if isinstance(expected, Decimal) else Decimal(str(expected))
    act_d = actual if isinstance(actual, Decimal) else Decimal(str(actual))

    if unit == "BRL":
        return exp_d.quantize(Decimal("0.01")) == act_d.quantize(Decimal("0.01"))
    if unit == "count":
        return int(exp_d) == int(act_d) and exp_d == act_d
    tol = FLOAT_TOL * max(Decimal("1"), abs(exp_d))
    return abs(exp_d - act_d) <= tol


def build_query_evidence(envelope: ToolEnvelope) -> list[Evidence]:
    if not isinstance(envelope.payload, QueryTable):
        raise TypeError("Expected QueryTable payload.")
    ev_list: list[Evidence] = []
    for idx, row in enumerate(envelope.payload.rows):
        row_key = f"{row.month}|{row.dimension_value}" if row.dimension_value else row.month
        ev_list.append(
            Evidence(
                call_id=envelope.call_id,
                path=f"/rows/{idx}/value",
                row_key=row_key,
                raw=row.value,
                unit=row.unit,
                display=format_display_value(row.value, row.unit),
            )
        )
    return ev_list


def build_attribution_evidence(envelope: ToolEnvelope) -> list[Evidence]:
    if not isinstance(envelope.payload, AttributionResult):
        raise TypeError("Expected AttributionResult payload.")
    res = envelope.payload
    meta = envelope.extra_meta or {}
    base_unit = "ratio" if res.unit == "pp" else res.unit
    delta_unit = res.unit

    ev_list: list[Evidence] = [
        Evidence(
            call_id=envelope.call_id,
            path="/base",
            row_key=f"base:{meta.get('base_month', 'base')}",
            raw=res.base,
            unit=base_unit,
            display=format_display_value(res.base, base_unit),
        ),
        Evidence(
            call_id=envelope.call_id,
            path="/current",
            row_key=f"current:{meta.get('current_month', 'current')}",
            raw=res.current,
            unit=base_unit,
            display=format_display_value(res.current, base_unit),
        ),
        Evidence(
            call_id=envelope.call_id,
            path="/delta",
            row_key="delta",
            raw=res.delta,
            unit=delta_unit,
            display=format_display_value(res.delta, delta_unit),
        ),
    ]
    if res.unit == "BRL":
        ev_list.append(
            Evidence(
                call_id=envelope.call_id,
                path="/scale",
                row_key="scale",
                raw=res.scale,
                unit="BRL",
                display=format_display_value(res.scale, "BRL"),
            )
        )
    for idx, grp in enumerate(res.groups):
        ev_list.extend(
            [
                Evidence(
                    call_id=envelope.call_id,
                    path=f"/groups/{idx}/total",
                    row_key=f"{grp.key}:total",
                    raw=grp.total,
                    unit=delta_unit,
                    display=format_display_value(grp.total, delta_unit),
                ),
                Evidence(
                    call_id=envelope.call_id,
                    path=f"/groups/{idx}/structure",
                    row_key=f"{grp.key}:structure",
                    raw=grp.structure,
                    unit=delta_unit,
                    display=format_display_value(grp.structure, delta_unit),
                ),
                Evidence(
                    call_id=envelope.call_id,
                    path=f"/groups/{idx}/within",
                    row_key=f"{grp.key}:within",
                    raw=grp.within,
                    unit=delta_unit,
                    display=format_display_value(grp.within, delta_unit),
                ),
            ]
        )
    return ev_list


def build_delay_evidence(envelope: ToolEnvelope) -> list[Evidence]:
    if not isinstance(envelope.payload, DelayResult):
        raise TypeError("Expected DelayResult payload.")
    res = envelope.payload
    ev_list: list[Evidence] = [
        Evidence(
            call_id=envelope.call_id,
            path="/probability",
            row_key="probability",
            raw=res.probability,
            unit="ratio",
            display=format_display_value(res.probability, "ratio"),
        ),
        Evidence(
            call_id=envelope.call_id,
            path="/threshold",
            row_key="threshold",
            raw=res.threshold,
            unit="ratio",
            display=format_display_value(res.threshold, "ratio"),
        ),
    ]
    for idx, contrib in enumerate(res.top):
        ev_list.append(
            Evidence(
                call_id=envelope.call_id,
                path=f"/top/{idx}/shap_value",
                row_key=f"shap:{contrib.feature}",
                raw=contrib.shap_value,
                unit="log_odds",
                display=format_display_value(contrib.shap_value, "log_odds"),
            )
        )
    return ev_list


def verify_evidence(
    summary: str,
    evidence_list: list[Evidence],
    envelope: ToolEnvelope,
) -> None:
    """Strictly verify all evidence items against the current ToolEnvelope payload & invariants."""
    if not summary or not summary.strip():
        raise EvidenceVerificationError("Answer summary cannot be empty.")

    payload_dict = envelope.payload.model_dump(mode="python")

    for ev in evidence_list:
        if ev.call_id != envelope.call_id:
            raise EvidenceVerificationError(
                f"Cross-request evidence rejected: ev.call_id={ev.call_id!r} != {envelope.call_id!r}"
            )
        resolved = resolve_json_pointer(payload_dict, ev.path)
        if not _values_match(resolved, ev.raw, ev.unit):
            raise EvidenceVerificationError(
                f"Evidence value mismatch at {ev.path}: expected {resolved!r}, got {ev.raw!r} ({ev.unit})"
            )
        expected_display = format_display_value(ev.raw if isinstance(ev.raw, (Decimal, float, int)) else None, ev.unit)
        if ev.display != expected_display:
            raise EvidenceVerificationError(
                f"Evidence display mismatch at {ev.path}: expected {expected_display!r}, got {ev.display!r}"
            )

    # Tool-specific structural invariants
    if isinstance(envelope.payload, AttributionResult):
        res = envelope.payload
        # Verify Kitagawa total identity
        reconstructed = res.scale + sum((g.total for g in res.groups), Decimal("0"))
        diff = abs(res.delta - reconstructed)
        tol = FLOAT_TOL * max(Decimal("1"), abs(res.delta))
        if diff > tol:
            raise EvidenceVerificationError(
                f"Attribution total identity mismatch: delta={res.delta}, sum={reconstructed}"
            )
        # Verify contributor ordering (excluding optional trailing '其他')
        non_other = [g for g in res.groups if g.key != "其他"]
        expected_order = sorted(non_other, key=lambda g: (-abs(g.total), g.key))
        if [g.key for g in non_other] != [g.key for g in expected_order]:
            raise EvidenceVerificationError("Attribution contributor ordering is invalid.")
        # Ensure primary delta display appears in summary
        delta_disp = format_display_value(res.delta, res.unit)
        if delta_disp not in summary:
            raise EvidenceVerificationError(
                f"Summary missing verified attribution delta {delta_disp!r}."
            )
    elif isinstance(envelope.payload, DelayResult):
        prob_disp = format_display_value(envelope.payload.probability, "ratio")
        if prob_disp not in summary:
            raise EvidenceVerificationError(
                f"Summary missing verified delay probability {prob_disp!r}."
            )
    elif isinstance(envelope.payload, QueryTable) and envelope.payload.rows and not evidence_list:
        raise EvidenceVerificationError("Non-empty QueryTable requires evidence pointers.")
