"""Deterministic copilot tool registry, JSON Pointer evidence verifier, and dual-mode router."""

from commerce_copilot.copilot.evidence import (
    EvidenceVerificationError,
    build_attribution_evidence,
    build_delay_evidence,
    build_query_evidence,
    format_display_value,
    resolve_json_pointer,
    verify_evidence,
)
from commerce_copilot.copilot.router import CopilotRouter, ServiceUnavailableError
from commerce_copilot.copilot.tools import CopilotToolkit, ToolEnvelope

__all__ = [
    "CopilotRouter",
    "CopilotToolkit",
    "EvidenceVerificationError",
    "ServiceUnavailableError",
    "ToolEnvelope",
    "build_attribution_evidence",
    "build_delay_evidence",
    "build_query_evidence",
    "format_display_value",
    "resolve_json_pointer",
    "verify_evidence",
]
