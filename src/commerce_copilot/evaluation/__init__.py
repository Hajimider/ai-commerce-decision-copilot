"""80-case statistics-driven AI Evaluation suite with exact McNemar & stratified Bootstrap CI."""

from commerce_copilot.evaluation.paired import (
    BOOTSTRAP_REPS,
    BOOTSTRAP_SEED,
    exact_mcnemar_test,
    stratified_bootstrap_ci,
)
from commerce_copilot.evaluation.run import EvalRunResult, run_evaluation

__all__ = [
    "BOOTSTRAP_REPS",
    "BOOTSTRAP_SEED",
    "EvalRunResult",
    "exact_mcnemar_test",
    "run_evaluation",
    "stratified_bootstrap_ci",
]
