"""CLI to compute order-level fulfillment tradeoffs and export non-JSON business deliverables."""

from __future__ import annotations

import argparse
from pathlib import Path

from commerce_copilot.config import PROJECT_ROOT, load_config, load_model_config
from commerce_copilot.data.demo import DEMO_SEED, generate_demo_tables
from commerce_copilot.data.ingest import build_warehouse_tables, ingest_olist_csv_dir
from commerce_copilot.data.repository import SnapshotRepository
from commerce_copilot.ops.business_tradeoffs import (
    export_tradeoff_deliverables,
    load_frozen_bundle,
    run_business_tradeoffs_from_snapshot,
)
from commerce_copilot.risk.train import train_and_evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fulfillment intervention strategy, censoring bias, and guardrail boundary analysis."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Path to the 9 Olist raw CSV files (overrides OLIST_RAW_DIR).",
    )
    parser.add_argument(
        "--bundle-path",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "model" / "olist_full_2026" / "model_bundle.joblib",
        help="Path to frozen model_bundle.joblib.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run on built-in synthetic demo dataset instead of Olist raw CSVs.",
    )
    parser.add_argument(
        "--worklist-size",
        type=int,
        default=70,
        help="Number of prioritized test orders to export in the ops worklist (60-80 recommended).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts",
        help="Directory for CSV deliverables.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="Directory for Markdown report deliverables.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app_cfg = load_config()
    model_cfg = load_model_config()

    if args.demo:
        raw_tables = generate_demo_tables(seed=DEMO_SEED)
        snapshot = build_warehouse_tables(raw_tables, source="demo")
        repo = SnapshotRepository(snapshot)
        trained = train_and_evaluate(repo, run_id="demo_tradeoffs_tmp", model_cfg=model_cfg)
        bundle = load_frozen_bundle(trained.output_dir / "model_bundle.joblib")
    else:
        raw_dir = args.raw_dir or app_cfg.olist_raw_dir
        if raw_dir is None:
            raise SystemExit(
                "No Olist raw directory provided. Pass --raw-dir <path>, set OLIST_RAW_DIR, or use --demo."
            )
        raw_tables = ingest_olist_csv_dir(raw_dir, validate_total_rows=True)
        snapshot = build_warehouse_tables(raw_tables, source="olist_csv")
        bundle = load_frozen_bundle(args.bundle_path)

    result = run_business_tradeoffs_from_snapshot(
        snapshot,
        bundle,
        model_cfg=model_cfg,
        worklist_sample_size=args.worklist_size,
        seed=int(model_cfg.get("seed", 2026)),
    )
    paths = export_tradeoff_deliverables(
        result,
        artifacts_dir=args.artifacts_dir,
        reports_dir=args.reports_dir,
    )

    print(
        f"Completed business tradeoffs for source={result.dataset_source} "
        f"model={result.model_version} "
        f"test_roc_auc={result.test_metrics['roc_auc']:.6f} "
        f"test_pr_auc={result.test_metrics['pr_auc']:.6f} "
        f"test_brier={result.test_metrics['brier']:.6f}"
    )
    for key, out_path in paths.items():
        try:
            display = out_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            display = out_path.name
        print(f"  - {key}: {display}")


if __name__ == "__main__":
    main()
