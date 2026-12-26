"""Command-line entry point for ingestion, training, 80-case eval, portal export, and API serving."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from commerce_copilot.config import load_config
from commerce_copilot.data.demo import DEMO_SEED, generate_demo_tables
from commerce_copilot.data.ingest import (
    build_warehouse_tables,
    ingest_olist_csv_dir,
    ingest_to_postgres,
)
from commerce_copilot.data.repository import DataRepository, PostgresRepository, SnapshotRepository
from commerce_copilot.evaluation.run import run_evaluation
from commerce_copilot.portal.export import export_portal_snapshot
from commerce_copilot.risk.train import train_and_evaluate


def _resolve_repo(demo: bool, raw_dir: Path | None) -> DataRepository:
    cfg = load_config()
    if raw_dir is not None:
        tables = ingest_olist_csv_dir(raw_dir, validate_total_rows=True)
        snap = build_warehouse_tables(tables, source="olist_csv")
        return SnapshotRepository(snapshot=snap)
    if demo or cfg.storage_mode == "demo":
        return SnapshotRepository.from_demo(seed=DEMO_SEED)
    if cfg.database_url:
        return PostgresRepository(
            database_url=cfg.database_url,
            train_url=cfg.database_train_url,
            attribution_url=cfg.database_attribution_url,
        )
    return SnapshotRepository.from_demo(seed=DEMO_SEED)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="commerce-copilot",
        description="AI E-Commerce Fulfillment Delay Prediction & Controlled Text-to-SQL Decision Copilot CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest demo or Olist CSV 9-table dataset and verify reconciliation")
    p_ing.add_argument("--demo", action="store_true", help="Use deterministic seed=2026 demo dataset")
    p_ing.add_argument("--raw-dir", type=Path, default=None, help="Path to read-only Olist CSV directory")
    p_ing.add_argument("--to-postgres", action="store_true", help="Load verified batch into PostgreSQL 18")

    p_tr = sub.add_parser("train", help="Run leakage-proof temporal split, 3-model training, calibration & SHAP")
    p_tr.add_argument("--demo", action="store_true", help="Train on deterministic demo snapshot")
    p_tr.add_argument("--raw-dir", type=Path, default=None, help="Train on read-only Olist CSV directory")
    p_tr.add_argument("--run-id", type=str, default=None, help="Explicit model run_id")

    p_ev = sub.add_parser("eval", help="Run 80-case statistics-driven AI Evaluation suite")
    p_ev.add_argument("--mode", choices=("offline", "online"), default="offline")
    p_ev.add_argument("--run-id", type=str, default=None)

    p_exp = sub.add_parser("export-portal", help="Export aggregated outputs/portal_snapshot.json")
    p_exp.add_argument("--demo", action="store_true", default=False)
    p_exp.add_argument("--raw-dir", type=Path, default=None, help="Export from read-only Olist CSV directory")
    p_exp.add_argument("--output", type=Path, default=None)

    p_all = sub.add_parser("run-all", help="Run full pipeline: ingest -> train -> eval -> export-portal")
    p_all.add_argument("--demo", action="store_true", default=False)
    p_all.add_argument("--raw-dir", type=Path, default=None, help="Run full pipeline on read-only Olist CSV directory")
    p_all.add_argument("--to-postgres", action="store_true", help="Also load verified batch into PostgreSQL 18")
    p_all.add_argument("--run-id", type=str, default=None)

    p_srv = sub.add_parser("serve", help="Start FastAPI server via uvicorn")
    p_srv.add_argument("--host", type=str, default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config()

    if args.command == "ingest":
        if args.raw_dir is not None:
            raw_tables = ingest_olist_csv_dir(args.raw_dir, validate_total_rows=True)
            source = "olist_csv"
        else:
            raw_tables = generate_demo_tables(seed=DEMO_SEED)
            source = "demo"

        if args.to_postgres:
            if not cfg.database_url:
                print("ERROR: DATABASE_URL is required for --to-postgres", file=sys.stderr)
                return 2
            snap = ingest_to_postgres(cfg.database_url, raw_tables=raw_tables, source=source)
        else:
            snap = build_warehouse_tables(raw_tables, source=source)

        print(
            json.dumps(
                {
                    "status": "ok",
                    "batch_id": snap.batch_id,
                    "source": snap.source,
                    "table_counts": snap.table_counts,
                    "reconciliation": snap.reconciliation,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "train":
        repo = _resolve_repo(demo=args.demo, raw_dir=args.raw_dir)
        art = train_and_evaluate(repo, run_id=args.run_id)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "run_id": art.run_id,
                    "model_version": art.model_version,
                    "winner_model": art.winner_model,
                    "threshold": art.threshold,
                    "output_dir": str(art.output_dir),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "eval":
        res = run_evaluation(mode=args.mode, run_id=args.run_id, config=cfg)
        print(
            json.dumps(
                {
                    "status": res.manifest["status"],
                    "run_id": res.run_id,
                    "output_dir": str(res.output_dir),
                    "overall_pass_rate": res.metrics["overall_pass_rate"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "export-portal":
        repo = _resolve_repo(demo=args.demo, raw_dir=args.raw_dir)
        payload = export_portal_snapshot(repo, output_path=args.output, config=cfg)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "snapshot_id": payload["meta"]["snapshot_id"],
                    "model_version": payload["meta"]["model_version"],
                    "months": len(payload["meta"]["months"]),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "run-all":
        if args.to_postgres:
            if not cfg.database_url:
                print("ERROR: DATABASE_URL is required for --to-postgres", file=sys.stderr)
                return 2
            if args.raw_dir is not None:
                raw_tables = ingest_olist_csv_dir(args.raw_dir, validate_total_rows=True)
                snap = ingest_to_postgres(cfg.database_url, raw_tables=raw_tables, source="olist_csv")
            else:
                raw_tables = generate_demo_tables(seed=DEMO_SEED)
                snap = ingest_to_postgres(cfg.database_url, raw_tables=raw_tables, source="demo")
            repo: DataRepository = SnapshotRepository(snapshot=snap)
        else:
            repo = _resolve_repo(demo=args.demo, raw_dir=args.raw_dir)
        model_art = train_and_evaluate(repo, run_id=args.run_id)
        eval_res = run_evaluation(
            mode="offline",
            run_id=f"eval_{args.run_id}" if args.run_id else None,
            config=cfg,
        )
        portal_payload = export_portal_snapshot(
            repo,
            model_dir=model_art.output_dir,
            eval_dir=eval_res.output_dir,
            config=cfg,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "snapshot_id": portal_payload["meta"]["snapshot_id"],
                    "model_run_id": model_art.run_id,
                    "winner_model": model_art.winner_model,
                    "eval_run_id": eval_res.run_id,
                    "eval_overall": eval_res.metrics["overall_pass_rate"],
                    "portal_snapshot": str(cfg.outputs_dir / "portal_snapshot.json"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "serve":
        import uvicorn

        uvicorn.run("commerce_copilot.api.main:app", host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
