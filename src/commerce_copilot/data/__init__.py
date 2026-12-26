"""Data ingestion, deterministic demo generator, and repository abstraction."""

from commerce_copilot.data.demo import generate_demo_tables
from commerce_copilot.data.ingest import (
    OLIST_CSV_MAP,
    REAL_EXPECTED_TOTAL_ROWS,
    WarehouseSnapshot,
    build_warehouse_tables,
    ingest_olist_csv_dir,
    ingest_to_postgres,
)
from commerce_copilot.data.repository import (
    DataRepository,
    PostgresRepository,
    SnapshotRepository,
)

__all__ = [
    "DataRepository",
    "OLIST_CSV_MAP",
    "PostgresRepository",
    "REAL_EXPECTED_TOTAL_ROWS",
    "SnapshotRepository",
    "WarehouseSnapshot",
    "build_warehouse_tables",
    "generate_demo_tables",
    "ingest_olist_csv_dir",
    "ingest_to_postgres",
]
