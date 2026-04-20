"""Shared pytest fixtures.

The SparkSession fixture is module-scoped with `local[2]` — two cores is enough
for Window partitioning tests and avoids the full `local[*]` startup tax.
"""
from __future__ import annotations

import os
import shutil
import sys
from datetime import date
from pathlib import Path

import pytest

# Keep the repo root importable when pytest is invoked from anywhere.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _java_available() -> bool:
    """PySpark needs a JVM; Databricks clusters ship one, dev laptops may not."""
    return bool(shutil.which("java") or os.environ.get("JAVA_HOME"))


@pytest.fixture(scope="session")
def spark():
    """Local SparkSession shared across the test session.

    Skips cleanly when Java is unavailable (e.g. sandboxed dev environments)
    rather than emitting a JAVA_GATEWAY_EXITED traceback.
    """
    if not _java_available():
        pytest.skip("Java not available — skipping PySpark tests. Run on the cluster.")

    pyspark_submit_args = "--conf spark.driver.memory=1g pyspark-shell"
    os.environ.setdefault("PYSPARK_SUBMIT_ARGS", pyspark_submit_args)

    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.master("local[2]")
        .appName("grocery-vibe-ds-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


@pytest.fixture
def retail_24_months(spark):
    """Retail summary: 24 monthly observations for one state × industry.

    Pattern: starts at 4000, +50 per month (linear growth) so lag/growth
    calculations have easy-to-predict expected values.
    """
    from pyspark.sql.types import (
        DateType,
        DoubleType,
        StringType,
        StructField,
        StructType,
    )

    schema = StructType(
        [
            StructField("state", StringType()),
            StructField("industry", StringType()),
            StructField("month", DateType()),
            StructField("turnover_millions", DoubleType()),
        ]
    )
    rows = []
    for i in range(24):
        month_num = (i % 12) + 1
        year = 2023 + (i // 12)
        rows.append(
            (
                "New South Wales",
                "Food retailing",
                date(year, month_num, 1),
                4000.0 + i * 50.0,
            )
        )
    return spark.createDataFrame(rows, schema)


@pytest.fixture
def retail_multi_state(spark):
    """Retail summary: 14 months across two states × one industry.

    Stress-tests partitioning — the lag for VIC must not leak from NSW.
    """
    from pyspark.sql.types import (
        DateType,
        DoubleType,
        StringType,
        StructField,
        StructType,
    )

    schema = StructType(
        [
            StructField("state", StringType()),
            StructField("industry", StringType()),
            StructField("month", DateType()),
            StructField("turnover_millions", DoubleType()),
        ]
    )
    rows = []
    for state, base in [("New South Wales", 4000.0), ("Victoria", 3500.0)]:
        for i in range(14):
            month_num = (i % 12) + 1
            year = 2023 + (i // 12)
            rows.append(
                (state, "Food retailing", date(year, month_num, 1), base + i * 30.0)
            )
    return spark.createDataFrame(rows, schema)


@pytest.fixture
def cpi_yoy(spark):
    """Food inflation year-over-year change by state × quarter."""
    from pyspark.sql.types import (
        DoubleType,
        IntegerType,
        StringType,
        StructField,
        StructType,
    )

    schema = StructType(
        [
            StructField("state", StringType()),
            StructField("year", IntegerType()),
            StructField("quarter", IntegerType()),
            StructField("yoy_change_pct", DoubleType()),
        ]
    )
    rows = [
        ("New South Wales", 2023, 1, 4.8),
        ("New South Wales", 2023, 2, 4.5),
        ("New South Wales", 2023, 3, 4.1),
        ("New South Wales", 2023, 4, 3.9),
        ("New South Wales", 2024, 1, 3.5),
        ("New South Wales", 2024, 2, 3.2),
        ("Victoria", 2023, 1, 5.0),
        ("Victoria", 2023, 2, 4.8),
    ]
    return spark.createDataFrame(rows, schema)
