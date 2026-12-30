"""SQL (DuckDB) versions of three rules, kept in sql/*.sql.

They exist so the same logic can be checked two ways: tests/test_rules.py asserts
that the SQL and pandas scores agree for every account.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from generator.synth import Dataset

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
SQL_RULES = ("device_cluster", "promo_redeem_velocity", "wagering_ratio")


def run_sql_rule(name: str, d: Dataset) -> pd.Series:
    if name not in SQL_RULES:
        raise ValueError(f"no SQL version of rule '{name}'")
    sql = (SQL_DIR / f"{name}.sql").read_text(encoding="utf-8")
    con = duckdb.connect(database=":memory:")
    try:
        con.register("users", d.users)
        con.register("transactions", d.transactions)
        con.register("bonuses", d.bonuses)
        df = con.execute(sql).df()
    finally:
        con.close()
    return df.set_index("user_id")["score"].astype(float)
