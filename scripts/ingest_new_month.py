"""Utility to simulate or append a new monthly batch of MTC toll flow records (scripts/ingest_new_month.py).

Allows the team to easily add a new month of data (e.g., 2026-04) to `data/raw/peajes_2014_2026.csv`
or roll back to the original 2026-03 cutoff when demonstrating the MLOps retraining pipeline.

Usage:
    # Append the next month automatically (e.g., 2026-04) with +3.5% YoY trend
    python scripts/ingest_new_month.py --growth-pct 3.5

    # Roll back any months after 2026-03 to restore the baseline dataset
    python scripts/ingest_new_month.py --reset-to 202603
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "peajes_2014_2026.csv"


def _fmt_thousands(n: int) -> str:
    return f"{int(max(0, round(n))):,}".replace(",", " ")


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest or reset monthly MTC toll flow data.")
    parser.add_argument("--growth-pct", type=float, default=3.5, help="YoY growth % applied to generate new month.")
    parser.add_argument("--reset-to", type=str, default=None, help="Reset dataset up to YYYYMM (e.g., 202603).")
    args = parser.parse_args()

    raw = pd.read_csv(RAW_CSV, sep=";", encoding="latin-1", dtype=str)

    if args.reset_to:
        before = len(raw)
        raw = raw[raw["PERIODO"].str.strip() <= args.reset_to].copy()
        raw.to_csv(RAW_CSV, sep=";", encoding="latin-1", index=False, lineterminator="\r\n")
        print(f"✔ Reset {RAW_CSV.name} to PERIODO <= {args.reset_to} ({before} -> {len(raw)} rows)")
        return 0

    # Find latest (ANIO, MES) in the raw CSV
    anios = pd.to_numeric(raw["ANIO"].str.strip(), errors="coerce")
    max_anio = int(anios.max())
    meses_max_anio = pd.to_numeric(raw.loc[anios == max_anio, "MES"].str.strip(), errors="coerce")
    max_mes = int(meses_max_anio.max())

    next_date = pd.Timestamp(max_anio, max_mes, 1) + pd.DateOffset(months=1)
    new_anio, new_mes = next_date.year, next_date.month
    new_periodo = f"{new_anio}{new_mes:02d}"
    prev_periodo = f"{max_anio}{max_mes:02d}"

    last_rows = raw[raw["PERIODO"].str.strip() == prev_periodo].copy()
    rng = np.random.default_rng(seed=new_anio * 100 + new_mes)
    factor = 1.0 + (args.growth_pct / 100.0)

    new_rows = []
    for _, row in last_rows.iterrows():
        v_tot = int(str(row["VEH_TOTAL"]).replace(" ", "") or "0")
        if v_tot <= 0:
            continue
        v_lig = int(str(row["VEH_LIGEROS_TOTAL"]).replace(" ", "") or "0")
        v_pes = int(str(row["VEH_PESADOS_TOTAL"]).replace(" ", "") or "0")

        noise = float(rng.normal(1.0, 0.018))
        new_lig = max(1, int(round(v_lig * factor * noise)))
        new_pes = max(1, int(round(v_pes * factor * noise)))
        new_tot = new_lig + new_pes

        r = row.copy()
        r["VEH_LIGEROS_TOTAL"] = _fmt_thousands(new_lig)
        r["VEH_PESADOS_TOTAL"] = _fmt_thousands(new_pes)
        r["VEH_TOTAL"] = _fmt_thousands(new_tot)
        r["VEH_IMD"] = _fmt_thousands(round(new_tot / 30))
        r["ANIO"] = str(new_anio)
        r["MES"] = f"{new_mes:02d}"
        r["PERIODO"] = new_periodo
        new_rows.append(r)

    updated = pd.concat([raw, pd.DataFrame(new_rows)], ignore_index=True)
    updated.to_csv(RAW_CSV, sep=";", encoding="latin-1", index=False, lineterminator="\r\n")
    print(f"✅ Ingested {len(new_rows)} active toll records for period {new_anio}-{new_mes:02d} ({new_periodo}) into {RAW_CSV.name}")
    print(f"   Total rows: {len(raw):,} -> {len(updated):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
