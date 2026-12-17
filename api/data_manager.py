"""Direct Web Data Ingestion, Validation & Live Unsupervised MLOps Retraining Manager (api/data_manager.py).

Responsibilities:
1. Validate uploaded CSV files or JSON records submitted from the Web UI:
   - Schema validation (required columns present)
   - Non-null validation
   - Domain & range validation (ANIO in 2014..2035, MES in 1..12, VEH_TOTAL >= 0)
   - Automatic preservation or imputation of light/heavy/extra-heavy splits
   - Duplicate consolidation on (CODIGO_PEAJE, ANIO, MES)
2. Persist validated records into `artifacts/history.csv`.
3. Track the strict Last-12-Months Temporal Evaluation Window invariant:
   - Evaluation window is ALWAYS `[max_date - 11 months, max_date]` (12 calendar months).
4. Retrain the unsupervised dual pipeline (`PCA + KMeans` & `IsolationForest`) using
   `scripts.train_and_evaluate.train_unsupervised_models(from_raw=False)`, enforce the
   Unsupervised MLOps Quality Gate, and promote `model.joblib` & `metadata.json`.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.train_and_evaluate import QualityGateError, train_unsupervised_models

from .unsupervised import (
    ANOMALY_FEATURES,
    HISTORY_COLUMNS,
    MODEL_DIR,
    ROOT,
    TARGET,
    build_anomaly_features,
    consolidate_raw_dataframe,
)

RAW_CSV = ROOT / "data" / "raw" / "peajes_2014_2026.csv"
REQUIRED_COLS = ["CODIGO_PEAJE", "NOMBRE_PEAJE", "DEPARTAMENTO", "ADMINIST", "VEH_TOTAL", "ANIO", "MES"]
TXT_COLS = ["CODIGO_PEAJE", "NOMBRE_PEAJE", "DEPARTAMENTO", "ADMINIST"]
TEMPLATE_COLS = [
    "CODIGO_PEAJE",
    "NOMBRE_PEAJE",
    "DEPARTAMENTO",
    "ADMINIST",
    "ANIO",
    "MES",
    "VEH_LIGEROS_TOTAL",
    "VEH_PESADOS_TOTAL",
    "VEH_EXTRA_PESADOS",
    "VEH_TOTAL",
]


class DataValidationError(ValueError):
    """Raised when uploaded data fails schema, type, range, or Quality Gate validation."""

    def __init__(self, message: str, errors: list[str] | None = None):
        super().__init__(message)
        self.errors = errors or [message]


def get_split_summary(history_df: pd.DataFrame) -> dict[str, Any]:
    """Compute the Baseline vs. Last-12-Months Evaluation Window summary on history_df."""
    data = build_anomaly_features(history_df, dropna_valid=True)
    max_date = data["FECHA"].max()
    corte = max_date - pd.DateOffset(months=11)
    base_df = data[data["FECHA"] < corte]
    eval_df = data[data["FECHA"] >= corte]
    eval_months = int(eval_df["FECHA"].dt.to_period("M").nunique())

    return {
        "total_consolidated_rows": int(len(history_df)),
        "modeled_rows": int(len(data)),
        "min_period": f"{history_df['FECHA'].min():%Y-%m}",
        "max_period": f"{history_df['FECHA'].max():%Y-%m}",
        "baseline_from": f"{base_df['FECHA'].min():%Y-%m}",
        "baseline_to": f"{base_df['FECHA'].max():%Y-%m}",
        "baseline_rows": int(len(base_df)),
        "eval_from": f"{eval_df['FECHA'].min():%Y-%m}",
        "eval_to": f"{eval_df['FECHA'].max():%Y-%m}",
        "eval_rows": int(len(eval_df)),
        "eval_months_count": eval_months,
        "is_strictly_12_months_eval": eval_months == 12,
        # Aliases kept clear for summary widgets
        "train_from": f"{base_df['FECHA'].min():%Y-%m}",
        "train_to": f"{base_df['FECHA'].max():%Y-%m}",
        "train_rows": int(len(base_df)),
        "test_from": f"{eval_df['FECHA'].min():%Y-%m}",
        "test_to": f"{eval_df['FECHA'].max():%Y-%m}",
        "test_rows": int(len(eval_df)),
        "test_months_count": eval_months,
        "is_strictly_12_months_test": eval_months == 12,
        "active_tolls_in_last_period": int(
            (history_df[history_df["FECHA"] == history_df["FECHA"].max()][TARGET] > 0).sum()
        ),
    }


def parse_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Parse CSV bytes supporting UTF-8 or Latin-1 and semicolon (;) or comma (,) delimiters."""
    text = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None or not text.strip():
        raise DataValidationError("The uploaded file is empty or could not be decoded.")

    first_line = text.splitlines()[0]
    sep = ";" if first_line.count(";") >= first_line.count(",") else ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str)
    except Exception as exc:
        raise DataValidationError(f"Could not parse CSV format: {exc}") from exc

    df.columns = [str(c).strip().upper() for c in df.columns]
    return df


def _load_share_priors(model_dir: Path) -> tuple[dict[str, float], dict[str, float]]:
    history_path = Path(model_dir) / "history.csv"
    if not history_path.exists():
        return {}, {}
    hist = pd.read_csv(history_path, parse_dates=["FECHA"])
    pos = hist[hist[TARGET] > 0].copy()
    if "VEH_PESADOS_TOTAL" not in pos.columns or "VEH_EXTRA_PESADOS" not in pos.columns:
        return {}, {}
    pos["H_SHARE"] = (pos["VEH_PESADOS_TOTAL"] / pos[TARGET]).clip(0, 1)
    pos["E_SHARE"] = (pos["VEH_EXTRA_PESADOS"] / pos[TARGET]).clip(0, 1)
    return (
        pos.groupby("CODIGO_PEAJE")["H_SHARE"].median().to_dict(),
        pos.groupby("CODIGO_PEAJE")["E_SHARE"].median().to_dict(),
    )


def validate_and_normalize_df(
    df: pd.DataFrame, model_dir: Path = MODEL_DIR
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strictly validate schema, nulls, data types, and domain ranges for incoming toll records."""
    if df is None or df.empty:
        raise DataValidationError("No rows found in the submitted dataset.")

    df = df.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise DataValidationError(
            f"Missing required columns: {', '.join(missing)}. Required schema: {', '.join(REQUIRED_COLS)}",
            errors=[f"Missing column: {c}" for c in missing],
        )

    errors: list[str] = []
    for col in TXT_COLS:
        df[col] = df[col].astype(str).str.strip()
        bad_mask = (
            df[col].isna()
            | (df[col] == "")
            | (df[col].str.lower() == "nan")
            | (df[col].str.lower() == "none")
        )
        if bad_mask.any():
            rows_idx = (df.index[bad_mask] + 1).tolist()[:5]
            errors.append(f"Column '{col}' contains empty/null values at row(s): {rows_idx}")

    num_to_check = ["ANIO", "MES", "VEH_TOTAL"] + [
        c for c in ("VEH_LIGEROS_TOTAL", "VEH_PESADOS_TOTAL", "VEH_EXTRA_PESADOS") if c in df.columns
    ]
    for num_col in num_to_check:
        cleaned = df[num_col].astype(str).str.replace(r"\s+", "", regex=True).str.replace(",", "", regex=False)
        parsed = pd.to_numeric(cleaned, errors="coerce")
        if parsed.isna().any():
            rows_idx = (df.index[parsed.isna()] + 1).tolist()[:5]
            errors.append(f"Column '{num_col}' has non-numeric or null values at row(s): {rows_idx}")
        df[num_col] = parsed

    if errors:
        raise DataValidationError("Data validation failed on null or non-numeric fields.", errors=errors)

    bad_year = (df["ANIO"] < 2014) | (df["ANIO"] > 2035) | (df["ANIO"] % 1 != 0)
    if bad_year.any():
        rows_idx = (df.index[bad_year] + 1).tolist()[:5]
        errors.append(f"Column 'ANIO' must be an integer between 2014 and 2035 (invalid at rows {rows_idx}).")

    bad_month = (df["MES"] < 1) | (df["MES"] > 12) | (df["MES"] % 1 != 0)
    if bad_month.any():
        rows_idx = (df.index[bad_month] + 1).tolist()[:5]
        errors.append(f"Column 'MES' must be an integer between 1 and 12 (invalid at rows {rows_idx}).")

    bad_flow = df["VEH_TOTAL"] < 0
    if bad_flow.any():
        rows_idx = (df.index[bad_flow] + 1).tolist()[:5]
        errors.append(f"Column 'VEH_TOTAL' cannot be negative (invalid at rows {rows_idx}).")

    for opt_col in ("VEH_LIGEROS_TOTAL", "VEH_PESADOS_TOTAL", "VEH_EXTRA_PESADOS"):
        if opt_col in df.columns and (df[opt_col] < 0).any():
            rows_idx = (df.index[df[opt_col] < 0] + 1).tolist()[:5]
            errors.append(f"Column '{opt_col}' cannot be negative (invalid at rows {rows_idx}).")

    if errors:
        raise DataValidationError("Domain range validation failed.", errors=errors)

    # Infer light/heavy/extra-heavy split when minimal 7-column CSV is uploaded
    if "VEH_PESADOS_TOTAL" not in df.columns or "VEH_LIGEROS_TOTAL" not in df.columns or "VEH_EXTRA_PESADOS" not in df.columns:
        h_priors, e_priors = _load_share_priors(Path(model_dir))
        if "VEH_PESADOS_TOTAL" not in df.columns:
            df["VEH_PESADOS_TOTAL"] = df.apply(
                lambda r: round(float(r["VEH_TOTAL"]) * float(h_priors.get(r["CODIGO_PEAJE"], 0.38))), axis=1
            )
        if "VEH_LIGEROS_TOTAL" not in df.columns:
            df["VEH_LIGEROS_TOTAL"] = (df["VEH_TOTAL"] - df["VEH_PESADOS_TOTAL"]).clip(lower=0)
        if "VEH_EXTRA_PESADOS" not in df.columns:
            df["VEH_EXTRA_PESADOS"] = df.apply(
                lambda r: round(float(r["VEH_TOTAL"]) * float(e_priors.get(r["CODIGO_PEAJE"], 0.12))), axis=1
            )

    rows_submitted = int(len(df))
    consolidated = consolidate_raw_dataframe(df)

    periods = sorted(consolidated["FECHA"].dt.strftime("%Y-%m").unique().tolist())
    validation_report = {
        "schema_valid": True,
        "null_check_passed": True,
        "range_check_passed": True,
        "rows_submitted": rows_submitted,
        "rows_consolidated": int(len(consolidated)),
        "duplicates_merged": rows_submitted - int(len(consolidated)),
        "tolls_in_batch": int(consolidated["CODIGO_PEAJE"].nunique()),
        "periods_in_batch": periods,
        "min_flow": int(consolidated["VEH_TOTAL"].min()),
        "max_flow": int(consolidated["VEH_TOTAL"].max()),
        "total_flow_in_batch": int(consolidated["VEH_TOTAL"].sum()),
    }
    return consolidated, validation_report


def append_and_consolidate_dataset(
    new_df: pd.DataFrame, model_dir: Path = MODEL_DIR
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge validated records into history.csv without duplicates."""
    history_path = Path(model_dir) / "history.csv"
    existing = pd.read_csv(history_path, parse_dates=["FECHA"])
    before_rows = int(len(existing))
    before_max_period = f"{existing['FECHA'].max():%Y-%m}"

    combined = pd.concat([existing[HISTORY_COLUMNS], new_df[HISTORY_COLUMNS]], ignore_index=True)
    combined = (
        combined.drop_duplicates(subset=["CODIGO_PEAJE", "ANIO", "MES"], keep="last")
        .sort_values(["CODIGO_PEAJE", "FECHA"])
        .reset_index(drop=True)
    )
    combined.to_csv(history_path, index=False)

    after_rows = int(len(combined))
    after_max_period = f"{combined['FECHA'].max():%Y-%m}"
    split_info = get_split_summary(combined)

    return combined, {
        "rows_before": before_rows,
        "rows_after": after_rows,
        "net_new_rows": after_rows - before_rows,
        "previous_last_period": before_max_period,
        "current_last_period": after_max_period,
        "split": split_info,
    }


def generate_next_month_batch(
    growth_pct: float = 3.5,
    inject_anomalies: int = 0,
    model_dir: Path = MODEL_DIR,
) -> pd.DataFrame:
    """Generate a realistic next-month batch for all active tolls, optionally injecting blockade shocks."""
    history_path = Path(model_dir) / "history.csv"
    hist = pd.read_csv(history_path, parse_dates=["FECHA"])
    max_date = hist["FECHA"].max()
    next_date = max_date + pd.DateOffset(months=1)
    new_anio, new_mes = int(next_date.year), int(next_date.month)

    last_rows = hist[(hist["FECHA"] == max_date) & (hist[TARGET] > 0)].sort_values(TARGET, ascending=False).copy()
    lag12_date = next_date - pd.DateOffset(months=12)
    lag12_df = hist[hist["FECHA"] == lag12_date].set_index("CODIGO_PEAJE")

    rng = np.random.default_rng(seed=new_anio * 100 + new_mes)
    factor = 1.0 + (growth_pct / 100.0)

    records = []
    for idx, (_, row) in enumerate(last_rows.iterrows()):
        code = str(row["CODIGO_PEAJE"])
        base_row = lag12_df.loc[code] if code in lag12_df.index else row
        base_total = max(10.0, float(base_row[TARGET]))
        heavy_share = float(row.get("VEH_PESADOS_TOTAL", base_total * 0.35)) / max(float(row[TARGET]), 1.0)
        extra_share = float(row.get("VEH_EXTRA_PESADOS", base_total * 0.12)) / max(float(row[TARGET]), 1.0)

        noise = float(rng.normal(1.0, 0.015))
        if idx < int(inject_anomalies):
            # Realistic road blockade drop (-78% flow + surge in commercial proportion)
            sim_total = max(50, int(round(base_total * 0.22)))
            heavy_share = min(0.95, heavy_share + 0.18)
        else:
            sim_total = max(10, int(round(base_total * factor * noise)))

        sim_heavy = int(round(sim_total * heavy_share))
        sim_light = max(0, sim_total - sim_heavy)
        sim_extra = int(round(sim_total * min(extra_share, heavy_share)))

        records.append({
            "CODIGO_PEAJE": code,
            "NOMBRE_PEAJE": str(row["NOMBRE_PEAJE"]),
            "DEPARTAMENTO": str(row["DEPARTAMENTO"]),
            "ADMINIST": str(row["ADMINIST"]),
            "ANIO": new_anio,
            "MES": new_mes,
            "VEH_LIGEROS_TOTAL": sim_light,
            "VEH_PESADOS_TOTAL": sim_heavy,
            "VEH_EXTRA_PESADOS": sim_extra,
            "VEH_TOTAL": sim_total,
        })
    return pd.DataFrame(records)


def generate_csv_template(model_dir: Path = MODEL_DIR, max_rows: int = 73) -> str:
    """Create a downloadable CSV template pre-filled with the next month for active tolls."""
    df = generate_next_month_batch(growth_pct=3.0, inject_anomalies=0, model_dir=model_dir).head(max_rows)
    buf = io.StringIO()
    df[TEMPLATE_COLS].to_csv(buf, index=False)
    return buf.getvalue()


def retrain_and_promote(model_dir: Path = MODEL_DIR) -> dict[str, Any]:
    """Retrain the unsupervised bundle on `history.csv`, enforce Quality Gate, and promote artifacts."""
    model_dir = Path(model_dir)
    history_path = model_dir / "history.csv"
    metadata_path = model_dir / "metadata.json"

    prev_meta = {}
    if metadata_path.exists():
        prev_meta = json.loads(metadata_path.read_text(encoding="utf-8"))

    try:
        new_meta = train_unsupervised_models(model_dir=model_dir, from_raw=False, verbose=False)
    except QualityGateError as exc:
        raise DataValidationError(str(exc), errors=[str(exc)]) from exc

    df = pd.read_csv(history_path, parse_dates=["FECHA"])
    split_summary = get_split_summary(df)

    prev_metrics = {
        **prev_meta.get("clustering", {}).get("metrics", {}),
        **prev_meta.get("anomaly", {}).get("metrics", {}),
    }
    new_metrics = {
        **new_meta.get("clustering", {}).get("metrics", {}),
        **new_meta.get("anomaly", {}).get("metrics", {}),
    }

    return {
        "quality_gate_passed": True,
        "previous_metrics": prev_metrics,
        "previous_last_period": prev_meta.get("last_period"),
        "new_metrics": new_metrics,
        "best_params": new_meta.get("best_params", {}),
        "trained_at": new_meta["trained_at"],
        "last_period": new_meta["last_period"],
        "split": split_summary,
    }


def reset_dataset_to_period(max_period_str: str = "2026-03", model_dir: Path = MODEL_DIR) -> dict[str, Any]:
    """Reset `history.csv` up to `max_period_str` (e.g. '2026-03') and retrain the unsupervised bundle."""
    model_dir = Path(model_dir)
    history_path = model_dir / "history.csv"
    df = pd.read_csv(history_path, parse_dates=["FECHA"])
    cutoff = pd.Timestamp(f"{max_period_str}-01")
    filtered = df[df["FECHA"] <= cutoff].sort_values(["CODIGO_PEAJE", "FECHA"]).reset_index(drop=True)
    if len(filtered) < 1000:
        raise DataValidationError(f"Cannot reset to {max_period_str}: insufficient historical rows.")
    filtered.to_csv(history_path, index=False)
    retrain_info = retrain_and_promote(model_dir=model_dir)
    return {
        "reset_to": max_period_str,
        "rows_remaining": int(len(filtered)),
        "retrain": retrain_info,
    }
