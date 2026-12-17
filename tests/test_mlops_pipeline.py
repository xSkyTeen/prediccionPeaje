"""Functional CI & MLOps maintenance pipeline tests (tests/test_mlops_pipeline.py).

Verifies end-to-end automated maintenance in isolated `tmp_path` directories
(without mutating production `artifacts/`):
1. CSV template generation -> validation -> dataset append -> live unsupervised retraining + Quality Gate.
2. Injected road-blockade shock batch -> retraining -> Isolation Forest flags affected tolls as anomalies.
3. Drift detection CLI (`scripts/check_drift.py`) triggers exit code 2 when synthetic drift is simulated.
4. Dataset rollback restores baseline cutoff cleanly.
"""
import shutil
import subprocess
import sys
from pathlib import Path

from api.data_manager import (
    append_and_consolidate_dataset,
    generate_csv_template,
    generate_next_month_batch,
    parse_csv_bytes,
    reset_dataset_to_period,
    retrain_and_promote,
    validate_and_normalize_df,
)
from api.unsupervised import UnsupervisedTollEngine

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"


def _copy_artifacts(tmp_path: Path) -> Path:
    dest = tmp_path / "artifacts"
    shutil.copytree(ARTIFACTS_DIR, dest)
    return dest


def test_csv_append_and_unsupervised_retrain_quality_gate(tmp_path):
    mdir = _copy_artifacts(tmp_path)
    csv_text = generate_csv_template(model_dir=mdir)
    raw_df = parse_csv_bytes(csv_text.encode("utf-8"))
    clean_df, val_report = validate_and_normalize_df(raw_df, model_dir=mdir)
    assert val_report["schema_valid"] is True
    assert val_report["rows_consolidated"] == 73

    _, append_report = append_and_consolidate_dataset(clean_df, model_dir=mdir)
    assert append_report["current_last_period"] == "2026-04"
    assert append_report["split"]["eval_from"] == "2025-05"
    assert append_report["split"]["eval_to"] == "2026-04"
    assert append_report["split"]["is_strictly_12_months_eval"] is True

    ret = retrain_and_promote(model_dir=mdir)
    assert ret["quality_gate_passed"] is True
    assert ret["last_period"] == "2026-04-01"
    assert ret["new_metrics"]["silhouette_score"] >= 0.30


def test_injected_blockade_anomalies_detected_after_ingestion(tmp_path):
    mdir = _copy_artifacts(tmp_path)
    batch = generate_next_month_batch(growth_pct=2.0, inject_anomalies=3, model_dir=mdir)
    shocked_names = batch.iloc[:3]["NOMBRE_PEAJE"].tolist()

    clean_df, _ = validate_and_normalize_df(batch, model_dir=mdir)
    append_and_consolidate_dataset(clean_df, model_dir=mdir)
    retrain_and_promote(model_dir=mdir)

    eng = UnsupervisedTollEngine(model_dir=mdir)
    assert f"{eng.last_period:%Y-%m}" == "2026-04"
    flagged = [eng.analyze(name, 2026, 4)["is_anomaly"] for name in shocked_names]
    assert all(flagged), f"Expected all 3 shocked tolls {shocked_names} to be flagged, got {flagged}"


def test_drift_cli_trigger_and_exit_code():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_drift.py"), "--simulate-shift", "35", "--fail-on-drift"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "RETRAIN RECOMMENDED: YES" in proc.stdout


def test_dataset_reset_restores_baseline(tmp_path):
    mdir = _copy_artifacts(tmp_path)
    batch = generate_next_month_batch(model_dir=mdir)
    clean_df, _ = validate_and_normalize_df(batch, model_dir=mdir)
    append_and_consolidate_dataset(clean_df, model_dir=mdir)

    res = reset_dataset_to_period("2026-03", model_dir=mdir)
    assert res["reset_to"] == "2026-03"
    assert res["retrain"]["last_period"] == "2026-03-01"
