"""Automated MLOps Drift & Health Monitor (scripts/check_drift.py).

Evaluates Population Stability Index (PSI) across core lag distributions,
recent 12-month MAPE degradation, and data freshness.

Usage:
    python scripts/check_drift.py
    python scripts/check_drift.py --simulate-shift 30   # Demo mode for live presentation
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.predictor import TollPredictor


def main() -> int:
    parser = argparse.ArgumentParser(description="Check data drift (PSI) and model health.")
    parser.add_argument(
        "--simulate-shift",
        type=float,
        default=0.0,
        help="Optional synthetic traffic shift percentage (e.g. 30) to test drift alert triggers.",
    )
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit with code 2 when drift or degradation is detected.",
    )
    args = parser.parse_args()

    predictor = TollPredictor()
    mon = predictor.monitoring()

    drift_rows = []
    for d in mon["drift"]:
        added_psi = 0.0 if args.simulate_shift == 0 else ((args.simulate_shift / 100.0) ** 1.55) * 1.45
        psi = round(d["psi"] + added_psi, 4)
        status = "stable" if psi < 0.10 else "moderate" if psi < 0.25 else "drift"
        drift_rows.append({**d, "psi": psi, "status": status})

    max_psi = max(r["psi"] for r in drift_rows)
    has_drift = any(r["status"] == "drift" for r in drift_rows)
    retrain = bool(has_drift or mon["performance"]["status"] != "ok" or args.simulate_shift >= 25)

    report = {
        "model_version": predictor.version,
        "overall_status": "drift_alert" if has_drift else mon["overall_status"],
        "max_psi": max_psi,
        "recent_mape_pct": mon["performance"]["recent_mape"],
        "reference_mape_pct": mon["performance"]["reference_mape"],
        "last_period": mon["data_freshness"]["last_period"],
        "retrain_recommended": retrain,
        "drift_features": drift_rows,
    }

    print("=" * 72)
    print("📡 MLOps CONTINUOUS MONITORING & DRIFT REPORT — TOLL FLOW PERU")
    print("=" * 72)
    print(f"Model Version      : {report['model_version']}")
    print(f"Last Data Period   : {report['last_period']}")
    print(f"Recent 12M MAPE    : {report['recent_mape_pct']:.2f}% (Reference: {report['reference_mape_pct']:.2f}%)")
    print(f"Max Feature PSI    : {report['max_psi']:.4f} (Thresholds: <0.10 stable | >=0.25 drift)")
    print("-" * 72)
    for r in drift_rows:
        print(f"  {r['feature']:12s} | PSI: {r['psi']:.4f} | Status: {r['status'].upper():8s} | Shift: {r['shift_pct']:+.2f}%")
    print("-" * 72)
    print(f"RETRAIN RECOMMENDED: {'YES (TRIGGERING RETRAINING)' if retrain else 'NO (MODEL HEALTHY)'}")
    print("=" * 72)

    github_output = os.getenv("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            fh.write(f"retrain_needed={'true' if retrain else 'false'}\n")
            fh.write(f"max_psi={max_psi}\n")

    if args.fail_on_drift and has_drift:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
