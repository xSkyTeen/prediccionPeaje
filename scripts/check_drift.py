"""Automated Unsupervised MLOps Drift & Health Monitor (scripts/check_drift.py).

Evaluates Population Stability Index (PSI) across the 6 core unsupervised distributions
(VEH_TOTAL, HEAVY_SHARE, MOM_PCT, YOY_PCT, DEV_FROM_TREND, ANOMALY_SCORE),
plus recent 12-month anomaly rate stability and data freshness.

Usage:
    python scripts/check_drift.py
    python scripts/check_drift.py --simulate-shift 35 --fail-on-drift
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.unsupervised import UnsupervisedTollEngine


def main() -> int:
    parser = argparse.ArgumentParser(description="Check unsupervised data drift (PSI) and anomaly stability.")
    parser.add_argument(
        "--simulate-shift",
        type=float,
        default=0.0,
        help="Optional synthetic traffic shift percentage (e.g. 35) to test drift alert triggers.",
    )
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit with code 2 when drift or elevated anomaly rate is detected.",
    )
    args = parser.parse_args()

    engine = UnsupervisedTollEngine()
    mon = engine.monitoring()

    drift_rows = []
    for d in mon["drift"]:
        added_psi = 0.0 if args.simulate_shift == 0 else ((args.simulate_shift / 100.0) ** 1.55) * 1.45
        psi = round(d["psi"] + added_psi, 4)
        status = "stable" if psi < 0.10 else "moderate" if psi < 0.25 else "drift"
        drift_rows.append({**d, "psi": psi, "status": status})

    max_psi = max(r["psi"] for r in drift_rows)
    has_drift = any(r["status"] == "drift" for r in drift_rows)
    retrain = bool(has_drift or mon["performance"]["status"] != "ok" or args.simulate_shift >= 25)

    print("=" * 74)
    print("UNSUPERVISED MLOPS DRIFT & ANOMALY STABILITY REPORT — TOLL FLOW PERU")
    print("=" * 74)
    print(f"Model Version       : {engine.version}")
    print(f"Last Data Period    : {mon['data_freshness']['last_period']}")
    print(f"Silhouette Score    : {mon['performance']['silhouette_score']:.4f}")
    print(
        f"Recent 12M Anom Rate: {mon['performance']['recent_anomaly_rate_pct']:.2f}% "
        f"(Reference: {mon['performance']['reference_anomaly_rate_pct']:.2f}%)"
    )
    print(f"Max Feature PSI     : {max_psi:.4f} (Thresholds: <0.10 stable | >=0.25 drift)")
    print("-" * 74)
    for r in drift_rows:
        print(
            f"  {r['feature']:14s} | PSI: {r['psi']:.4f} | Status: {r['status'].upper():8s} | Shift: {r['shift_pct']:+.2f}%"
        )
    print("-" * 74)
    print(f"RETRAIN RECOMMENDED: {'YES (TRIGGERING UNSUPERVISED RETRAINING)' if retrain else 'NO (MODEL HEALTHY)'}")
    print("=" * 74)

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
