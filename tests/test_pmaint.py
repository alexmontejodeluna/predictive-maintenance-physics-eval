"""Unit, leakage-guard, sensor-drift CLI, and exact reproducibility tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pmaint.benchmark import (
    physics_interaction_features,
    raw_sensor_features,
    run_full_benchmark,
    sensor_health_check,
)
from pmaint.cli import main as cli_main
from pmaint.data import FAILURE_MODES, csv_path_in, load_ai4i

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = REPO_ROOT / "results" / "metrics.json"


def _dataset_present() -> bool:
    p = csv_path_in(REPO_ROOT / "data")
    alt = REPO_ROOT / "data" / "raw" / "ai4i2020.csv"
    return p.exists() or alt.exists()


def test_feature_builders_never_read_failure_mode_leakage_columns() -> None:
    df = pd.DataFrame({
        "Type": ["L", "M", "H"],
        "Air temperature [K]": [298.0, 300.0, 302.0],
        "Process temperature [K]": [308.5, 310.0, 311.0],
        "Rotational speed [rpm]": [1500, 1350, 1600],
        "Torque [Nm]": [40.0, 55.0, 35.0],
        "Tool wear [min]": [100, 210, 50],
    })
    # Must succeed even when failure mode labels (TWF..RNF) are absent from production payload!
    assert all(m not in df.columns for m in FAILURE_MODES)
    x_raw = raw_sensor_features(df)
    x_phys = physics_interaction_features(df)
    assert x_raw.shape == (3, 7)
    assert x_phys.shape == (3, 20)
    assert np.isfinite(x_phys).all()


def test_cross_sensor_health_check_amplifies_thermocouple_bias() -> None:
    rng = np.random.default_rng(0)
    n = 1000
    air = rng.normal(300.0, 2.0, size=n)
    proc = air + rng.normal(10.0, 0.8, size=n)
    ref = pd.DataFrame({
        "Air temperature [K]": air,
        "Process temperature [K]": proc,
        "Rotational speed [rpm]": rng.normal(1500, 150, size=n),
        "Torque [Nm]": rng.normal(40, 8, size=n),
        "Tool wear [min]": rng.uniform(0, 220, size=n),
    })
    cur = ref.copy()
    cur["Air temperature [K]"] = cur["Air temperature [K]"] + 1.5
    rep = sensor_health_check(ref, cur)
    assert rep["verdict"] == "SENSOR_DRIFT_ALERT"
    assert rep["max_abs_cross_sensor_z"] > rep["max_abs_single_sensor_z"]


def test_cli_check_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(4)
    n = 400
    air = rng.normal(300.0, 2.0, size=n)
    base = pd.DataFrame({
        "Air temperature [K]": air,
        "Process temperature [K]": air + rng.normal(10.0, 0.7, size=n),
        "Rotational speed [rpm]": rng.normal(1500, 120, size=n),
        "Torque [Nm]": rng.normal(40, 7, size=n),
        "Tool wear [min]": rng.uniform(0, 200, size=n),
    })
    shifted = base.copy()
    shifted["Air temperature [K]"] = shifted["Air temperature [K]"] + 2.0

    p_ref = tmp_path / "ref.csv"
    p_ok = tmp_path / "ok.csv"
    p_bad = tmp_path / "bad.csv"
    base.to_csv(p_ref, index=False)
    base.to_csv(p_ok, index=False)
    shifted.to_csv(p_bad, index=False)

    assert cli_main(["check", str(p_ref), str(p_ok), "--json"]) == 0
    _ = capsys.readouterr()
    assert cli_main(["check", str(p_ref), str(p_bad), "--json"]) == 2


@pytest.mark.skipif(not _dataset_present(), reason="UCI AI4I 2020 dataset not downloaded")
def test_exact_reproducibility_against_committed_metrics() -> None:
    assert RESULTS_JSON.exists(), "results/metrics.json must be committed"
    committed = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    df = load_ai4i(csv_path_in(REPO_ROOT / "data"))
    assert len(df) == 10_000

    recomputed = run_full_benchmark(df)
    assert recomputed["stratified_policies"] == committed["stratified_policies"]
    assert recomputed["ranking_metrics"] == committed["ranking_metrics"]

    pols = {p["id"]: p for p in recomputed["stratified_policies"]}
    assert recomputed["ranking_metrics"]["physics_cross_ml"]["pr_auc"] > recomputed["ranking_metrics"]["raw_additive_ml"]["pr_auc"] + 0.20
    assert pols["physics_ml_cost"]["total_cost_eur"] < pols["raw_ml_cost"]["total_cost_eur"]
    assert pols["physics_ml_cost"]["total_cost_eur"] < pols["scada_single_sensor"]["total_cost_eur"]
