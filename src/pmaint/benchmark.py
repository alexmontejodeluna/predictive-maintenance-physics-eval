"""Pure-NumPy physics-interaction predictive maintenance benchmark and cross-sensor health monitor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .data import FAILURE_MODES, SENSOR_COLUMNS


@dataclass(frozen=True)
class IRLSModel:
    weights: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        xs = np.column_stack([np.ones(len(x)), (x - self.mean) / self.std])
        return 1.0 / (1.0 + np.exp(-np.clip(xs @ self.weights, -30.0, 30.0)))


def raw_sensor_features(df: pd.DataFrame) -> np.ndarray:
    """Isolated sensor readings only (no cross-sensor interactions)."""
    return np.column_stack([
        (df["Type"] == "L").to_numpy(float),
        (df["Type"] == "M").to_numpy(float),
        df["Air temperature [K]"].to_numpy(float),
        df["Process temperature [K]"].to_numpy(float),
        df["Rotational speed [rpm]"].to_numpy(float),
        df["Torque [Nm]"].to_numpy(float),
        df["Tool wear [min]"].to_numpy(float),
    ])


def physics_interaction_features(df: pd.DataFrame) -> np.ndarray:
    """Sensor readings augmented with physical cross-sensor quantities (ΔT, Power=τ·ω, Overstrain=wear·τ)."""
    air = df["Air temperature [K]"].to_numpy(float)
    proc = df["Process temperature [K]"].to_numpy(float)
    rpm = df["Rotational speed [rpm]"].to_numpy(float)
    trq = df["Torque [Nm]"].to_numpy(float)
    wear = df["Tool wear [min]"].to_numpy(float)
    is_l = (df["Type"] == "L").to_numpy(float)
    is_m = (df["Type"] == "M").to_numpy(float)
    is_h = (df["Type"] == "H").to_numpy(float)

    temp_diff = proc - air
    omega = rpm * (2.0 * np.pi / 60.0)
    power_w = trq * omega
    overstrain = wear * trq
    power_dev_sq = ((power_w - 6000.0) / 1000.0) ** 2
    low_dt_x_low_rpm = np.maximum(10.0 - temp_diff, 0.0) * np.maximum(1500.0 - rpm, 0.0) / 1000.0

    return np.column_stack([
        is_l,
        is_m,
        air,
        proc,
        rpm,
        trq,
        wear,
        temp_diff,
        power_w,
        power_dev_sq,
        overstrain,
        overstrain * is_l,
        overstrain * is_m,
        overstrain * is_h,
        wear ** 2,
        np.maximum(wear - 180.0, 0.0),
        temp_diff * rpm / 1000.0,
        low_dt_x_low_rpm,
        np.maximum(power_w - 8500.0, 0.0),
        np.maximum(4000.0 - power_w, 0.0),
    ])


def fit_irls_logreg(x: np.ndarray, y: np.ndarray, l2: float = 1.0, max_iter: int = 35) -> IRLSModel:
    mu = x.mean(axis=0)
    sd = np.where(x.std(axis=0) > 1e-8, x.std(axis=0), 1.0)
    xs = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    w = np.zeros(xs.shape[1], dtype=float)
    reg = np.eye(xs.shape[1]) * l2
    reg[0, 0] = 0.0
    for _ in range(max_iter):
        z = np.clip(xs @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        wt = np.maximum(p * (1.0 - p), 1e-6)
        grad = xs.T @ (p - y) + reg @ w
        hess = (xs.T * wt) @ xs + reg
        step = np.linalg.solve(hess, grad)
        w -= step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return IRLSModel(weights=w, mean=mu, std=sd)


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    ys = y_true[order]
    n1 = int(ys.sum())
    n0 = len(ys) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = np.arange(1, len(ys) + 1, dtype=float)
    _, idx, counts = np.unique(y_score[order], return_index=True, return_counts=True)
    for st, cnt in zip(idx, counts):
        if cnt > 1:
            ranks[st : st + cnt] = ranks[st : st + cnt].mean()
    return float((ranks[ys == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pr_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    ys = y_true[order]
    n1 = int(ys.sum())
    if n1 == 0:
        return 0.0
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1, dtype=float)
    return float((prec * ys).sum() / n1)


def per_row_maintenance_cost(
    alerts: np.ndarray,
    y_true: np.ndarray,
    breakdown_eur: float = 2500.0,
    inspection_eur: float = 180.0,
) -> np.ndarray:
    """Cost per machine cycle: €180 per triggered planned inspection, €2,500 per missed breakdown (FN)."""
    return np.where(alerts, inspection_eur, np.where(y_true == 1, breakdown_eur, 0.0))


def evaluate_policy(
    policy_id: str,
    label: str,
    alerts: np.ndarray,
    te: pd.DataFrame,
    breakdown_eur: float = 2500.0,
    inspection_eur: float = 180.0,
) -> dict[str, Any]:
    y = te["Machine failure"].to_numpy(int)
    tp = int(np.sum(alerts & (y == 1)))
    fp = int(np.sum(alerts & (y == 0)))
    fn = int(np.sum((~alerts) & (y == 1)))
    n_alerts = tp + fp
    prec = tp / n_alerts if n_alerts > 0 else 0.0
    rec = tp / max(int(y.sum()), 1)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    costs = per_row_maintenance_cost(alerts, y, breakdown_eur=breakdown_eur, inspection_eur=inspection_eur)

    mode_recall: dict[str, dict[str, Any]] = {}
    for m in FAILURE_MODES:
        mask = (te[m].to_numpy(int) == 1) & (y == 1)
        tot = int(mask.sum())
        caught = int(np.sum(alerts & mask))
        mode_recall[m] = {
            "caught": caught,
            "total": tot,
            "recall": round(caught / tot, 4) if tot > 0 else None,
        }

    return {
        "id": policy_id,
        "label": label,
        "alerts": n_alerts,
        "alert_rate": round(n_alerts / len(y), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "total_cost_eur": round(float(costs.sum()), 2),
        "cost_per_cycle_eur": round(float(costs.mean()), 2),
        "mode_recall": mode_recall,
    }


def sensor_health_check(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> dict[str, Any]:
    """Compare single-sensor mean shifts vs cross-sensor physical residual shifts (ΔT, Power, Overstrain)."""
    single: dict[str, float] = {}
    for col in SENSOR_COLUMNS:
        r = ref_df[col].to_numpy(float)
        c = cur_df[col].to_numpy(float)
        sd = float(r.std()) or 1.0
        single[col] = round(float((c.mean() - r.mean()) / sd), 4)

    def _phys(f: pd.DataFrame) -> dict[str, np.ndarray]:
        dt = f["Process temperature [K]"].to_numpy(float) - f["Air temperature [K]"].to_numpy(float)
        pw = f["Torque [Nm]"].to_numpy(float) * f["Rotational speed [rpm]"].to_numpy(float) * (2.0 * np.pi / 60.0)
        ov = f["Tool wear [min]"].to_numpy(float) * f["Torque [Nm]"].to_numpy(float)
        return {"temp_diff_K": dt, "mech_power_W": pw, "overstrain_min_Nm": ov}

    pr, pc = _phys(ref_df), _phys(cur_df)
    cross: dict[str, float] = {}
    for k in pr:
        sd = float(pr[k].std()) or 1.0
        cross[k] = round(float((pc[k].mean() - pr[k].mean()) / sd), 4)

    max_single = max(abs(v) for v in single.values())
    max_cross = max(abs(v) for v in cross.values())
    verdict = "SENSOR_DRIFT_ALERT" if (max_cross >= 1.0 or max_single >= 1.5) else "OK"
    return {
        "verdict": verdict,
        "max_abs_single_sensor_z": round(max_single, 4),
        "max_abs_cross_sensor_z": round(max_cross, 4),
        "single_sensor_z": single,
        "cross_sensor_physical_z": cross,
    }


def paired_bootstrap_cost_delta(cost_a: np.ndarray, cost_b: np.ndarray, n_resamples: int = 1000, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    diff = cost_a - cost_b
    n = len(diff)
    boots = np.array([float(diff[rng.integers(0, n, size=n)].sum()) for _ in range(n_resamples)])
    return {
        "total_cost_delta_eur": round(float(diff.sum()), 2),
        "ci95_eur": [round(float(np.quantile(boots, 0.025)), 2), round(float(np.quantile(boots, 0.975)), 2)],
        "p_value_a_beats_b": round(float(np.mean(boots >= 0.0)), 4),
        "n_resamples": n_resamples,
    }


def run_full_benchmark(df: pd.DataFrame) -> dict[str, Any]:
    """Run stratified failure-mode benchmark, chronological shift check, cost sensitivity, and thermocouple bias test."""
    # Document real dataset label anomalies in UCI AI4I 2020
    any_mode = df[list(FAILURE_MODES)].sum(axis=1) > 0
    unexplained_failures = int(((df["Machine failure"] == 1) & (~any_mode)).sum())
    rnf_without_failure = int(((df["RNF"] == 1) & (df["Machine failure"] == 0)).sum())

    # 1. Stratified 70/30 split (seed 0) so all failure modes appear in holdout
    rng = np.random.default_rng(0)
    y_all = df["Machine failure"].to_numpy(int)
    i0 = rng.permutation(np.where(y_all == 0)[0])
    i1 = rng.permutation(np.where(y_all == 1)[0])
    tr_idx = np.concatenate([i0[: int(0.70 * len(i0))], i1[: int(0.70 * len(i1))]])
    te_idx = np.concatenate([i0[int(0.70 * len(i0)) :], i1[int(0.70 * len(i1)) :]])
    tr = df.iloc[tr_idx].reset_index(drop=True)
    te = df.iloc[te_idx].reset_index(drop=True)

    y_tr = tr["Machine failure"].to_numpy(int)
    y_te = te["Machine failure"].to_numpy(int)

    m_raw = fit_irls_logreg(raw_sensor_features(tr), y_tr, l2=1.0)
    p_raw = m_raw.predict_proba(raw_sensor_features(te))

    m_phys = fit_irls_logreg(physics_interaction_features(tr), y_tr, l2=1.0)
    p_phys = m_phys.predict_proba(physics_interaction_features(te))

    # Single-sensor SCADA 1.5% / 98.5% rules fitted strictly on train
    scada_alerts = np.zeros(len(te), dtype=bool)
    for col in SENSOR_COLUMNS:
        lo, hi = float(np.quantile(tr[col], 0.015)), float(np.quantile(tr[col], 0.985))
        scada_alerts |= (te[col].to_numpy(float) <= lo) | (te[col].to_numpy(float) >= hi)

    # Cost-optimal break-even threshold p* = C_inspect / C_breakdown = 180 / 2500 = 0.072
    p_star = 180.0 / 2500.0
    # Hybrid: Physics ML (cost threshold) OR scheduled preventive tool swap at wear >= 220 min
    hybrid_wear_alerts = (p_phys >= p_star) | (te["Tool wear [min]"].to_numpy(float) >= 220.0)

    policy_alerts = [
        ("reactive_only", "Reactive only (no alerts)", np.zeros(len(te), dtype=bool)),
        ("scada_single_sensor", "Single-sensor SCADA (1.5%/98.5%)", scada_alerts),
        ("raw_ml_050", "Raw sensors ML (default p ≥ 0.50)", p_raw >= 0.50),
        ("raw_ml_cost", "Raw sensors ML (cost p ≥ 0.072)", p_raw >= p_star),
        ("physics_ml_050", "Physics-cross ML (default p ≥ 0.50)", p_phys >= 0.50),
        ("physics_ml_cost", "Physics-cross ML (cost p ≥ 0.072)", p_phys >= p_star),
        ("hybrid_physics_wear220", "Hybrid: Physics ML + wear ≥ 220 min", hybrid_wear_alerts),
    ]
    strat_results = [evaluate_policy(pid, lbl, al, te) for pid, lbl, al in policy_alerts]

    # Paired bootstrap CIs
    c_phys = per_row_maintenance_cost(p_phys >= p_star, y_te)
    c_raw = per_row_maintenance_cost(p_raw >= p_star, y_te)
    c_scada = per_row_maintenance_cost(scada_alerts, y_te)
    c_hyb = per_row_maintenance_cost(hybrid_wear_alerts, y_te)
    paired_boot = {
        "physics_cost_vs_raw_cost": paired_bootstrap_cost_delta(c_phys, c_raw, seed=0),
        "physics_cost_vs_scada": paired_bootstrap_cost_delta(c_phys, c_scada, seed=1),
        "hybrid_vs_physics_cost": paired_bootstrap_cost_delta(c_hyb, c_phys, seed=2),
    }

    # Cost sensitivity across breakdown / inspection ratios
    cost_sensitivity: list[dict[str, Any]] = []
    for brk, ins, name in [
        (1000.0, 180.0, "Lower breakdown (€1,000 / €180 inspect)"),
        (2500.0, 180.0, "Baseline (€2,500 / €180 inspect)"),
        (5000.0, 180.0, "High downtime (€5,000 / €180 inspect)"),
        (2500.0, 400.0, "Expensive inspection (€2,500 / €400 inspect)"),
    ]:
        t_opt = ins / brk
        cost_sensitivity.append({
            "scenario": name,
            "breakdown_eur": brk,
            "inspection_eur": ins,
            "threshold_p_star": round(t_opt, 4),
            "scada_eur": round(float(per_row_maintenance_cost(scada_alerts, y_te, brk, ins).sum()), 2),
            "raw_ml_cost_eur": round(float(per_row_maintenance_cost(p_raw >= t_opt, y_te, brk, ins).sum()), 2),
            "physics_ml_cost_eur": round(float(per_row_maintenance_cost(p_phys >= t_opt, y_te, brk, ins).sum()), 2),
        })

    # 2. Chronological UDI split (first 7,000 train -> last 3,000 test; exposes zero-HDF seasonal temperature shift)
    tr_c, te_c = df.iloc[:7000].reset_index(drop=True), df.iloc[7000:].reset_index(drop=True)
    yc_tr, yc_te = tr_c["Machine failure"].to_numpy(int), te_c["Machine failure"].to_numpy(int)
    mc_raw = fit_irls_logreg(raw_sensor_features(tr_c), yc_tr, l2=1.0)
    mc_phys = fit_irls_logreg(physics_interaction_features(tr_c), yc_tr, l2=1.0)
    pc_raw = mc_raw.predict_proba(raw_sensor_features(te_c))
    pc_phys = mc_phys.predict_proba(physics_interaction_features(te_c))
    chron_check = {
        "train_udi_range": "1..7000",
        "test_udi_range": "7001..10000",
        "test_failures": int(yc_te.sum()),
        "test_hdf_count": int(((te_c["HDF"] == 1) & (te_c["Machine failure"] == 1)).sum()),
        "raw_pr_auc": round(pr_auc_np(yc_te, pc_raw), 4),
        "physics_pr_auc": round(pr_auc_np(yc_te, pc_phys), 4),
        "raw_cost_eur": round(float(per_row_maintenance_cost(pc_raw >= p_star, yc_te).sum()), 2),
        "physics_cost_eur": round(float(per_row_maintenance_cost(pc_phys >= p_star, yc_te).sum()), 2),
    }

    # 3. Synthetic thermocouple calibration-drift stress test (+1.5 K offset on Air temperature)
    te_bias = te.copy()
    te_bias["Air temperature [K]"] = te_bias["Air temperature [K]"] + 1.5
    p_bias = m_phys.predict_proba(physics_interaction_features(te_bias))
    bias_eval = evaluate_policy("physics_under_1_5k_bias", "Physics ML under +1.5 K Air thermocouple bias", p_bias >= p_star, te)
    clean_health = sensor_health_check(tr, te)
    bias_health = sensor_health_check(tr, te_bias)

    return {
        "dataset": {
            "name": "UCI AI4I 2020 Predictive Maintenance Dataset",
            "doi": "10.24432/C5HS5C",
            "licence": "CC BY 4.0",
            "provenance": "Public synthetic industrial milling benchmark (Matzka, 2020) — explicitly synthetic",
            "total_rows": int(len(df)),
            "failure_rate": round(float(y_all.mean()), 4),
            "label_integrity_findings": {
                "machine_failure_without_mode_flag": unexplained_failures,
                "rnf_flag_with_machine_failure_zero": rnf_without_failure,
            },
            "stratified_split": {"train": int(len(tr)), "test": int(len(te)), "test_failures": int(y_te.sum())},
            "unit_economics": {"unplanned_breakdown_eur": 2500.0, "planned_inspection_eur": 180.0, "p_star": p_star},
        },
        "ranking_metrics": {
            "raw_additive_ml": {"roc_auc": round(roc_auc_np(y_te, p_raw), 4), "pr_auc": round(pr_auc_np(y_te, p_raw), 4)},
            "physics_cross_ml": {"roc_auc": round(roc_auc_np(y_te, p_phys), 4), "pr_auc": round(pr_auc_np(y_te, p_phys), 4)},
        },
        "stratified_policies": strat_results,
        "paired_bootstrap": paired_boot,
        "cost_sensitivity": cost_sensitivity,
        "chronological_udi_split": chron_check,
        "thermocouple_drift_stress_test": {
            "provenance": "Synthetic +1.5 K offset applied to held-out Air temperature sensor readings",
            "clean_sensor_health": clean_health,
            "biased_sensor_health": bias_health,
            "biased_model_eval": bias_eval,
        },
    }
