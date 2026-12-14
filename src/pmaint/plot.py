"""Generate clean 2-panel predictive maintenance cost & failure-mode slice chart."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_overview_plot(metrics_path: Path, output_path: Path) -> Path:
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    pols = {p["id"]: p for p in m["stratified_policies"]}

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.6, 6.7), gridspec_kw={"width_ratios": [1.08, 1.04]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    # ---- Panel A: Total factory cost (k EUR) on 3,000 holdout milling cycles ----
    order = [
        ("reactive_only", "Reactive only\n(no alerts)", "#94A3B8"),
        ("scada_single_sensor", "Single-sensor SCADA\n(1.5% / 98.5% rules)", "#DC2626"),
        ("raw_ml_050", "Raw additive ML\n(default p ≥ 0.50)", "#F59E0B"),
        ("raw_ml_cost", "Raw additive ML\n(cost p ≥ 0.072)", "#D97706"),
        ("physics_ml_050", "Physics-cross ML\n(default p ≥ 0.50)", "#3B82F6"),
        ("physics_ml_cost", "Physics-cross ML\n(cost p ≥ 0.072)", "#0F766E"),
        ("hybrid_physics_wear220", "Hybrid: Physics ML\n+ wear ≥ 220 min", "#047857"),
    ]
    y = np.arange(len(order))
    costs = [pols[pid]["total_cost_eur"] / 1000.0 for pid, _, _ in order]
    colors = [c for _, _, c in order]

    bars = ax1.barh(y, costs, height=0.58, color=colors, zorder=3)
    ax1.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _ in order], fontsize=8.9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(costs) * 1.56)
    ax1.set_xlabel("Total maintenance cost on 3,001 cycles (k EUR: €2,500 FN, €180 inspect)", fontsize=9.2)
    ax1.set_title("A. Factory maintenance cost & failure recall (3,001 cycles)", fontsize=10.9, fontweight="bold", pad=30)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, (pid, _, _) in zip(bars, order):
        p = pols[pid]
        txt = f"€{p['total_cost_eur']:,.0f}  (rec {p['recall']*100:.1f}%, {p['alerts']} alerts)"
        ax1.text(
            bar.get_width() + 4.5,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if pid in ("physics_ml_cost", "hybrid_physics_wear220") else "normal",
            color="#0F172A",
        )

    # ---- Panel B: Recall by physical failure mode (TWF, HDF, PWF, OSF) ----
    modes = ["HDF", "PWF", "OSF", "TWF"]
    mode_labels = [
        f"HDF\nHeat dissip.\n(n={pols['physics_ml_cost']['mode_recall']['HDF']['total']})",
        f"PWF\nPower\n(n={pols['physics_ml_cost']['mode_recall']['PWF']['total']})",
        f"OSF\nOverstrain\n(n={pols['physics_ml_cost']['mode_recall']['OSF']['total']})",
        f"TWF\nTool wear\n(n={pols['physics_ml_cost']['mode_recall']['TWF']['total']})",
    ]
    x = np.arange(len(modes))
    w = 0.25
    r_scada = [pols["scada_single_sensor"]["mode_recall"][k]["recall"] * 100.0 for k in modes]
    r_raw = [pols["raw_ml_cost"]["mode_recall"][k]["recall"] * 100.0 for k in modes]
    r_phys = [pols["physics_ml_cost"]["mode_recall"][k]["recall"] * 100.0 for k in modes]

    b1 = ax2.bar(x - w, r_scada, width=w, color="#DC2626", label="Single-sensor SCADA", zorder=3)
    b2 = ax2.bar(x, r_raw, width=w, color="#D97706", label="Raw additive ML (cost thresh)", zorder=3)
    b3 = ax2.bar(x + w, r_phys, width=w, color="#0F766E", label="Physics-cross ML (cost thresh)", zorder=3)

    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(mode_labels, fontsize=8.9)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Failure recall by physical mode (%)", fontsize=9.5)
    ax2.set_title("B. Why isolated sensors miss cross-variable failure modes", fontsize=10.9, fontweight="bold", pad=30)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=3,
        fontsize=7.9,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
    )

    for grp in (b1, b2, b3):
        for bar in grp:
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.8,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
            )

    dr = m["thermocouple_drift_stress_test"]
    rk = m["ranking_metrics"]
    fig.suptitle(
        "Predictive maintenance on CPU: single sensors vs additive ML vs cross-sensor physics (UCI AI4I 2020)",
        fontsize=12.8,
        fontweight="bold",
        y=0.975,
    )
    footer = (
        f"Public synthetic industrial benchmark (UCI AI4I 2020, 10,000 milling cycles, CC BY 4.0) · "
        f"PR-AUC: raw ML {rk['raw_additive_ml']['pr_auc']:.3f} → physics-cross ML {rk['physics_cross_ml']['pr_auc']:.3f}\n"
        f"Synthetic +1.5 K Air thermocouple bias: single-sensor z = {dr['biased_sensor_health']['single_sensor_z']['Air temperature [K]']:+.2f}σ "
        f"vs cross-sensor (Process−Air) z = {dr['biased_sensor_health']['cross_sensor_physical_z']['temp_diff_K']:+.2f}σ "
        f"(false alarms 152 → {dr['biased_model_eval']['fp']}) · Alejandro Montejo de Luna"
    )
    fig.text(
        0.5, 0.014, footer, ha="center", va="bottom", fontsize=8.2, linespacing=1.4,
        color="#334155", bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    plt.tight_layout(rect=[0.0, 0.088, 1.0, 0.935])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)
    return output_path
