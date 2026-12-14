"""CLI for pmaint: download, run, report, plot, check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .benchmark import run_full_benchmark, sensor_health_check
from .data import download_ai4i, load_ai4i


def _cmd_download(args: argparse.Namespace) -> int:
    p = download_ai4i(Path(args.data_dir), force=args.force)
    print(f"Verified dataset ready: {p}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    csv_p = download_ai4i(Path(args.data_dir))
    df = load_ai4i(csv_p)
    metrics = run_full_benchmark(df)
    out = Path(args.results_dir) / "metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    met_path = Path(args.results_dir) / "metrics.json"
    if not met_path.exists():
        print(f"Missing {met_path}", file=sys.stderr)
        return 1
    m = json.loads(met_path.read_text(encoding="utf-8"))
    header = f"{'Policy':38s} {'Alerts':>6s} {'Prec':>6s} {'Rec':>6s} {'FN':>4s} {'FP':>4s} {'Cost €':>10s} {'HDF':>6s} {'PWF':>6s} {'OSF':>6s} {'TWF':>6s}"
    print(header)
    print("-" * len(header))
    for p in m["stratified_policies"]:
        mr = p["mode_recall"]
        print(
            f"{p['label']:38s} {p['alerts']:6d} {p['precision']*100:5.1f}% {p['recall']*100:5.1f}% "
            f"{p['fn']:4d} {p['fp']:4d} {p['total_cost_eur']:10,.0f} "
            f"{mr['HDF']['caught']:2d}/{mr['HDF']['total']:<2d}  "
            f"{mr['PWF']['caught']:2d}/{mr['PWF']['total']:<2d}  "
            f"{mr['OSF']['caught']:2d}/{mr['OSF']['total']:<2d}  "
            f"{mr['TWF']['caught']:2d}/{mr['TWF']['total']:<2d}"
        )
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    from .plot import generate_overview_plot

    out = generate_overview_plot(Path(args.results_dir) / "metrics.json", Path(args.output))
    print(f"Wrote chart: {out}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    ref_df = pd.read_csv(args.ref_csv)
    cur_df = pd.read_csv(args.cur_csv)
    report = sensor_health_check(ref_df, cur_df)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Verdict: {report['verdict']}")
        print(f"Max single-sensor |z|: {report['max_abs_single_sensor_z']:.2f}σ")
        print(f"Max cross-sensor physical |z|: {report['max_abs_cross_sensor_z']:.2f}σ")
        print(f"Physical residuals z: {report['cross_sensor_physical_z']}")
    return 2 if report["verdict"] != "OK" else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pmaint", description="Physics-informed predictive maintenance benchmark & sensor-health CLI.")
    sub = p.add_subparsers(dest="command", required=True)

    p_d = sub.add_parser("download", help="Download UCI AI4I 2020 and verify SHA-256.")
    p_d.add_argument("--data-dir", default="data")
    p_d.add_argument("--force", action="store_true")
    p_d.set_defaults(func=_cmd_download)

    p_r = sub.add_parser("run", help="Run full benchmark and write results/metrics.json.")
    p_r.add_argument("--data-dir", default="data")
    p_r.add_argument("--results-dir", default="results")
    p_r.set_defaults(func=_cmd_run)

    p_rep = sub.add_parser("report", help="Print maintenance policy & failure-mode summary table.")
    p_rep.add_argument("--results-dir", default="results")
    p_rep.set_defaults(func=_cmd_report)

    p_pl = sub.add_parser("plot", help="Generate assets/predictive_maintenance_overview.png.")
    p_pl.add_argument("--results-dir", default="results")
    p_pl.add_argument("--output", default="assets/predictive_maintenance_overview.png")
    p_pl.set_defaults(func=_cmd_plot)

    p_c = sub.add_parser("check", help="Check single-sensor vs cross-sensor physical residual drift between two sensor CSVs.")
    p_c.add_argument("ref_csv")
    p_c.add_argument("cur_csv")
    p_c.add_argument("--json", action="store_true")
    p_c.set_defaults(func=_cmd_check)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
