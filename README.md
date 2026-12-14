# Why single-sensor alarms and raw ML miss industrial failures

[![tests](https://github.com/alexmontejodeluna/predictive-maintenance-physics-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/predictive-maintenance-physics-eval/actions/workflows/tests.yml)

Industrial equipment rarely fails because one sensor crossed a static threshold. On a milling machine, heat dissipation fails when *the gap* between process and air temperature narrows while rotational speed drops; power fails when `Torque × ω` leaves the operating envelope; overstrain fails when `Tool wear × Torque` exceeds the material limit.

This repository compares **single-sensor SCADA alarms**, **raw additive ML (columns in isolation)**, and **physics-informed cross-sensor ML**—under explicit factory maintenance economics (`€2,500` unplanned breakdown vs `€180` planned inspection → break-even threshold `p* = 0.072`)—on the **10,000-cycle public synthetic UCI AI4I 2020 Predictive Maintenance dataset** (Matzka 2020, CC BY 4.0, explicitly synthetic), running 100% locally on CPU in pure NumPy. It also measures what happens under a **synthetic `+1.5 K` thermocouple calibration offset** and ships a `pmaint check` sensor-health CLI.

- **Leakage guard:** the five post-hoc failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are strictly excluded from model inputs and used only for failure-mode slice auditing.
- **Data-integrity findings in the public file:** auditing cross-column label consistency in UCI AI4I 2020 reveals `18` rows with `RNF = 1` yet `Machine failure = 0`, and `9` rows with `Machine failure = 1` yet all five failure-mode flags equal to `0`.

![Predictive maintenance factory cost, failure-mode recall, and thermocouple drift stress test](assets/predictive_maintenance_overview.png)

## Results

Every number comes from [`results/metrics.json`](results/metrics.json) (exact reproducibility verified by `pytest`).

### 1. Stratified holdout (`3,001` cycles, `102` failures across `HDF=38, OSF=31, PWF=24, TWF=10`)

| Policy (pure NumPy, CPU-only) | Alerts | Precision | Recall | Missed (`FN`) | False (`FP`) | Total cost | `HDF` | `PWF` | `OSF` | `TWF` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reactive only (no alerts) | 0 | 0.0% | 0.0% | 102 | 0 | €255,000 | 0/38 | 0/24 | 0/31 | 0/10 |
| Single-sensor SCADA (1.5%/98.5%) | 318 | 12.3% | 38.2% | 63 | 279 | €214,740 | 5/38 | 21/24 | 12/31 | 3/10 |
| Raw additive ML (`p ≥ 0.50`) | 33 | 66.7% | 21.6% | 80 | 11 | €205,940 | 4/38 | 12/24 | 9/31 | 0/10 |
| Raw additive ML (`p ≥ 0.072`) | 344 | 20.3% | 68.6% | 32 | 274 | €141,920 | 20/38 | 24/24 | 29/31 | 0/10 |
| Physics-cross ML (`p ≥ 0.50`) | 76 | 69.7% | 52.0% | 49 | 23 | €136,180 | 19/38 | 23/24 | 14/31 | 0/10 |
| **Physics-cross ML (`p ≥ 0.072`)** | **238** | **36.1%** | **84.3%** | **16** | **152** | **€82,840** | **32/38** | **24/24** | **31/31** | **2/10** |
| Hybrid: Physics ML + `wear ≥ 220` | 245 | 35.1% | 84.3% | 16 | 159 | €84,100 | 32/38 | 24/24 | 31/31 | 2/10 |

- **Ranking lift from cross-sensor physics:** `ROC-AUC` rose from `0.883` (raw additive ML) to **`0.968`**, and `PR-AUC` jumped by **+25.3 points** (`0.427 → 0.680`).
- **Paired bootstrap (1,000 resamples):** `Physics-cross ML (p ≥ 0.072)` cuts total factory cost by **−€59,080** vs `Raw additive ML (p ≥ 0.072)` (`95% CI: [−€78,881, −€39,811]`, `p < 0.001`) and by **−€131,900** vs single-sensor SCADA (`95% CI: [−€163,843, −€100,667]`, `p < 0.001`).

### 2. Cost sensitivity & chronological split check

| Scenario (`3,001` cycles) | Threshold `p*` | Single-sensor SCADA | Raw additive ML | Physics-cross ML |
| --- | ---: | ---: | ---: | ---: |
| Lower breakdown (`€1,000` / `€180` inspect) | 0.180 | €120,240 | €73,460 | **€50,620** |
| Baseline (`€2,500` / `€180` inspect) | 0.072 | €214,740 | €141,920 | **€82,840** |
| High downtime (`€5,000` / `€180` inspect) | 0.036 | €372,240 | €242,240 | **€100,300** |
| Expensive inspection (`€2,500` / `€400`) | 0.160 | €284,700 | €179,800 | **€119,300** |
| Chronological `UDI 7001..10000` (`61` fails, `0` HDF) | 0.072 | — | €83,880 (`PR 0.416`) | **€60,320 (`PR 0.646`)** |

## What I found

**Single-sensor SCADA rules flooded technicians while missing cross-sensor heat failures.** Flagging the 1.5%/98.5% tails of each sensor fired `318` alerts (`279` false alarms, `12.3%` precision) yet caught only **5 of 38 (`13.2%`) Heat Dissipation Failures (`HDF`)** and **12 of 31 (`38.7%`) Overstrain Failures (`OSF`)**.

**Both physics features AND cost-calibrated thresholding were required—neither sufficed alone.** Adding cross-sensor physics (`ΔT = Process − Air`, `Power = Torque × ω`, `Overstrain = Wear × Torque`) lifted `PR-AUC` from `0.427` to `0.680`, yet keeping the default `p ≥ 0.50` threshold still missed `49` breakdowns (`€136,180` cost). Pairing physics features with the break-even threshold `p* = 0.072` cut total cost to **`€82,840`** (`−67.5%` vs reactive, `−61.4%` vs SCADA, `−41.6%` vs raw ML) with **31% fewer alerts** than raw additive ML (`238` vs `344`).

**Failure-mode slicing exposed a hard physical ceiling—and disproved a naive hybrid rule.** `Physics-cross ML` caught **100%** of `PWF` (`24/24`) and `OSF` (`31/31`) and **84.2%** of `HDF` (`32/38`), but only **20%** of `TWF` (`2/10`) because tool-wear failures trigger stochastically across `200–240` min wear. Adding a hard `wear ≥ 220 min` override actually *increased* cost (`€82,840 → €84,100`, `+7` false inspections, `0` extra `TWF` caught).

**Cross-sensor residuals caught thermocouple drift twice as strongly as single-sensor checks.** Applying a **synthetic `+1.5 K` offset** to the `Air temperature` thermocouple shifted the single-sensor mean by only **`+0.72 σ`**, yet shifted the physical residual `(Process − Air)` by **`−1.45 σ`**—and caused false maintenance alerts to jump **+157%** (`152 → 390`, inflating cost `+€28,920` to `€111,760`).

## Check sensor-calibration health on your own CSVs

```bash
pip install -e .
python -m pmaint.cli check baseline_sensors.csv current_sensors.csv
```

Exits `0` (`OK`) or `2` (`SENSOR_DRIFT_ALERT`) when either single-sensor means (`≥ 1.5 σ`) or cross-sensor physical residuals (`ΔT`, `Power`, `Overstrain`, `≥ 1.0 σ`) drift.

## Reproduce

```bash
pip install -e ".[dev]"
python -m pmaint.cli download   # downloads UCI AI4I 2020 and verifies SHA-256
python -m pmaint.cli run        # writes results/metrics.json (<1 second on CPU)
python -m pmaint.cli report
python -m pmaint.cli plot
python -m pytest -q
```

## Limitations

- **Public synthetic dataset:** UCI AI4I 2020 (Matzka, 2020) is explicitly a synthetic milling benchmark generated from physical failure rules; real plant telemetry contains missing readings, asynchronous PLC clocks, and unlabelled maintenance interventions.
- **Chronological split nuance:** in `ai4i2020.csv`, `Air temperature` follows a random walk so all `115` `HDF` failures occur before `UDI 7000`; reporting both the stratified split (all failure modes) and the chronological `UDI 7001..10000` split (`0` `HDF`, `€60,320` vs `€83,880`) avoids hiding this artefact.
- **Linear model + engineered physics vs tree ensembles:** pure-NumPy L2-IRLS isolates the exact contribution of explicit physical interactions cleanly and deterministically across OSes; nonlinear GBDTs can learn interactions automatically but still suffer identically from `+1.5 K` thermocouple drift unless paired with cross-sensor residual monitoring.

## References

- Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications*. Third International Conference on Artificial Intelligence for Industries (AI4I). Dataset: UCI Machine Learning Repository, https://doi.org/10.24432/C5HS5C (CC BY 4.0).

## Licence

Code: MIT. Dataset: UCI AI4I 2020 Predictive Maintenance Dataset, CC BY 4.0; details in [LICENSE](LICENSE).

— Alejandro Montejo de Luna
