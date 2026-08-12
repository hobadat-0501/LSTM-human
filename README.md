# CA-MPC + LSTM Risk Regions + MPPI + Dijkstra (v2)

This project integrates the existing Mecanum CA-MPC/LSTM simulation with an
event-triggered MPPI local proposal layer while preserving CA-MPC as the final
wheel-torque controller.

## New architecture

```text
Dijkstra global path
      + human history -> LSTM -> context + risk regions
                         |
                         v
                 event-triggered MPPI
                    X_nom, U_nom
                         |
                         v
                     CA-MPC
                         |
                  wheel torques
                         |
                nonlinear Mecanum
```

## Key files

- `dijkstra_grid_path.m` — global static-map shortest path.
- `path_reference_horizon.m` — continuous arc-length local reference.
- `lstm_predict.m` — Python LSTM inference, maneuver probability and uncertainty.
- `lstm_risk_regions.m` — LSTM horizon risk regions.
- `mppi_local_planner.m` — nonlinear stochastic local trajectory proposal.
- `solve_linear_mpc.m` — final constrained CA-MPC QP.
- `simulate_complex_map_case.m` — 3-case closed-loop comparison.
- `validate_mppi_integration.m` — integration smoke test.
- `generate_complex_scenarios.m` — five maps including `all_cases_validation`.
- `python/train_lstm.py` — multitask trajectory/maneuver trainer.
- `jetson_astra_lstm/` — Astra S RGB-D person detection, 3D position/speed,
  and Jetson ARM64 LSTM direction forecasting.

## Astra S + Jetson ARM64

The deployable RGB-D pipeline and hardware setup are documented in
[`jetson_astra_lstm/README.md`](jetson_astra_lstm/README.md). It uses OpenNI2
for the legacy Astra S stream, a lightweight OpenCV DNN person detector, a
depth-aware tracker, and a packaged four-feature LSTM checkpoint plus
MobileNet-SSD weights. The module also contains Jetson setup, calibration,
pre-flight, systemd, PyTorch-wheel installation, OpenNI2 binding checks, and
camera-domain retraining tools. The Astra S OpenNI2 native driver remains an
external Orbbec SDK dependency.

## First run

```matlab
clear;
clear functions;
close all;
clc;
addpath(genpath(pwd));

p = mecanum_parameters();
modelReport = verify_model(p)
plannerReports = validate_dijkstra_planner();
mppiReport = validate_mppi_integration();
```

Then run one map:

```matlab
suite = run_complex_map_suite( ...
    ScenarioNames="wide_to_narrow", ...
    MakePlots=true, ...
    SaveResults=true);
```

## Post-training validation map

```matlab
result = run_post_training_validation( ...
    MakePlots=true, ...
    SaveResults=true, ...
    RequirePythonLstm=true);
```

## LSTM training

Create/activate Python environment and install:

```powershell
pip install -r python\requirements.txt
```

Train:

```powershell
python python\train_lstm.py `
  --dataset datasets\mpc_lstm_dataset_large.mat `
  --output-dir models\lstm_mpc `
  --hidden-size 128 `
  --batch-size 256 `
  --epochs 150 `
  --patience 20 `
  --learning-rate 0.0005 `
  --trajectory-loss-weight 1.0 `
  --classification-loss-weight 0.15 `
  --balance-mode sampler `
  --sampler-power 0.5
```

MATLAB expects the exported snapshot at:

```text
models/lstm_mpc/trained_pedestrian_lstm_py.mat
```

## Important principle

The plant command is always:

```matlab
command = solution.u(:,1);
```

where `solution` comes from `solve_linear_mpc`. MPPI output is never applied
directly to the nonlinear robot.
