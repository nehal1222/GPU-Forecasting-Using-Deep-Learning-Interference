# Runbook: Habitat-Lite Project

This file contains all commands and instructions to run the project end-to-end.

## 1) Project Files

Core code:
- habitat_lite/__init__.py
- habitat_lite/config.py
- habitat_lite/data_preprocessing.py
- habitat_lite/metrics.py
- habitat_lite/model.py
- habitat_lite/op_ensemble.py
- habitat_lite/predictor.py
- habitat_lite/roofline.py
- habitat_lite/wave_scaling.py

Entry scripts:
- train.py
- evaluate.py

Data folder:
- dataset/*.csv

Saved artifacts:
- models/
- results/

## 2) Environment Setup

Run from workspace root: `c:\Users\nehal\Downloads\major project N`

Create venv (first time only):

```powershell
python -m venv .venv
```

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create output folders:

```powershell
New-Item -ItemType Directory -Force models, results | Out-Null
```

## 3) Quick Training (single-device baseline)

```powershell
.\.venv\Scripts\python.exe train.py --data dataset/dataset.csv --mode single --max-rows 200000 --hidden-sizes 64,32 --batch-size 128 --max-iter 120 --target-transform log1p --model-out models/mlp_runtime_tuned.joblib
```

## 4) Final Training (all CSV files, sub-25 setup)

Uses all CSV files from `dataset` with operation-aware ensemble:
- ExtraTrees for matmul + conv2d
- MLP for other operations
- ratio transfer target

```powershell
.\.venv\Scripts\python.exe train.py --data dataset --pattern "*.csv" --max-rows 5000000 --mode transfer --transfer-target ratio --max-pairs-per-group 16 --max-groups 50000 --hidden-sizes 96,48 --batch-size 64 --max-iter 260 --learning-rate 0.0008 --alpha 0.0002 --per-op-ensemble --ensemble-extra-trees-ops matmul,conv2d --ensemble-min-op-samples 30 --model-out models/mlp_runtime_transfer_allcsv_sub25_final.joblib | Tee-Object -FilePath results/train_allcsv_sub25_final.txt
```

## 5) Final Evaluation (all CSV files, detailed report)

This prints:
- overall MAPE for MLP / WaveScaling / Hybrid
- per-operation MAPE
- model-profile proxy MAPE (ResNet-50, Inception-v3, Transformer, GNMT, DCGAN)

```powershell
.\.venv\Scripts\python.exe evaluate.py --data dataset --pattern "*.csv" --max-rows 5000000 --transfer-target ratio --max-pairs-per-group 16 --max-groups 50000 --hidden-sizes 96,48 --batch-size 64 --max-iter 260 --learning-rate 0.0008 --alpha 0.0002 --per-op-ensemble --ensemble-extra-trees-ops matmul,conv2d --ensemble-min-op-samples 30 --auto-hybrid-alpha --gamma-mode hard --report-per-op --report-model-profiles | Tee-Object -FilePath results/eval_allcsv_sub25_final.txt
```

## 6) Fast Evaluation (smaller run)

```powershell
.\.venv\Scripts\python.exe evaluate.py --data dataset/dataset.csv --max-rows 200000 --transfer-target ratio --max-pairs-per-group 16 --max-groups 50000 --hidden-sizes 96,48 --batch-size 64 --max-iter 260 --learning-rate 0.0008 --alpha 0.0002 --per-op-ensemble --ensemble-extra-trees-ops matmul,conv2d --ensemble-min-op-samples 30 --auto-hybrid-alpha --gamma-mode hard --report-per-op --report-model-profiles
```

## 7) Output Files You Should Expect

Model files:
- models/mlp_runtime_transfer_allcsv_sub25_final.joblib

Result logs:
- results/train_allcsv_sub25_final.txt
- results/eval_allcsv_sub25_final.txt
- results/final_summary_allcsv_sub25.txt

## 8) Troubleshooting

If run is too slow or memory-heavy:
- Lower `--max-rows` (example: 1000000)
- Lower `--max-groups` (example: 20000)
- Lower `--max-pairs-per-group` (example: 8)

If MAPE rises:
- Keep `--transfer-target ratio`
- Keep `--per-op-ensemble`
- Keep `--ensemble-extra-trees-ops matmul,conv2d`
- Ensure `--auto-hybrid-alpha` is enabled in evaluation

## 9) One-Command Repro (train + evaluate)

```powershell
.\.venv\Scripts\python.exe train.py --data dataset --pattern "*.csv" --max-rows 5000000 --mode transfer --transfer-target ratio --max-pairs-per-group 16 --max-groups 50000 --hidden-sizes 96,48 --batch-size 64 --max-iter 260 --learning-rate 0.0008 --alpha 0.0002 --per-op-ensemble --ensemble-extra-trees-ops matmul,conv2d --ensemble-min-op-samples 30 --model-out models/mlp_runtime_transfer_allcsv_sub25_final.joblib | Tee-Object -FilePath results/train_allcsv_sub25_final.txt; .\.venv\Scripts\python.exe evaluate.py --data dataset --pattern "*.csv" --max-rows 5000000 --transfer-target ratio --max-pairs-per-group 16 --max-groups 50000 --hidden-sizes 96,48 --batch-size 64 --max-iter 260 --learning-rate 0.0008 --alpha 0.0002 --per-op-ensemble --ensemble-extra-trees-ops matmul,conv2d --ensemble-min-op-samples 30 --auto-hybrid-alpha --gamma-mode hard --report-per-op --report-model-profiles | Tee-Object -FilePath results/eval_allcsv_sub25_final.txt
```
