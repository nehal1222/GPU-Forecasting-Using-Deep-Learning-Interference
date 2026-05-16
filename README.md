# Habitat-Lite GPU Runtime Prediction Prototype

This project implements a lightweight but conceptually faithful Habitat-style hybrid predictor for deep learning operation runtime:

- Learning-based prediction: compact MLP regressor
- Analytical transfer: wave scaling with roofline-guided gamma
- Hybrid mode: weighted blend of MLP and wave predictions

It is designed to run on CPU on a standard laptop and to be easy to extend.

## What Is Implemented

1. Core objective
- Predict operation execution time from op parameters + GPU features
- Support source GPU to target GPU transfer

2. Hybrid approach
- MLP regression for kernel-varying operations
- Wave scaling:

  Td = (Do / Dd)^gamma * (Wo / Wd)^(1-gamma) * (Co / Cd)^(1-gamma) * To

3. Roofline gamma
- Arithmetic intensity x from dataset features
- Ridge point R = P / D using peak TFLOPS and memory bandwidth
- Hard mode:
  - x < R => gamma = 1 (memory-bound)
  - x >= R => gamma = 0 (compute-bound)
- Smooth mode available as optional extension

4. Data pipeline
- CSV loading from file or directory
- Missing-value handling via imputation
- Numeric scaling + categorical one-hot encoding
- Train/test split

5. Evaluation metrics
- MAPE
- MSE

6. Modular structure
- data preprocessing
- model definition
- roofline model
- wave scaling
- hybrid predictor
- training script
- evaluation script

## Project Structure

- habitat_lite/config.py
- habitat_lite/data_preprocessing.py
- habitat_lite/model.py
- habitat_lite/roofline.py
- habitat_lite/wave_scaling.py
- habitat_lite/predictor.py
- habitat_lite/metrics.py
- train.py
- evaluate.py
- requirements.txt

## Setup

```bash
pip install -r requirements.txt
```

## Train Lightweight MLP (Single-Device)

```bash
python train.py --data dataset/dataset.csv --mode single --max-rows 200000 --hidden-sizes 64,32 --batch-size 128 --max-iter 120 --target-transform log1p --model-out models/mlp_runtime.joblib
```

## Train Low-MAPE Transfer MLP

For transfer, lowest MAPE is usually achieved by predicting the target/source time ratio and converting back to time.

```bash
python train.py --data dataset/dataset.csv --mode transfer --transfer-target ratio --hidden-sizes 96,48 --batch-size 64 --max-iter 220 --learning-rate 0.0008 --alpha 0.0002 --max-rows 200000 --max-pairs-per-group 4 --max-groups 12000 --model-out models/mlp_runtime_transfer_ratio.joblib
```

## Train Sub-25% Transfer Model (Operation-Aware)

Use operation-aware ensemble mode (ExtraTrees for `matmul`, MLP for others) when you need strict low MAPE.

```bash
python train.py --data dataset/dataset.csv --mode transfer --transfer-target ratio --max-rows 200000 --max-pairs-per-group 16 --max-groups 50000 --hidden-sizes 96,48 --batch-size 64 --max-iter 260 --learning-rate 0.0008 --alpha 0.0002 --per-op-ensemble --ensemble-extra-trees-ops matmul --ensemble-min-op-samples 30 --model-out models/mlp_runtime_transfer_sub25.joblib
```

## Evaluate MLP vs Wave Scaling vs Hybrid

This command will:
- load transfer rows if available, otherwise auto-build transfer pairs from single-device data
- train a lightweight MLP on transfer rows
- compare MLP, wave scaling, and hybrid predictions

```bash
python evaluate.py --data dataset/dataset.csv --max-rows 200000 --max-pairs-per-group 4 --max-groups 12000 --transfer-target ratio --auto-hybrid-alpha --gamma-mode hard
```

Sub-25% evaluation configuration:

```bash
python evaluate.py --data dataset/dataset.csv --max-rows 200000 --max-pairs-per-group 16 --max-groups 50000 --transfer-target ratio --hidden-sizes 96,48 --batch-size 64 --max-iter 260 --learning-rate 0.0008 --alpha 0.0002 --per-op-ensemble --ensemble-extra-trees-ops matmul --ensemble-min-op-samples 30 --auto-hybrid-alpha --gamma-mode hard
```

Add `--report-per-op --report-model-profiles` to print operation-level and proxy model-family MAPE (ResNet-50, Inception-v3, Transformer, GNMT, DCGAN).

## Notes On Your Dataset Folder

- Some `hab_*` CSV files may contain transfer columns (`src_*`, `tgt_*`) but empty timing targets.
- The evaluation pipeline handles this by auto-constructing source-target pairs from single-device data when needed.

## Extending This Prototype

- Add more operations (conv2d, lstm, attention) by extending feature lists in `config.py`
- Add richer kernel-level features in preprocessing
- Add multi-GPU transfer strategies by extending `build_transfer_table`
- Integrate real profiling traces by adding new CSV adapters

## Resource-Safe Defaults

- CPU-friendly sklearn MLP
- Small hidden sizes and batch size
- `--max-rows` to cap memory usage
- Pair sampling (`--max-pairs-per-group`, `--max-groups`) to keep transfer evaluation lightweight
