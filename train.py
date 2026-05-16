"""
================================================================================
                          TRAINING SCRIPT - train.py
================================================================================
PURPOSE:
  Train a lightweight MLP (Multi-Layer Perceptron) to predict GPU operation
  runtimes. Supports two modes:
    - SINGLE: Train on single GPU data
    - TRANSFER: Cross-GPU transfer learning (source GPU → target GPU)

PROCESS OVERVIEW:
  1. Load CSV data from dataset folder
  2. Prepare features and targets based on mode
  3. Convert to ML-ready format (features → runtime or ratio)
  4. Split into 80% train, 20% test
  5. Train MLP with optional per-operation ensemble
  6. Evaluate on test set and save model

KEY PARAMETERS:
  --mode: 'single' for per-GPU training, 'transfer' for cross-GPU
  --transfer-target: 'ratio' (tgt/src time) vs 'time' (absolute target time)
  --per-op-ensemble: Use operation-aware model selection (ExtraTrees for matmul)
  
================================================================================
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from habitat_lite.config import MLPTrainingConfig, PairingConfig
from habitat_lite.data_preprocessing import (
    build_transfer_table,
    load_csv_files,
    prepare_single_device_data,
    transfer_to_mlp_xy,
)
from habitat_lite.metrics import regression_metrics
from habitat_lite.model import LightweightMLPRegressor
from habitat_lite.op_ensemble import OperationEnsembleRegressor


def parse_hidden_sizes(raw: str) -> tuple[int, ...]:
    """
    PROCESS: Parse neural network hidden layer sizes from comma-separated string
    INPUT: e.g., "64,32" → tuple of integers
    OUTPUT: tuple(64, 32) representing layer dimensions
    """
    values = [int(v.strip()) for v in raw.split(",") if v.strip()]
    if not values:
        raise ValueError("hidden-sizes must contain at least one integer, e.g. 64,32")
    return tuple(values)


def parse_args() -> argparse.Namespace:
    """
    PROCESS: Parse command-line arguments for training configuration
    
    ARGUMENTS EXPLAINED:
    Data Input:
      --data: Path to CSV file or directory with CSV files
      --pattern: Glob pattern if --data is a directory (e.g., *.csv)
      --max-rows: Cap on total rows loaded (for RAM safety)
    
    Training Mode:
      --mode single: Train on single GPU data (straightforward ML training)
      --mode transfer: Train on cross-GPU pairs for generalization
    
    Transfer Learning:
      --transfer-target ratio: Predict target/source time ratio (more stable)
      --transfer-target time: Predict absolute target time
      --max-pairs-per-group: Max pairs per GPU group (4 = 4 source-target combos)
      --max-groups: Total number of GPU groups to sample
    
    MLP Architecture & Training:
      --hidden-sizes: Hidden layer dimensions (e.g., "96,48")
      --batch-size: Batch size for SGD training
      --max-iter: Maximum training iterations
      --learning-rate: Initial learning rate
      --alpha: L2 regularization strength
    
    Data Processing:
      --target-transform: 'log1p' (log(1+x)) reduces relative error on skewed data
      --min-target-ms: Filter out runtimes below this threshold (ms)
    
    Ensemble Mode (Operation-Aware):
      --per-op-ensemble: Use different models per operation type
      --ensemble-extra-trees-ops: Operations that use ExtraTrees (e.g., matmul)
    """
    parser = argparse.ArgumentParser(description="Train a lightweight MLP runtime predictor.")
    parser.add_argument("--data", type=str, default="dataset/dataset.csv", help="CSV file or directory path.")
    parser.add_argument("--pattern", type=str, default="*.csv", help="Glob pattern when --data is a directory.")
    parser.add_argument(
        "--mode",
        choices=["single", "transfer"],
        default="single",
        help="single: train with per-GPU rows; transfer: train with source->target transfer rows.",
    )
    parser.add_argument("--target-col", type=str, default=None, help="Override target column.")
    parser.add_argument("--max-rows", type=int, default=200000, help="Cap rows loaded from CSV(s) for RAM safety.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)

    parser.add_argument("--hidden-sizes", type=str, default="64,32")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-iter", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=1e-4, help="L2 regularization for MLP.")
    parser.add_argument(
        "--target-transform",
        choices=["none", "log1p", "log"],
        default="log1p",
        help="log1p usually lowers relative error / MAPE on skewed runtimes.",
    )
    parser.add_argument(
        "--transfer-target",
        choices=["time", "ratio"],
        default="ratio",
        help="For transfer mode: predict absolute target time or target/source time ratio.",
    )
    parser.add_argument(
        "--min-target-ms",
        type=float,
        default=0.0,
        help="Optional floor to drop ultra-short runtimes from train/eval splits.",
    )

    parser.add_argument("--max-pairs-per-group", type=int, default=4)
    parser.add_argument("--max-groups", type=int, default=15000)

    parser.add_argument(
        "--per-op-ensemble",
        action="store_true",
        help="Train an operation-aware ensemble (ExtraTrees for matmul, MLP for others).",
    )
    parser.add_argument(
        "--ensemble-min-op-samples",
        type=int,
        default=30,
        help="Minimum train samples per op to fit a dedicated op head.",
    )
    parser.add_argument(
        "--ensemble-extra-trees-ops",
        type=str,
        default="matmul",
        help="Comma-separated ops that use ExtraTrees heads in per-op ensemble mode.",
    )

    parser.add_argument("--model-out", type=str, default="models/mlp_runtime.joblib")
    return parser.parse_args()


def main() -> None:
    """
    MAIN TRAINING PROCESS
    ================================================================================
    
    STEP 1: LOAD DATA
      Load CSV files and prepare initial raw dataframe
    """
    args = parse_args()

    raw_df = load_csv_files(args.data, pattern=args.pattern, max_rows=args.max_rows)

    # ========================================================================
    # STEP 2: PREPARE FEATURES & TARGETS (based on training mode)
    # ========================================================================
    if args.mode == "single":
        """
        SINGLE MODE: Single GPU data
        - Load per-GPU operation runtimes directly
        - Features: operation parameters + GPU specs
        - Target: Actual execution time on that GPU
        """
        x, y_true_time, _ = prepare_single_device_data(raw_df, target_col=args.target_col)
        y_model = y_true_time.copy()
    else:
        """
        TRANSFER MODE: Cross-GPU pairs
        - Create source→target GPU pairs for transfer learning
        - Extract matching features and runtime ratios
        - Allows model to generalize across GPU architectures
        """
        pairing = PairingConfig(
            max_pairs_per_group=args.max_pairs_per_group,
            max_groups=args.max_groups,
            random_state=args.random_state,
        )
        transfer_df = build_transfer_table(raw_df, pairing_config=pairing)
        target_col = args.target_col or "tgt_time_ms"
        x, y_true_time, transfer_work = transfer_to_mlp_xy(transfer_df, target_col=target_col)

        # Convert to ratio: target_time / source_time
        # Why ratio? More stable than absolute times (less skewed distribution)
        if args.transfer_target == "ratio":
            if "src_time_ms" not in transfer_work.columns:
                raise ValueError("Transfer ratio mode requires src_time_ms in transfer data.")
            src_time = np.maximum(pd.to_numeric(transfer_work["src_time_ms"], errors="coerce"), 0.0)
            valid_src = src_time > 0.0
            x = x.loc[valid_src].reset_index(drop=True)
            y_true_time = y_true_time.loc[valid_src].reset_index(drop=True)
            src_time = src_time.loc[valid_src].reset_index(drop=True)
            y_model = (y_true_time / np.maximum(src_time, 1e-9)).astype(float)
        else:
            y_model = y_true_time.copy()

    # ========================================================================
    # STEP 3: FILTER (optional) by minimum runtime threshold
    # ========================================================================
    if args.min_target_ms > 0.0:
        """
        Remove ultra-short runtimes to avoid outliers and noise
        Very fast kernels may have inconsistent timing measurements
        """
        mask = y_true_time >= float(args.min_target_ms)
        x = x.loc[mask].reset_index(drop=True)
        y_model = y_model.loc[mask].reset_index(drop=True)
        y_true_time = y_true_time.loc[mask].reset_index(drop=True)

    if len(x) < 10:
        raise ValueError("Not enough rows after preprocessing/filtering. Lower --min-target-ms or increase --max-rows.")

    # ========================================================================
    # STEP 4: SPLIT INTO TRAIN/TEST (80/20 split)
    # ========================================================================
    idx = np.arange(len(x))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=args.test_size,
        random_state=args.random_state,
        shuffle=True,
    )

    x_train = x.iloc[train_idx].reset_index(drop=True)
    y_train_model = y_model.iloc[train_idx].reset_index(drop=True)
    y_train_true_time = y_true_time.iloc[train_idx].reset_index(drop=True)
    x_test = x.iloc[test_idx].reset_index(drop=True)
    y_test_model = y_model.iloc[test_idx].reset_index(drop=True)
    y_test_true_time = y_true_time.iloc[test_idx].reset_index(drop=True)

    # Extract operation type from features (used for per-op ensemble)
    op_train = x_train["op"].fillna("unknown").astype(str) if "op" in x_train.columns else pd.Series(["unknown"] * len(x_train))
    op_test = x_test["op"].fillna("unknown").astype(str) if "op" in x_test.columns else pd.Series(["unknown"] * len(x_test))

    # ========================================================================
    # STEP 5: CONFIGURE TARGET TRANSFORM
    # ========================================================================
    """
    Target Transform Options:
    - log1p: log(1 + y)   → stabilizes skewed runtimes
    - log:   log(y)       → use if all values > 0
    - none:  raw values   → direct regression
    
    For transfer ratio mode, use 'log' instead of 'log1p'
    (ratios can be < 1, so log(x) more appropriate than log(1+x))
    """
    effective_transform = args.target_transform
    if args.mode == "transfer" and args.transfer_target == "ratio" and effective_transform == "log1p":
        effective_transform = "log"

    # ========================================================================
    # STEP 6: BUILD & TRAIN MODEL
    # ========================================================================
    """
    Two model types:
    1. Standard MLP: One model for all operations
    2. Per-op Ensemble: Different model per operation (e.g., ExtraTrees for matmul)
    """
    model_cfg = MLPTrainingConfig(
        hidden_layer_sizes=parse_hidden_sizes(args.hidden_sizes),
        batch_size=args.batch_size,
        max_iter=args.max_iter,
        learning_rate_init=args.learning_rate,
        alpha=args.alpha,
        target_transform=effective_transform,
        random_state=args.random_state,
    )

    if args.per_op_ensemble:
        """
        Operation-Aware Ensemble:
        - Some operations (matmul) use ExtraTrees (better for complex patterns)
        - Other operations use MLP (fast, generalizes well)
        - Model selects appropriate predictor based on operation type
        """
        extra_trees_ops = tuple([s.strip() for s in args.ensemble_extra_trees_ops.split(",") if s.strip()])
        model = OperationEnsembleRegressor(
            mlp_config=model_cfg,
            extra_trees_ops=extra_trees_ops,
            min_op_samples=args.ensemble_min_op_samples,
            random_state=args.random_state,
        )
        model.fit(x_train, y_train_model, op_train)
        train_pred_model = model.predict(x_train, op_train)
        test_pred_model = model.predict(x_test, op_test)
    else:
        """
        Standard MLP: Single model for all operations
        Input: features → MLPRegressor → output (runtime or ratio)
        """
        model = LightweightMLPRegressor(config=model_cfg)
        model.fit(x_train, y_train_model)
        train_pred_model = model.predict(x_train)
        test_pred_model = model.predict(x_test)

    # ========================================================================
    # STEP 7: CONVERT PREDICTIONS BACK TO ACTUAL TIME
    # ========================================================================
    """
    If transfer ratio mode was used:
      MLP predicts: target_time / source_time
      Convert back: predicted_ratio × source_time = predicted_target_time
    
    Otherwise, predictions are already in time units
    """
    if args.mode == "transfer" and args.transfer_target == "ratio":
        src_train = np.maximum(pd.to_numeric(x_train["src_time_ms"], errors="coerce").to_numpy(dtype=float), 1e-9)
        src_test = np.maximum(pd.to_numeric(x_test["src_time_ms"], errors="coerce").to_numpy(dtype=float), 1e-9)
        train_pred = train_pred_model * src_train
        test_pred = test_pred_model * src_test
    else:
        train_pred = train_pred_model
        test_pred = test_pred_model

    # ========================================================================
    # STEP 8: EVALUATE & SAVE
    # ========================================================================
    train_metrics = regression_metrics(y_train_true_time.to_numpy(), train_pred)
    test_metrics = regression_metrics(y_test_true_time.to_numpy(), test_pred)

    model_path = Path(args.model_out)
    model.save(model_path)

    # ========================================================================
    # STEP 9: PRINT RESULTS
    # ========================================================================
    print("Training complete")
    print(f"Rows loaded: {len(raw_df):,}")
    print(f"Training rows: {len(x_train):,}")
    print(f"Testing rows: {len(x_test):,}")
    print(f"Target transform: {effective_transform}")
    if args.mode == "transfer":
        print(f"Transfer target mode: {args.transfer_target}")
    print(f"Per-op ensemble: {args.per_op_ensemble}")
    if args.min_target_ms > 0:
        print(f"Min target threshold: {args.min_target_ms} ms")
    print(f"Model saved: {model_path}")
    print(f"Train MAPE: {train_metrics['mape']:.4f}%")
    print(f"Test  MAPE: {test_metrics['mape']:.4f}%")


if __name__ == "__main__":
    main()
