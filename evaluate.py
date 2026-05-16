"""
================================================================================
                      EVALUATION SCRIPT - evaluate.py
================================================================================
PURPOSE:
  Compare three prediction methods on GPU operation runtimes:
    1. MLP-only predictions (machine learning)
    2. Wave scaling predictions (analytical roofline model)
    3. Hybrid predictions (weighted blend of MLP + wave scaling)

PROCESS OVERVIEW:
  1. Load cross-GPU transfer data
  2. Train lightweight MLP on transfer pairs
  3. Generate predictions using:
     - Trained MLP
     - Analytical wave scaling formula
     - Weighted hybrid of both
  4. Calculate MAPE (Mean Absolute Percentage Error) for each method
  5. Report per-operation and model-profile results

KEY INSIGHT:
  Hybrid approach combines:
  - MLP: Captures kernel-specific behaviors that analytical models miss
  - Wave Scaling: Provides interpretable, physics-based scaling across GPUs
  Result: Better accuracy than either method alone
  
================================================================================
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from habitat_lite.config import MLPTrainingConfig, PairingConfig, WaveScalingConfig
from habitat_lite.data_preprocessing import build_transfer_table, load_csv_files, transfer_to_mlp_xy
from habitat_lite.metrics import regression_metrics
from habitat_lite.op_ensemble import OperationEnsembleRegressor
from habitat_lite.predictor import HybridPredictor
from habitat_lite.wave_scaling import predict_wave_scaled_time


def parse_hidden_sizes(raw: str) -> tuple[int, ...]:
    values = [int(v.strip()) for v in raw.split(",") if v.strip()]
    if not values:
        raise ValueError("hidden-sizes must contain at least one integer, e.g. 64,32")
    return tuple(values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate MLP vs wave scaling vs hybrid predictor on transfer data."
    )
    parser.add_argument("--data", type=str, default="dataset/dataset.csv", help="CSV file or directory path.")
    parser.add_argument("--pattern", type=str, default="*.csv", help="Glob pattern when --data is a directory.")
    parser.add_argument("--max-rows", type=int, default=180000, help="Cap rows loaded from CSV(s) for RAM safety.")
    parser.add_argument("--target-col", type=str, default="tgt_time_ms")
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
        help="Train MLP for transfer on absolute target time or on target/source ratio.",
    )
    parser.add_argument(
        "--min-target-ms",
        type=float,
        default=0.0,
        help="Optional floor to drop ultra-short runtimes before split.",
    )

    parser.add_argument("--max-pairs-per-group", type=int, default=4)
    parser.add_argument("--max-groups", type=int, default=12000)

    parser.add_argument(
        "--per-op-ensemble",
        action="store_true",
        help="Use operation-aware ensemble (ExtraTrees for matmul, MLP for others).",
    )
    parser.add_argument(
        "--ensemble-min-op-samples",
        type=int,
        default=30,
        help="Minimum train samples per op to fit dedicated op heads.",
    )
    parser.add_argument(
        "--ensemble-extra-trees-ops",
        type=str,
        default="matmul",
        help="Comma-separated ops to route to ExtraTrees in per-op ensemble mode.",
    )

    parser.add_argument("--hybrid-alpha", type=float, default=0.5, help="Weight for MLP in hybrid prediction.")
    parser.add_argument(
        "--gamma-mode",
        choices=["hard", "smooth"],
        default="hard",
        help="hard follows roofline threshold exactly; smooth blends near ridge point.",
    )
    parser.add_argument("--blocks-per-sm", type=float, default=1.0)
    parser.add_argument(
        "--auto-hybrid-alpha",
        action="store_true",
        help="Tune hybrid alpha on training split to reduce MAPE.",
    )
    parser.add_argument(
        "--report-per-op",
        action="store_true",
        help="Print per-operation MAPE breakdown for test set.",
    )
    parser.add_argument(
        "--report-model-profiles",
        action="store_true",
        help="Print proxy MAPE for ResNet/Inception/Transformer/GNMT/DCGAN op profiles.",
    )
    return parser.parse_args()


def main() -> None:
    """
    MAIN EVALUATION PROCESS
    ================================================================================
    
    This function orchestrates the evaluation of three prediction methods:
    1. MLP predictions: Pure machine learning approach
    2. Wave scaling: Analytical roofline-based scaling
    3. Hybrid: Optimized blend of MLP + wave scaling
    
    STEP 1: LOAD DATA & PREPARE TRANSFER PAIRS
    """
    args = parse_args()

    # Load raw data from CSV files
    raw_df = load_csv_files(args.data, pattern=args.pattern, max_rows=args.max_rows)

    # Build source→target GPU pairs for transfer learning evaluation
    pairing = PairingConfig(
        max_pairs_per_group=args.max_pairs_per_group,
        max_groups=args.max_groups,
        random_state=args.random_state,
    )
    transfer_df = build_transfer_table(raw_df, pairing_config=pairing)
    
    # Extract features and targets from transfer pairs
    x, y_true_time, transfer_df = transfer_to_mlp_xy(transfer_df, target_col=args.target_col)

    # ========================================================================
    # STEP 2: PREPARE TARGET VARIABLE (ratio or absolute time)
    # ========================================================================
    """
    Ratio Mode: Predict target_time / source_time
    - More stable than absolute times
    - Reduces impact of absolute magnitude differences
    - Model learns scaling factor, not absolute times
    
    Absolute Time Mode: Predict target_time directly
    - Direct regression
    - Less common for transfer learning
    """
    if args.transfer_target == "ratio":
        if "src_time_ms" not in transfer_df.columns:
            raise ValueError("Transfer ratio mode requires src_time_ms in transfer data.")
        src_all = np.maximum(pd.to_numeric(transfer_df["src_time_ms"], errors="coerce"), 0.0)
        valid_src = src_all > 0.0
        x = x.loc[valid_src].reset_index(drop=True)
        y_true_time = y_true_time.loc[valid_src].reset_index(drop=True)
        transfer_df = transfer_df.loc[valid_src].reset_index(drop=True)
        src_all = src_all.loc[valid_src].reset_index(drop=True)
        y_model = (y_true_time / np.maximum(src_all, 1e-9)).astype(float)
    else:
        y_model = y_true_time.copy()

    # ========================================================================
    # STEP 3: FILTER BY MINIMUM RUNTIME (optional)
    # ========================================================================
    if args.min_target_ms > 0.0:
        """Remove very fast operations that have noisy timing"""
        mask = y_true_time >= float(args.min_target_ms)
        x = x.loc[mask].reset_index(drop=True)
        y_true_time = y_true_time.loc[mask].reset_index(drop=True)
        y_model = y_model.loc[mask].reset_index(drop=True)
        transfer_df = transfer_df.loc[mask].reset_index(drop=True)

    if len(x) < 10:
        raise ValueError("Not enough rows after preprocessing/filtering. Lower --min-target-ms or increase --max-rows.")

    # ========================================================================
    # STEP 4: SPLIT INTO TRAIN/TEST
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
    y_test_true_time = y_true_time.iloc[test_idx].reset_index(drop=True)
    transfer_test = transfer_df.iloc[test_idx].reset_index(drop=True)

    # Extract operation types for per-operation reporting
    op_train = x_train["op"].fillna("unknown").astype(str) if "op" in x_train.columns else pd.Series(["unknown"] * len(x_train))
    op_test = x_test["op"].fillna("unknown").astype(str) if "op" in x_test.columns else pd.Series(["unknown"] * len(x_test))

    # ========================================================================
    # STEP 5: CONFIGURE MODELS
    # ========================================================================
    """
    Three configurations needed:
    1. MLP Config: Neural network hyperparameters
    2. Wave Config: Roofline analysis settings (gamma_mode: hard vs smooth)
    3. Hybrid Config: Weighted combination of MLP + wave scaling
    """
    effective_transform = args.target_transform
    if args.transfer_target == "ratio" and effective_transform == "log1p":
        effective_transform = "log"

    mlp_cfg = MLPTrainingConfig(
        hidden_layer_sizes=parse_hidden_sizes(args.hidden_sizes),
        batch_size=args.batch_size,
        max_iter=args.max_iter,
        learning_rate_init=args.learning_rate,
        alpha=args.alpha,
        target_transform=effective_transform,
        random_state=args.random_state,
    )
    wave_cfg = WaveScalingConfig(
        gamma_mode=args.gamma_mode,  # 'hard': strict roofline, 'smooth': blended
        blocks_per_sm=args.blocks_per_sm,
    )

    predictor = HybridPredictor(
        mlp_config=mlp_cfg,
        wave_config=wave_cfg,
        hybrid_alpha=args.hybrid_alpha,  # Default 0.5 = 50% MLP, 50% wave
    )

    # ========================================================================
    # STEP 6: TRAIN MLP
    # ========================================================================
    """
    Train a lightweight MLP on transfer pairs. 
    Supports two modes:
    1. Per-op ensemble: Different models for different operations
    2. Single model: One model for all operations
    """
    reg_model = None
    if args.per_op_ensemble:
        """
        Per-operation ensemble:
        - ExtraTrees for operations like matmul (complex patterns)
        - MLP for other operations (linear, conv2d, etc.)
        - Routes prediction through appropriate model based on op type
        """
        extra_trees_ops = tuple([s.strip() for s in args.ensemble_extra_trees_ops.split(",") if s.strip()])
        reg_model = OperationEnsembleRegressor(
            mlp_config=mlp_cfg,
            extra_trees_ops=extra_trees_ops,
            min_op_samples=args.ensemble_min_op_samples,
            random_state=args.random_state,
        )
        reg_model.fit(x_train, y_train_model, op_train)
    else:
        """Single MLP trained on all operations"""
        predictor.fit_mlp(x_train, y_train_model)

    # Helper function to convert model outputs back to actual time
    def model_output_to_time(pred_model: np.ndarray, transfer_slice) -> np.ndarray:
        """Convert predictions to actual time units"""
        if args.transfer_target == "ratio":
            # If we predicted ratio, multiply by source time to get target time
            src_time = np.maximum(
                pd.to_numeric(transfer_slice["src_time_ms"], errors="coerce").to_numpy(dtype=float),
                1e-9,
            )
            return np.maximum(pred_model, 0.0) * src_time
        return pred_model  # Already in time units

    # ========================================================================
    # STEP 7: AUTO-TUNE HYBRID ALPHA (optional)
    # ========================================================================
    """
    If --auto-hybrid-alpha flag is set:
    - Try different alpha values (0.0, 0.05, 0.1, ..., 1.0)
    - Find alpha that minimizes train MAPE
    - Use that alpha for final evaluation
    
    This adapts the MLP/wave balance based on how well each method works
    on this particular dataset.
    """
    if args.auto_hybrid_alpha:
        train_transfer = transfer_df.iloc[train_idx].reset_index(drop=True)
        y_train_true = y_train_true_time.to_numpy(dtype=float)
        
        # Get MLP predictions on train set
        if reg_model is not None:
            mlp_train_pred_model = reg_model.predict(x_train, op_train)
        else:
            mlp_train_pred_model = predictor.predict_mlp(x_train)
        mlp_train_pred = model_output_to_time(mlp_train_pred_model, train_transfer)
        
        # Get wave scaling predictions on train set
        wave_train_pred = predict_wave_scaled_time(train_transfer, config=wave_cfg)
        wave_train_valid = np.isfinite(wave_train_pred)

        # Search for best alpha
        if wave_train_valid.any():
            best_alpha = predictor.hybrid_alpha
            best_mape = float("inf")
            for alpha in np.linspace(0.0, 1.0, 21):
                # Test this alpha value
                candidate = mlp_train_pred.copy()
                candidate[wave_train_valid] = (
                    alpha * mlp_train_pred[wave_train_valid] + (1.0 - alpha) * wave_train_pred[wave_train_valid]
                )
                candidate_mape = regression_metrics(y_train_true, candidate)["mape"]
                if candidate_mape < best_mape:
                    best_mape = candidate_mape
                    best_alpha = float(alpha)
            predictor.hybrid_alpha = best_alpha

    # ========================================================================
    # STEP 8: GENERATE TEST PREDICTIONS
    # ========================================================================
    """
    Three types of predictions on test set:
    1. MLP only: Pure neural network
    2. Wave scaling only: Analytical roofline model
    3. Hybrid: Weighted combination (optimized with --auto-hybrid-alpha)
    """
    y_true = y_test_true_time.to_numpy(dtype=float)
    
    # MLP predictions
    if reg_model is not None:
        mlp_pred_model = reg_model.predict(x_test, op_test)
    else:
        mlp_pred_model = predictor.predict_mlp(x_test)
    mlp_pred = model_output_to_time(mlp_pred_model, transfer_test)
    
    # Wave scaling predictions
    wave_pred = predict_wave_scaled_time(transfer_test, config=wave_cfg)
    wave_valid = np.isfinite(wave_pred)

    # ========================================================================
    # STEP 9: CALCULATE METRICS
    # ========================================================================
    metrics = {
        "mlp": regression_metrics(y_true, mlp_pred),
    }

    if wave_valid.any():
        metrics["wave_scaling"] = regression_metrics(y_true[wave_valid], wave_pred[wave_valid])

    # Hybrid prediction: weighted blend
    hybrid_pred = mlp_pred.copy()
    hybrid_pred[wave_valid] = (
        predictor.hybrid_alpha * mlp_pred[wave_valid] + (1.0 - predictor.hybrid_alpha) * wave_pred[wave_valid]
    )
    metrics["hybrid"] = regression_metrics(y_true, hybrid_pred)

    # ========================================================================
    # STEP 10: PRINT SUMMARY RESULTS
    # ========================================================================
    print("Evaluation complete")
    print(f"Rows loaded: {len(raw_df):,}")
    print(f"Transfer rows used: {len(x):,}")
    print(f"Train rows: {len(x_train):,} | Test rows: {len(x_test):,}")
    print(f"Target transform: {effective_transform}")
    print(f"Transfer target mode: {args.transfer_target}")
    print(f"Per-op ensemble: {args.per_op_ensemble}")
    if args.min_target_ms > 0:
        print(f"Min target threshold: {args.min_target_ms} ms")
    print(f"Hybrid alpha: {predictor.hybrid_alpha:.2f}")
    print(f"Wave predictions available for {int(wave_valid.sum()):,} / {len(wave_valid):,} test rows")
    print("")
    print("Metrics")
    print(f"MLP         -> MAPE: {metrics['mlp']['mape']:.4f}%")
    if "wave_scaling" in metrics:
        print(f"WaveScaling -> MAPE: {metrics['wave_scaling']['mape']:.4f}%")
    else:
        print("WaveScaling -> No valid rows (check src/tgt transfer columns)")
    print(f"Hybrid      -> MAPE: {metrics['hybrid']['mape']:.4f}%")

    # ========================================================================
    # STEP 11: PER-OPERATION BREAKDOWN (optional)
    # ========================================================================
    """
    Show MAPE for each operation type separately:
    - Conv2D, Linear, MatMul, LSTM each may have different accuracy
    - Helps identify which operations are harder to predict
    """
    if args.report_per_op and "op" in transfer_test.columns:
        print("")
        print("Per-Operation MAPE (Hybrid)")
        op_series = transfer_test["op"].fillna("unknown").astype(str)
        for op_name in sorted(op_series.unique()):
            op_mask = (op_series == op_name).to_numpy()
            if int(op_mask.sum()) < 10:
                continue
            op_metrics = regression_metrics(y_true[op_mask], hybrid_pred[op_mask])
            print(f"{op_name:12s} rows={int(op_mask.sum()):4d} MAPE={op_metrics['mape']:.4f}%")

    # ========================================================================
    # STEP 12: MODEL PROFILE PROXY EVALUATION (optional)
    # ========================================================================
    """
    Evaluate on typical neural network models:
    - ResNet-50: Convolutional neural network
    - Inception-v3: Inception modules (conv + pooling)
    - Transformer: Self-attention layers
    - GNMT: Recurrent neural network
    - DCGAN: Generative adversarial network
    
    Each profile is a mix of operations typical for that architecture.
    Shows how well predictions generalize to real models.
    """
    if args.report_model_profiles and "op" in transfer_test.columns:
        print("")
        print("Model-Profile Proxy MAPE (Hybrid)")
        op_series = transfer_test["op"].fillna("unknown").astype(str)
        profiles = {
            "Linear": {"linear"},
            "ResNet-50": {"conv2d", "linear", "bmm"},
            "Inception-v3": {"conv2d", "linear", "bmm"},
            "Transformer": {"matmul", "bmm", "linear", "attention"},
            "GNMT": {"lstm", "gru", "rnn_vanilla", "matmul", "linear"},
            "DCGAN": {"conv2d", "linear", "bmm"},
        }
        for profile_name, profile_ops in profiles.items():
            profile_mask = op_series.isin(profile_ops).to_numpy()
            if int(profile_mask.sum()) < 10:
                print(f"{profile_name:12s} rows={int(profile_mask.sum()):4d} MAPE=N/A (insufficient rows)")
                continue
            profile_metrics = regression_metrics(y_true[profile_mask], hybrid_pred[profile_mask])
            print(f"{profile_name:12s} rows={int(profile_mask.sum()):4d} MAPE={profile_metrics['mape']:.4f}%")


if __name__ == "__main__":
    main()
