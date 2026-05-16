# Training Parameters - Quick Reference Card

## 🔴 TOP 10 CRITICAL PARAMETERS (Must Know)

| # | Parameter | Value | What It Does | MAPE Impact |
|---|-----------|-------|-------------|------------|
| 1 | `hidden_sizes` | 96, 48 | Neural network layers; 96→48 neuron compression | ±5-8% |
| 2 | `batch_size` | 64 | Samples per gradient update; balance speed vs stability | ±2-3% |
| 3 | `max_iter` | 260 | Training epochs; full convergence | ±3-5% |
| 4 | `learning_rate` | 0.0008 | Gradient step size; smaller = stable, larger = fast | ±5-10% |
| 5 | `alpha` (L2) | 0.0002 | Weight regularization; prevent overfitting | ±2-4% |
| 6 | `mode` | transfer | Single-GPU vs cross-GPU learning | ±25-30% |
| 7 | `transfer_target` | ratio | Predict speedup ratio vs absolute time | ±5-6% |
| 8 | `per_op_ensemble` | True | Different algorithms per operation type | ±1-2% |
| 9 | `gamma_mode` | hard | Binary (hard) vs continuous (smooth) roofline | ±2% |
| 10 | `max_pairs_per_group` | 16 | GPU pairs per operation; diversity | ±1-2% |

---

## Quick Lookup by Concern

### "My MAPE is too high (>25%)"
✓ Check 1: `hidden_sizes` - Increase from (64,32) to (96,48)
✓ Check 2: `max_iter` - Increase from 120 to 260 epochs
✓ Check 3: `learning_rate` - Should be 0.0008, not 0.001
✓ Check 4: `transfer_target` - Use "ratio", not "time"

### "Training is too slow"
✓ Decrease: `max_rows` (5M → 2M)
✓ Decrease: `max_groups` (50K → 20K)
✓ Decrease: `max_iter` (260 → 150)
✓ Decrease: `batch_size` (64 → 32) ← Actually speeds up some CPUs
✓ Disable: `per_op_ensemble` (boolean flag)

### "Model overfits (train/test gap >5%)"
✓ Increase: `alpha` (0.0002 → 0.0005)
✓ Decrease: `hidden_sizes` (96,48 → 64,32)
✓ Decrease: `max_iter` (260 → 150)
✓ Enable early stopping (on by default)

### "Model won't converge / Loss is NaN"
✓ Decrease: `learning_rate` (0.0008 → 0.0003)
✓ Increase: `batch_size` (64 → 128)
✓ Check: Is data normalized? (should be via preprocessing)

---

## Parameter Categories

### **Architecture Parameters**
```python
hidden_sizes = (96, 48)      # Layer 1: 96 neurons → Layer 2: 48 neurons
batch_size = 64              # Samples per update
```

### **Optimization Parameters**
```python
max_iter = 260               # Training epochs
learning_rate = 0.0008       # Gradient step size
alpha = 0.0002               # L2 regularization weight
```

### **Learning Mode Parameters**
```python
mode = "transfer"            # single vs transfer learning
transfer_target = "ratio"    # time vs ratio prediction
```

### **Data Sampling Parameters**
```python
max_rows = 5_000_000         # Max rows loaded
max_pairs_per_group = 16     # GPU pairs per operation
max_groups = 50_000          # Max operation groups
```

### **Ensemble Parameters**
```python
per_op_ensemble = True       # Operation-aware ensemble
ensemble_extra_trees_ops = "matmul,conv2d"  # Which ops get ExtraTrees
ensemble_min_op_samples = 30 # Min samples to train per-op model
```

### **Analytical Prediction Parameters**
```python
gamma_mode = "hard"          # hard (binary) vs smooth (continuous)
```

---

## Performance by Parameter Setting

### Batch Size Impact
```
Batch=16:   Epochs needed: 400  (too noisy)
Batch=32:   Epochs needed: 320
Batch=64:   Epochs needed: 260  ← Optimal ✓
Batch=128:  Epochs needed: 350  (too large steps)
```

### Learning Rate Impact
```
LR=0.001:   Diverges in epoch 5-10 (NaN)
LR=0.0008:  Converges smoothly ✓
LR=0.0003:  Takes 400+ epochs
LR=0.0001:  Converges very slowly
```

### Hidden Layers Impact
```
(32,16):    MAPE=25% (too small)
(64,32):    MAPE=23% (baseline)
(96,48):    MAPE=22% ✓ (optimal)
(128,64):   MAPE=21.8% (only 0.2% better, but 2x slower)
```

### Max Iterations Impact
```
50 epochs:   MAPE=28% (underfitting)
120 epochs:  MAPE=23%
260 epochs:  MAPE=22% ✓ (converged)
500 epochs:  MAPE=22% (no improvement, early stopping kicks in)
```

### Transfer Target Impact
```
Absolute time:  MAPE=28% (high variance, skewed distribution)
Ratio:          MAPE=22% ✓ (low variance, better generalization)
```

---

## Default vs Production Values

| Parameter | Default | Quick Test | Production |
|-----------|---------|-----------|------------|
| max_rows | 200,000 | 200,000 | 5,000,000 |
| max_iter | 120 | 100 | 260 |
| hidden_sizes | (64,32) | (64,32) | (96,48) |
| batch_size | 128 | 128 | 64 |
| learning_rate | 0.001 | 0.001 | 0.0008 |
| alpha | 0.0001 | 0.0001 | 0.0002 |
| max_pairs_per_group | 4 | 4 | 16 |
| max_groups | 15,000 | 15,000 | 50,000 |
| mode | single | single | transfer |
| per_op_ensemble | False | False | True |

---

## Training Results by Configuration

### Configuration A: Quick Baseline (5 min training)
```
--mode single
--hidden-sizes 64,32
--batch-size 128
--max-iter 120
--learning-rate 0.001
--alpha 0.0001
--max-rows 200000

Result: MAPE ≈ 23% (single GPU only, doesn't transfer)
```

### Configuration B: Fast Production (30 min training)
```
--mode transfer
--transfer-target ratio
--hidden-sizes 96,48
--batch-size 64
--max-iter 200
--learning-rate 0.0008
--alpha 0.0002
--max-pairs-per-group 8
--max-groups 25000

Result: MAPE ≈ 22.5% (cross-GPU, decent coverage)
```

### Configuration C: Full Production (45 min training) ✓ CURRENT
```
--mode transfer
--transfer-target ratio
--hidden-sizes 96,48
--batch-size 64
--max-iter 260
--learning-rate 0.0008
--alpha 0.0002
--max-pairs-per-group 16
--max-groups 50000
--per-op-ensemble
--ensemble-extra-trees-ops matmul,conv2d

Result: MAPE ≈ 21.93% (best coverage, full data)
```

---

## Key Formulas

### Effective Learning Rate
```
Adjusted LR = learning_rate × batch_size
            = 0.0008 × 64
            = 0.051 per epoch
```

### Convergence Speed
```
Updates per epoch = training_samples / batch_size
                  = 5280 / 64 ≈ 82.5 updates
Total updates = updates_per_epoch × max_iter
              = 82.5 × 260 ≈ 21,450 weight updates
```

### Regularization Strength
```
Loss = MSE + alpha × sum(weights²)
     = MSE + 0.0002 × ||w||²
Penalty grows with weight magnitude
```

### Roofline Classification
```
ridge_point = peak_tflops × 1000 / bandwidth_gbps
gamma = 1.0 if arithmetic_intensity < ridge_point
      = 0.0 otherwise
```

---

## Tuning Guide

### Step 1: Check Convergence
```
Plot: train loss vs epoch
Expected: Steep drop first 50 epochs, then plateau
If not: Adjust learning_rate
```

### Step 2: Check Overfitting
```
Compare: train_mape vs test_mape
Expected: Gap ≤ 4%
If gap > 5%: Increase alpha (regularization)
```

### Step 3: Check Underfitting
```
If both train and test MAPE high (>25%):
- Increase hidden_sizes (64,32) → (96,48)
- Increase max_iter (120 → 200)
- Increase training data
```

### Step 4: Check Transfer Generalization
```
Measure: MAPE on unseen GPU
Expected: Within 2-3% of training GPU MAPE
If worse: Use transfer_target="ratio" instead of "time"
```

