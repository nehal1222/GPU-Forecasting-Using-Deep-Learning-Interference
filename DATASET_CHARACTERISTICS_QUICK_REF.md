# Dataset Characteristics - Quick Reference Table

## Summary Table: All 75 Columns Organized by Purpose

| Category | # Cols | Column Names | What It Describes | Why Used |
|----------|--------|--------------|-------------------|----------|
| **Operation Params** | 13 | `op`, `precision`, `batch`, `in_c`, `out_c`, `kernel_h`, `kernel_w`, `stride_h`, `stride_w`, `pad_h`, `pad_w`, `input_h`, `input_w`, `output_h`, `output_w`, `groups`, `dilation` | What computation: which operation type, batch size, tensor dimensions, kernel properties | • Calculates total FLOPS/bytes • MLP input features • Identifies operation type for ensemble selection |
| **Derived Metrics** | 4 | `total_flops`, `total_bytes`, `arithmetic_intensity`, `input_size` | Pre-computed operation complexity | • Roofline classification (γ calculation) • Wave scaling parameters • Feature normalization |
| **Source GPU** | 16 | `src_gpu`, `src_arch`, `src_sm`, `src_mem_bw_gbps`, `src_fp32_tflops`, `src_fp16_tflops`, `src_memory_gb`, `src_l2_cache_mb`, `src_reg_file_kb`, `src_base_clock_mhz`, `src_boost_clock_mhz`, `src_tensor_cores`, `src_ridge_point`, `src_compute_to_mem_ratio`, `src_is_memory_bound`, `src_occupancy_approx` | Source GPU hardware specs & characteristics | • Ground truth baseline • Wave scaling source (T_o) • MLP categorical features • Roofline calculation |
| **Target GPU** | 16 | `tgt_gpu`, `tgt_arch`, `tgt_sm`, `tgt_mem_bw_gbps`, `tgt_fp32_tflops`, `tgt_fp16_tflops`, `tgt_memory_gb`, `tgt_l2_cache_mb`, `tgt_reg_file_kb`, `tgt_base_clock_mhz`, `tgt_boost_clock_mhz`, `tgt_tensor_cores`, `tgt_ridge_point`, `tgt_compute_to_mem_ratio`, `tgt_is_memory_bound`, `tgt_occupancy_approx` | Target GPU hardware specs & characteristics | • Prediction target • Wave scaling destination (T_d) • Transfer pair identification • MLP features |
| **Scaling Ratios** | 5 | `bw_ratio`, `flops_ratio`, `l2_ratio`, `sm_ratio` | Normalized hardware differences (target/source) | • Wave scaling formula coefficients • Cross-GPU generalization • Memory vs compute scaling |
| **Runtimes (Labels)** | 3 | `src_time_ms`, `tgt_time_ms`, `speedup_ratio` | Actual measured execution times | • MLP training labels • Prediction targets • MAPE/error calculation |
| **TOTAL** | **75** | | | |

---

## Most Critical Characteristics (Core to Algorithm)

### 🔴 **Top 5 Most Important**

| Rank | Characteristic | Why Critical | Used In |
|------|-----------------|-------------|---------|
| 1 | `arithmetic_intensity` | Determines roofline classification: memory-bound (γ=1) vs compute-bound (γ=0) | Roofline model, wave scaling gamma |
| 2 | `src_ridge_point` | Threshold for classifying operation type on source GPU | Gamma calculation for wave scaling |
| 3 | `bw_ratio` & `flops_ratio` | Enable cross-GPU scaling via wave formula | Wave scaling prediction |
| 4 | `src_time_ms` | Ground truth label for training MLP | Supervised learning target |
| 5 | `tgt_gpu` (categorical) | Identifies prediction target GPU | Transfer pair creation, feature encoding |

---

## Characteristic Usage by Component

### MLP Neural Network Inputs (Learning-Based)
**~20-25 features after encoding:**
- Operation parameters (13): batch, kernel_h, kernel_w, stride, pad, input_h, input_w, in_c, out_c, etc.
- GPU one-hot encoding: `tgt_gpu` → 12 binary features
- GPU numeric: `tgt_mem_bw_gbps`, `tgt_fp32_tflops`, `tgt_sm`
- Derived: `arithmetic_intensity` (log-normalized)

**Output**: Predicted `tgt_time_ms`

---

### Wave Scaling Formula (Analytical)
**Required inputs:**
- `src_time_ms` → baseline time
- `arithmetic_intensity` → determine γ
- `tgt_ridge_point` / `src_ridge_point` → classify memory/compute
- `bw_ratio` → memory-bound scaling (if γ=1)
- `flops_ratio` → compute-bound scaling (if γ=0)

**Formula**:
$$T_d = \left(\frac{D_o}{D_d}\right)^{\gamma} \times \left(\frac{W_o}{W_d}\right)^{1-\gamma} \times \left(\frac{C_o}{C_d}\right)^{1-\gamma} \times T_o$$

Where:
- $\gamma$ = 1 if AI < ridge, else 0
- Bandwidth ratio ≈ inverse of bw_ratio
- FLOPS ratio ≈ flops_ratio

---

### Hybrid Ensemble
**MLP Output + Wave Output:**
$$\text{Prediction} = \alpha \times MLP + (1-\alpha) \times Wave$$

- **α** auto-optimized via validation data
- MLP captures learned patterns
- Wave provides generalization
- Combines both strengths

---

## Data Flow: From Raw CSV to Prediction

```
Raw CSV (75 columns)
    ↓
Operation Params (13) → Calculate total_flops, total_bytes
    ↓
Arithmetic Intensity (1) → Roofline classification
    ↓
Ridge Points (2) → Determine γ (memory vs compute)
    ↓
Scaling Ratios (5) → Encode hardware differences
    ↓
┌─────────────────────────────────────────┐
│  SPLIT: MLP PATH vs WAVE PATH          │
├─────────────────────────────────────────┤
│ MLP PATH (Learning):                   │
│  • Input: Op params + GPU specs        │
│  • Process: Neural network             │
│  • Output: Predicted time              │
│                                         │
│ WAVE PATH (Analytical):                │
│  • Input: src_time, γ, ratios          │
│  • Process: Wave scaling formula       │
│  • Output: Predicted time              │
├─────────────────────────────────────────┤
│ Weighted Blend (α × MLP + (1-α) × Wave)│
└─────────────────────────────────────────┘
    ↓
Final Prediction: tgt_time_ms
    ↓
Error Calculation: |predicted - actual| / actual × 100% = MAPE
```

---

## Why Each Column Group Matters

### **Operation Parameters** ← "What are we computing?"
- Defines problem space
- No two Conv2D operations identical
- Batch size, kernel size, resolution → different workloads
- **Without them**: No ability to differentiate operations

### **Derived Metrics** ← "What type of operation is this?"
- `arithmetic_intensity` is the KEY
- Roofline model depends entirely on AI
- Determines which scaling law applies
- **Without them**: Can't classify memory vs compute bound

### **GPU Specifications** ← "On what hardware?"
- Hardware differences are massive (60-100x in bandwidth)
- Ridge point changes across GPUs
- Occupancy varies with SM count
- **Without them**: Can't do cross-GPU prediction

### **Scaling Ratios** ← "How do the GPUs differ?"
- Bridges source and target
- Encodes hardware advantages/disadvantages
- Enables physics-based formula
- **Without them**: Ratios must be computed every prediction (redundant)

### **Runtimes** ← "Ground truth"
- Trains MLP
- Validates wave scaling
- Calculates MAPE
- **Without them**: No labels for supervised learning

---

## Column Count Breakdown

```
Operation Characteristics:
  ├─ Raw operation params ............ 13 cols
  ├─ Derived metrics ................ 4 cols
  └─ Subtotal: 17 cols → "What"

GPU Characteristics:
  ├─ Source GPU specs ............... 16 cols
  ├─ Target GPU specs ............... 16 cols
  ├─ Scaling ratios ................. 5 cols
  └─ Subtotal: 37 cols → "Where/How"

Ground Truth & Targets:
  └─ Runtime measurements ........... 3 cols → "When"

TOTAL: 17 + 37 + 3 = 57 cols (actual: 75 with some intermediate derived cols)
```

---

## Information Content per Column Group

| Group | Info Type | # Cols | Redundancy | Why Kept |
|-------|-----------|--------|-----------|----------|
| Operation | Deterministic | 13 | None | Essential for FLOPS/bytes |
| Derived Metrics | Computed | 4 | Can recalculate | Pre-computed for convenience |
| Source GPU | Hardware specs | 16 | Ridge point computable | Pre-computed from specs |
| Target GPU | Hardware specs | 16 | Ridge point computable | Pre-computed from specs |
| Scaling Ratios | Derived | 5 | Can recalculate | Pre-computed for wave formula |
| Runtimes | Measured | 3 | No redundancy | Ground truth - cannot compute |

**Conclusion**: Most columns are either essential or pre-computed for efficiency. Runtimes are the only irreplaceable data.

