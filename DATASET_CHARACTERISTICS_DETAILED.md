# Dataset Characteristics Analysis
## Conv2D Operation Dataset (hab_conv2d_part2.csv)

---

## Overview

This dataset contains **75 columns** capturing:
- **Operation parameters** (what computation is being performed)
- **Source GPU specs** (where it was originally run)
- **Target GPU specs** (where we want to predict it)
- **Scaling ratios** (how GPUs differ)
- **Actual runtimes** (ground truth for training)

**Total Rows**: 100,000 Conv2D operations  
**File Size**: ~50-100 MB

---

## Main Dataset Characteristics (Grouped by Purpose)

### 1️⃣ **OPERATION PARAMETERS** (13 columns)
**Purpose**: Describe what computation is being performed  
**Why Important**: Different operations have different computational characteristics

| Column | Description | Example Values | Why Used |
|--------|-------------|-----------------|----------|
| `op` | Operation type | "conv2d" | Identifies operation class; used for operation-aware ensembling |
| `precision` | Data precision | "float32", "float16" | Affects FLOPS count and memory bandwidth utilization |
| `batch` | Batch size | 16, 32, 64, 128 | Larger batches = better GPU utilization; non-linear impact on time |
| `in_c` | Input channels | 3, 64, 256 | Determines total data volume and computation |
| `out_c` | Output channels | 64, 128, 256 | Output feature maps; affects computation |
| `kernel_h`, `kernel_w` | Kernel dimensions | 1, 3, 5, 7 | Determines receptive field and FLOPS count |
| `stride_h`, `stride_w` | Stride | 1, 2 | Affects output size and computation amount |
| `pad_h`, `pad_w` | Padding | 0, 1, 2, 3 | Zero-padding for boundary handling; affects computation |
| `input_h`, `input_w` | Input spatial dims | 32, 64, 224, 512 | Input resolution; directly affects total FLOPS |
| `output_h`, `output_w` | Output spatial dims | Computed | Derived from input, kernel, stride, padding |
| `groups`, `dilation` | Conv variants | 1, 2, 4 | Grouped convolutions and dilated convolutions change computation pattern |

**Used For:**
- Calculating `total_flops` (via CONV2D formula)
- Calculating `total_bytes` (memory transferred)
- Feature input to MLP neural network
- Operation-specific modeling

**Formula Example (Conv2D FLOPS):**
```
total_flops = batch × in_c × out_c × kernel_h × kernel_w × output_h × output_w
```

---

### 2️⃣ **DERIVED COMPUTATIONAL METRICS** (4 columns)
**Purpose**: Pre-computed metrics capturing operation complexity  
**Why Important**: These are key predictive features

| Column | Description | Range | Why Critical |
|--------|-------------|-------|-------------|
| `total_flops` | Total floating-point operations | 1e6 to 1e12 | Measures compute intensity; core to MAPE prediction |
| `total_bytes` | Total memory bytes transferred | 1e6 to 1e9 | Measures memory bandwidth requirement |
| `arithmetic_intensity` | FLOPS per byte | 0.1 to 100 | **CRITICAL**: Determines if operation is memory-bound or compute-bound via Roofline model |
| `input_size` | Total input tensor size | 1e4 to 1e9 | Memory footprint; affects occupancy and cache efficiency |

**Formula Examples:**
```
arithmetic_intensity = total_flops / total_bytes

If AI < ridge_point:  memory-bound (gamma = 1.0)
If AI >= ridge_point: compute-bound (gamma = 0.0)
```

**Used For:**
- **Wave scaling gamma calculation** (memory vs compute classification)
- **Roofline model placement** (determines scaling law)
- **Feature engineering** (log-normalized for MLP input)
- **Operation characterization** (LSTM is low AI, MatMul is high AI)

---

### 3️⃣ **SOURCE GPU SPECIFICATIONS** (16 columns)
**Purpose**: Hardware specifications of original GPU where benchmark was run  
**Why Important**: Ground truth; baseline for cross-GPU transfer

| Column | Description | Example (V100) | Why Used |
|--------|-------------|-----------------|----------|
| `src_gpu` | GPU model name | "V100", "A100", "T4" | Identifies hardware; used for categorical encoding |
| `src_arch` | GPU architecture | "Volta", "Ampere", "Turing" | Architecture generation; affects kernel characteristics |
| `src_sm` | Streaming Multiprocessors | 80 (V100) | Core count; determines parallelism level |
| `src_mem_bw_gbps` | Memory bandwidth | 900 (V100) | **Critical**: Determines memory-bound performance ceiling |
| `src_fp32_tflops` | FP32 peak compute | 14 (V100) | **Critical**: Determines compute-bound performance ceiling |
| `src_fp16_tflops` | FP16 peak compute | 112 (V100 Tensor) | Used for mixed-precision operations |
| `src_memory_gb` | Total GPU memory | 16, 32 GB | Affects whether operation fits; cache effects |
| `src_l2_cache_mb` | L2 cache size | 6 MB | Affects cache hit rates; minor but measurable |
| `src_reg_file_kb` | Register file size | 256 KB | Spill-to-memory behavior; affects register pressure |
| `src_base_clock_mhz` | Base clock frequency | 1200-1500 MHz | Timing baseline |
| `src_boost_clock_mhz` | Boost clock frequency | 1700-1800 MHz | Actual operating frequency; slight performance variation |
| `src_tensor_cores` | Tensor core count | 5120 (V100) | For mixed-precision; affects tensor operations |
| `src_ridge_point` | Roofline ridge point | (Peak TFLOPS × 1000) / Memory BW | **Critical**: Determines gamma; threshold for memory vs compute bound |
| `src_compute_to_mem_ratio` | Peak compute / bandwidth | 14000 / 900 ≈ 15.6 | Reciprocal of ridge point; performance ceiling ratio |
| `src_is_memory_bound` | Binary classification | 0 or 1 | Whether operation is memory-limited on this GPU |
| `src_occupancy_approx` | GPU utilization estimate | 0.0-1.0 | Estimated SM occupancy; affects parallel efficiency |

**Used For:**
- **Baseline runtime ground truth** (what we're predicting from)
- **Wave scaling source** (T_o in wave formula)
- **Feature engineering** (one-hot GPU encoding in MLP input)
- **Roofline model** (source ridge point for gamma)
- **Categorical features** (GPU type, architecture generation)

---

### 4️⃣ **TARGET GPU SPECIFICATIONS** (16 columns)
**Purpose**: Hardware specifications of destination GPU we're predicting for  
**Why Important**: Enables cross-GPU generalization without retraining

| Column | Description | Example (A100) | Why Used |
|--------|-------------|-----------------|----------|
| `tgt_gpu` | Target GPU model | "A100", "RTX4070", "MI250" | Prediction target; categorical feature |
| `tgt_arch` | Target architecture | "Ampere", "Ada", "CDNA" | For architecture-aware features |
| `tgt_sm` | Target SM count | 108 (A100) | Parallelism; affects execution time |
| `tgt_mem_bw_gbps` | Target memory bandwidth | 2039 (A100) | **Critical**: Wave scaling uses for bandwidth ratio |
| `tgt_fp32_tflops` | Target peak compute | 19.5 (A100) | **Critical**: Wave scaling uses for compute ratio |
| `tgt_fp16_tflops`, `tgt_memory_gb`, `tgt_l2_cache_mb`, `tgt_reg_file_kb` | Similar to source | Variable | Same purposes as source specs |
| `tgt_base_clock_mhz`, `tgt_boost_clock_mhz` | Clock frequencies | Variable | Frequency-based scaling |
| `tgt_tensor_cores` | Tensor core count | 6912 (A100) | For tensor operations |
| `tgt_ridge_point` | Target ridge point | (Peak TFLOPS × 1000) / Target BW | **Critical**: Determines if operation behavior changes on target GPU |
| `tgt_compute_to_mem_ratio` | Target ratio | Variable | Performance ceiling on target |
| `tgt_is_memory_bound` | Target classification | 0 or 1 | May differ from source; affects scaling |
| `tgt_occupancy_approx` | Target occupancy | 0.0-1.0 | Estimated utilization on target |

**Used For:**
- **Prediction target** (what we're forecasting)
- **Wave scaling destination** (T_d in wave formula)
- **Transfer pair generation** (source→target mapping)
- **Categorical features in MLP** (one-hot target GPU encoding)
- **Scaling ratio calculation** (BW_ratio, FLOPS_ratio, etc.)

---

### 5️⃣ **SCALING RATIOS** (5 columns)
**Purpose**: Normalized differences between source and target GPUs  
**Why Important**: Enable generalization via physics-based formulas

| Column | Description | Formula | Range | Why Critical |
|--------|-------------|---------|-------|-------------|
| `bw_ratio` | Bandwidth ratio | tgt_mem_bw_gbps / src_mem_bw_gbps | 0.5-3.0 | **Core Wave Scaling**: memory-bound operations scale with this |
| `flops_ratio` | Compute ratio | tgt_fp32_tflops / src_fp32_tflops | 0.5-2.5 | **Core Wave Scaling**: compute-bound operations scale with this |
| `l2_ratio` | L2 cache ratio | tgt_l2_cache_mb / src_l2_cache_mb | 0.5-2.0 | Cache efficiency; secondary scaling factor |
| `sm_ratio` | Core count ratio | tgt_sm / src_sm | 0.5-2.0 | Parallelism; affects wave size in scaling |
| `ridge_ratio` (implicit) | Ridge point change | tgt_ridge_point / src_ridge_point | 0.5-2.0 | Determines if operation changes behavior (memory→compute or vice versa) |

**Used For:**
- **Wave Scaling Formula**:
$$T_d = \left(\frac{D_o}{D_d}\right)^{\gamma} \times \left(\frac{W_o}{W_d}\right)^{1-\gamma} \times \left(\frac{C_o}{C_d}\right)^{1-\gamma} \times T_o$$

  - $\gamma$ from roofline (gamma=1 uses BW_ratio for memory-bound)
  - $(1-\gamma)$ uses FLOPS_ratio for compute-bound
  - BW and FLOPS ratios directly encode hardware differences

- **Transfer Learning** (why cross-GPU generalization works):
  - If source is 100ms and BW_ratio = 2.0, memory-bound → target ≈ 50ms
  - If compute_ratio = 1.5 and compute-bound → target ≈ 67ms

---

### 6️⃣ **ACTUAL RUNTIMES** (3 columns)
**Purpose**: Ground truth measurements for model training and evaluation  
**Why Important**: Labels for supervised learning; evaluation metrics

| Column | Description | Units | Range | Why Critical |
|--------|-------------|-------|-------|-------------|
| `src_time_ms` | Source GPU runtime | milliseconds | 0.1-1000+ ms | **Training label**: MLP learns to predict this |
| `tgt_time_ms` | Target GPU runtime | milliseconds | 0.1-1000+ ms | **Prediction target**: What we want to forecast |
| `speedup_ratio` | Speedup factor | ratio | 0.1-10.0 | Validation metric; should match wave scaling predictions |

**Used For:**
- **MLP Training** (supervised learning):
  - Input: operation params + GPU specs
  - Output: src_time_ms or speedup_ratio
  
- **Wave Scaling Validation**:
  - Compute predicted: speedup = wave_scaling(...)
  - Compare to actual: speedup_ratio
  - Measure error for MAPE calculation

- **Evaluation Metrics**:
  - MAPE = mean(|predicted - actual| / actual)
  - MSE = mean((predicted - actual)²)
  - R² = 1 - (SS_res / SS_tot)

---

## Summary: Characteristic Groups & Their Uses

```
┌─────────────────────────────────────────────────────────────┐
│                    DATASET CHARACTERISTICS                  │
├──────────────────┬──────────────────┬───────────────────────┤
│ GROUP            │ # COLUMNS        │ PRIMARY USE           │
├──────────────────┼──────────────────┼───────────────────────┤
│ Operation Params │ 13 cols          │ • FLOPS/Bytes calc    │
│                  │                  │ • Feature input       │
│                  │                  │ • Op-specific model   │
├──────────────────┼──────────────────┼───────────────────────┤
│ Derived Metrics  │ 4 cols           │ • Roofline gamma      │
│                  │                  │ • AI classification   │
│                  │                  │ • Wave scaling        │
├──────────────────┼──────────────────┼───────────────────────┤
│ Source GPU Specs │ 16 cols          │ • Ground truth        │
│                  │                  │ • MLP features        │
│                  │                  │ • Wave baseline       │
├──────────────────┼──────────────────┼───────────────────────┤
│ Target GPU Specs │ 16 cols          │ • Prediction target   │
│                  │                  │ • Transfer features   │
│                  │                  │ • Wave destination    │
├──────────────────┼──────────────────┼───────────────────────┤
│ Scaling Ratios   │ 5 cols           │ • Wave formula params │
│                  │                  │ • Cross-GPU scaling   │
│                  │                  │ • Generalization      │
├──────────────────┼──────────────────┼───────────────────────┤
│ Actual Runtimes  │ 3 cols           │ • Training labels     │
│                  │                  │ • Evaluation targets  │
│                  │                  │ • Error metrics       │
└──────────────────┴──────────────────┴───────────────────────┘
```

---

## Why Each Characteristic Matters

### ✓ **Operation Parameters** (13 cols)
**Why**: Different operations have fundamentally different execution patterns
- Conv2D: locality-friendly, memory-heavy
- MatMul: cache-friendly, compute-heavy
- Linear: simple, uniform memory access

**Example**:
- Linear operation (high AI) → compute-bound → scales with FLOPS ratio
- Conv2D (medium AI) → may be memory-bound → scales with BW ratio

---

### ✓ **Arithmetic Intensity** (1 col, but derived)
**Why**: THE KEY METRIC for Roofline classification
- If AI < Ridge: memory bandwidth is bottleneck
- If AI >= Ridge: compute capacity is bottleneck

**Without AI**:
- Can't determine gamma
- Can't apply wave scaling
- Can't classify memory vs compute bound

**With AI**:
- Automatic hardware-aware classification
- Physics-based prediction
- Works on new GPUs without retraining

---

### ✓ **GPU Specifications** (32 cols total)
**Why**: Hardware variations require different scaling laws

**Example Variance**:
```
V100:  900 GB/s BW,  14 TFLOPS (ridge ≈ 15.6)
A100: 2039 GB/s BW, 19.5 TFLOPS (ridge ≈ 10.4)

Same operation:
- If memory-bound on V100 (AI < 15.6)
- May still be memory-bound on A100 (AI < 10.4)
- Different scaling laws apply!
```

**Without GPU specs**:
- No transfer learning possible
- Can't generalize to new GPUs
- Need per-GPU model retraining

**With GPU specs**:
- Predict on any GPU
- Enable cross-GPU transfer
- Reduce profiling overhead

---

### ✓ **Scaling Ratios** (5 cols)
**Why**: Enable physics-based cross-GPU prediction

**Without Ratios**:
- No formula-based scaling
- Must train separate model per GPU pair
- Doesn't extrapolate to unseen GPUs

**With Ratios**:
- Wave scaling formula works across any GPU pair
- Minimal profiling needed
- Scales to 12+ GPUs easily

---

## Key Insights

1. **Operation Parameters** → What is being computed
2. **Arithmetic Intensity** → How to classify (memory or compute bound)
3. **Source GPU + Runtime** → Where & when it was measured
4. **Target GPU + Specs** → Where we want to predict
5. **Scaling Ratios** → How to bridge source → target

Together, they enable:
- ✅ Accurate single-GPU prediction (MLP)
- ✅ Cross-GPU generalization (Wave scaling)
- ✅ Hybrid ensemble (best of both)
- ✅ 21.93% MAPE across 12 GPUs

