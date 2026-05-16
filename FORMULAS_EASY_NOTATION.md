# All Formulas Used in Habitat-Lite GPU Runtime Prediction

## 1. ROOFLINE MODEL FORMULAS

### Ridge Point (RP)
```
RP = (Peak_FLOPS × 1000) / Memory_Bandwidth_GBps
```
- **Peak_FLOPS**: GPU peak compute (TFlops)
- **Memory_Bandwidth_GBps**: GPU memory bandwidth (GB/s)
- **Output**: Ridge point in FLOP/Byte
- **Example**: (82.6 TFlops × 1000) / 2000 GBps = 41.3 FLOP/Byte

---

### Gamma (γ) - Hard Mode (Used in Project)
```
γ = 1  if AI < RP  (Memory-Bound)
γ = 0  if AI ≥ RP  (Compute-Bound)
```
- **AI**: Arithmetic Intensity (FLOP/Byte)
- **RP**: Ridge Point
- **Output**: 0 or 1 classification
- **Your dataset**: 88% compute-bound (γ=0), 12% memory-bound (γ=1)

---

### Gamma (γ) - Smooth Mode (Alternative)
```
γ = RP / (AI + RP)
```
- **Output**: Continuous value between 0 and 1
- **Not used** in your project (hard mode is default)

---

## 2. WAVE SCALING FORMULA

### Core Wave Scaling
```
T_predicted = (BW_ratio)^γ × (Wave_ratio)^(1-γ) × (Clock_ratio)^(1-γ) × T_source
```

**Where:**
- **T_source** = Source GPU runtime (source time in ms)
- **T_predicted** = Predicted target GPU runtime (ms)

#### Component 1: Bandwidth Ratio
```
BW_ratio = Source_Bandwidth / Target_Bandwidth
```
- Range in dataset: 0.14 to 6.94x

#### Component 2: Wave Ratio
```
Wave_ratio = Source_Wave_Size / Target_Wave_Size
```
- **Wave_Size** = SM_count × Occupancy × Blocks_Per_SM
- Default: blocks_per_sm = 4

#### Component 3: Clock Ratio
```
Clock_ratio = Source_Clock_MHz / Target_Clock_MHz
```
- Accounts for clock frequency differences

---

## 3. MLP NEURAL NETWORK

### Architecture
```
Input Layer     → 20 features
  ↓
Hidden Layer 1  → 96 neurons (ReLU activation)
  ↓
Hidden Layer 2  → 48 neurons (ReLU activation)
  ↓
Output Layer    → 1 neuron (Linear activation)
```

### Forward Pass (Simplified)
```
h1 = ReLU(W1 · X + b1)
h2 = ReLU(W2 · h1 + b2)
T_mlp = W3 · h2 + b3
```

- **X**: Input features (20 dims)
- **W1, W2, W3**: Weight matrices
- **b1, b2, b3**: Bias vectors
- **ReLU(z)** = max(0, z)
- **T_mlp**: Predicted time (ms)

### Loss Function (Training)
```
Loss = Mean_Squared_Error(T_predicted, T_actual)
     = (1/N) × Σ(T_predicted - T_actual)²
```

---

## 4. HYBRID MODEL

### Hybrid Prediction Formula
```
T_hybrid = α × T_mlp + (1 - α) × T_wave
```

**Current values:**
- **α = 0.5** (equal weight to both)
- **T_mlp**: MLP prediction
- **T_wave**: Wave scaling prediction

### Why Hybrid Works
```
Performance improvement = (T_mlp error + T_wave error) / 2
```
- **MLP alone**: 15-20% MAPE (but fails on new GPU)
- **Wave alone**: 78.98% MAPE (physics-based, less accurate on seen GPUs)
- **Hybrid**: 21.93% MAPE (best of both worlds)

---

## 5. INPUT FEATURES (20 TOTAL)

### Operation Features (13)
```
batch_size
kernel_h, kernel_w
stride_h, stride_w
padding_h, padding_w
input_h, input_w, input_c
total_flops
arithmetic_intensity
input_size_bytes
```

### Single GPU Features (7)
```
mem_bw_gbps (Memory Bandwidth)
peak_tflops (Peak Compute)
ridge_point (RP)
memory_gb
l2_cache_mb
sm_count (Streaming Multiprocessors)
boost_clock_mhz
```

---

## 6. SPEEDUP RATIO (Alternative Target)

### Why Use Ratio Instead of Absolute Time
```
Speedup_Ratio = T_target / T_source
```
- **Range**: 0.5 to 2.5 (much more uniform)
- **Time range**: 0.1ms to 1000ms (highly skewed)
- **Benefit**: Ratio has normal distribution → easier for MLP to learn

---

## 7. REGULARIZATION

### L2 Regularization (MLP Training)
```
Total_Loss = MSE_Loss + α × Σ(W²)
```
- **α = 0.0002** (L2 penalty coefficient)
- **Purpose**: Prevent overfitting to specific GPU
- **Chosen based on**: 6.94x hardware variance

---

## 8. ARITHMETIC INTENSITY CALCULATION

### AI (FLOP/Byte)
```
AI = Total_FLOPS / Total_BYTES
```

**Example Conv2D:**
```
Total_FLOPS = batch × h_out × w_out × k_h × k_w × c_in × c_out × 2
Total_BYTES = (batch × h_in × w_in × c_in + batch × h_out × w_out × c_out) × 4 bytes
AI = FLOPS / BYTES
```

---

## 9. RIDGE POINT CLASSIFICATION

### Memory vs Compute Classification
```
if AI < RP:
    Operation is MEMORY-BOUND (γ = 1)
    Sensitive to bandwidth improvements
else:
    Operation is COMPUTE-BOUND (γ = 0)
    Sensitive to compute improvements
```

**Your dataset:**
- Memory-bound: 12,113 ops (12.1%)
- Compute-bound: 87,887 ops (87.9%)

---

## SUMMARY TABLE

| Component | Formula | Output |
|-----------|---------|--------|
| **Ridge Point** | (Peak_TFLOPS × 1000) / BW_GBps | FLOP/Byte |
| **Gamma (Hard)** | 0 or 1 based on AI < RP | Binary classification |
| **Wave Scaling** | BW_ratio^γ × Wave_ratio^(1-γ) × Clock_ratio^(1-γ) × T_src | Runtime (ms) |
| **MLP** | ReLU chain: 20→96→48→1 | Runtime (ms) |
| **Hybrid** | 0.5 × MLP + 0.5 × Wave | Runtime (ms) |
| **AI** | Total_FLOPS / Total_BYTES | FLOP/Byte |

---

## EXAMPLE CALCULATION

**Scenario**: Conv2D on A100→T4, batch=64, kernel=3×3

**Step 1: Calculate Ridge Points**
```
A100: RP = (82.6 × 1000) / 2000 = 41.3 FLOP/Byte
T4:   RP = (8.1 × 1000) / 300 = 27 FLOP/Byte
```

**Step 2: Calculate AI**
```
AI = 5.68e12 FLOPS / 2.5e10 BYTES = 227.2 FLOP/Byte
```

**Step 3: Determine Gamma**
```
AI (227.2) > A100_RP (41.3) → γ = 0 (Compute-Bound)
AI (227.2) > T4_RP (27) → γ = 0 (Compute-Bound)
```

**Step 4: Wave Scaling**
```
BW_ratio = 2000 / 300 = 6.67
Wave_ratio = 108 / 40 = 2.7
Clock_ratio = 1950 / 1500 = 1.3

T_wave = 6.67^0 × 2.7^1 × 1.3^1 × 50ms
       = 1 × 2.7 × 1.3 × 50
       = 175.5 ms
```

**Step 5: MLP Prediction** (from neural network)
```
T_mlp = 172 ms
```

**Step 6: Hybrid Blend**
```
T_hybrid = 0.5 × 172 + 0.5 × 175.5
         = 173.75 ms
```

---

## KEY PARAMETERS

| Parameter | Value | Purpose |
|-----------|-------|---------|
| Hidden layer 1 | 96 neurons | Learns operation complexity |
| Hidden layer 2 | 48 neurons | Learns hardware interactions |
| L2 alpha | 0.0002 | Regularization strength |
| Batch size | 64 | Training efficiency |
| Learning rate | 0.0008 | Gradient descent step size |
| Max iterations | 260 | Training convergence |
| Hybrid alpha | 0.5 | MLP vs Wave weighting |
| Gamma mode | hard | Memory vs compute classification |

