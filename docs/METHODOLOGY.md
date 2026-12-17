# Mathematical & Experimental Methodology

This document formalizes the compression algorithms, hardware-footprint models, statistical evaluation methods, leakage-prevention algorithms, and physical perturbation models implemented in `edge-compress-pipeline`.

---

## 1. Architecture Families & Analytical Resource Model

All structural metrics (`Params`, `MACs`, `Peak Activation SRAM`) are computed on the structural FP32 architecture (`models/profiler.py`, [`profile_model()`](../models/profiler.py)) so that packed quantized module storage (`torch.ao.nn.quantized`) never hides true operator counts.

### 1.1 Multiply-Accumulate Operations (MACs)
- **1D Convolution (`Conv1d`, `IMUNet`)** with input shape $(B, C_{\text{in}}, T_{\text{in}})$, kernel size $K$, output channels $C_{\text{out}}$, groups $G$, and output length $T_{\text{out}}$:
  $$\text{MACs}_{\text{Conv1d}} = C_{\text{out}} \cdot \left(\frac{C_{\text{in}}}{G}\right) \cdot K \cdot T_{\text{out}}$$
- **2D Convolution (`Conv2d`, `EdgeVisionNet`)** with kernel $(K_h, K_w)$ and output spatial dimensions $(H_{\text{out}}, W_{\text{out}})$:
  $$\text{MACs}_{\text{Conv2d}} = C_{\text{out}} \cdot \left(\frac{C_{\text{in}}}{G}\right) \cdot K_h \cdot K_w \cdot H_{\text{out}} \cdot W_{\text{out}}$$
- **Linear Classifier (`Linear`)**:
  $$\text{MACs}_{\text{Linear}} = C_{\text{in}} \cdot C_{\text{out}}$$

> **Convention**: 1 MAC = 2 FLOPs (1 multiply + 1 accumulate). BatchNorm folding eliminates runtime BN operations prior to quantization and export.

### 1.2 Analytical Peak Activation SRAM Arena
For a single-branch sequential network evaluated at batch size $B = 1$, a static ping-pong buffer planner must hold the input tensor and output tensor of the active operator simultaneously:

$$\text{SRAM}_{\text{peak}}(b) = \max_{\ell \in \{1, \dots, L\}} \left( \left(\left|X_\ell\right| + \left|Y_\ell\right|\right) \cdot b \right)$$

where $|X_\ell|$ and $|Y_\ell|$ are element counts of layer $\ell$'s input and output tensors, and $b \in \{4, 2, 1\}$ bytes per element for FP32, FP16, and INT8 activations respectively.

> **Important Scope Note**: $\text{SRAM}_{\text{peak}}$ is an **analytical lower bound** on live tensor buffers. On physical microcontrollers running TensorFlow Lite for Microcontrollers (TFLM), actual `interpreter.arena_used_bytes()` also includes operator scratch buffers (`im2col` / CMSIS-NN / ESP-NN), quantization metadata, and alignment padding.

### 1.3 Training Compute Cost Proxy
For comparative ablation reporting (`eval/run_ablation.py`), training compute is reported alongside measured wall-clock runtime (`train_time_sec`) using the standard forward+backward approximation ($3 \times$ inference FLOPs per sample = $6 \times \text{MACs}$ per sample):

$$\text{GFLOPs}_{\text{train}} = \frac{E \cdot N_{\text{train}} \cdot 6 \cdot \text{MACs}_{\text{student}}}{10^9} + \mathbb{I}_{\text{KD}} \cdot \frac{E \cdot N_{\text{train}} \cdot 2 \cdot \text{MACs}_{\text{teacher}}}{10^9}$$

where $E$ is the number of training epochs, $N_{\text{train}}$ is the training set size, and the second term accounts for the frozen teacher forward pass ($2 \times \text{MACs}_{\text{teacher}}$) when Knowledge Distillation is enabled.

---

## 2. Structured Channel Pruning (`stages/1_prune.py`)

Rather than unstructured zero-masking (which leaves dense shapes and MACs unchanged on MCU/GPU kernels), Stage 1 performs **physical structured channel removal** using `torch-pruning`'s `DependencyGraph` (`MagnitudePruner` with $p$-norm filter importance):

$$I(\mathbf{W}_c) = \|\mathbf{W}_c\|_1 = \sum_{j, \mathbf{k}} |W_{c, j, \mathbf{k}}|$$

### Structural Constraints
1. **Input & Output Protection**: Input sensor/image channels ($C_{\text{in}}$) and final classifier output logits ($K = \text{num\_classes}$) are strictly ignored (`ignored_layers`).
2. **Alignment & Collapse Guards**: Every convolutional layer's surviving channel count $C'_\ell$ satisfies:
   $$C'_\ell \ge \text{min\_channels}, \qquad C'_\ell \equiv 0 \pmod{\text{round\_to}}$$
   guaranteeing SIMD/TensorCore channel alignment and preventing dead layers even at aggressive ratios ($0.80\text{--}0.85$).
3. **Iterative Scheduling**: When `iterative_steps > 1`, channels are removed incrementally across steps rather than in a single shock step.
4. **Live Architecture Persistence**: After pruning, `model.export_architecture_config()` writes the exact surviving channel widths (`arch_config`) and `schema_version` (`"1.0"`) into the checkpoint, which all downstream stages validate via `validate_checkpoint_contract()`.

---

## 3. Recovery Fine-Tuning & Knowledge Distillation (`stages/2_retrain.py`)

Given a pruned student network producing logits $\mathbf{z}_s$ and the frozen unpruned FP32 baseline teacher producing logits $\mathbf{z}_t$, Stage 2 minimizes:

$$\mathcal{L}_{\text{KD}}(\mathbf{z}_s, \mathbf{z}_t, y) = (1 - \alpha)\, \mathcal{L}_{\text{CE}}\!\left(\mathbf{z}_s, y\right) + \alpha\, T^2\, D_{\text{KL}}\!\left(\sigma\!\left(\frac{\mathbf{z}_t}{T}\right) \;\middle\|\; \sigma\!\left(\frac{\mathbf{z}_s}{T}\right)\right)$$

where $\sigma(\cdot)$ is the softmax operator, $T > 0$ is the distillation temperature (default $T = 4.0$), and $\alpha \in [0, 1]$ balances hard labels and soft teacher targets (default $\alpha = 0.5$; setting `distillation.enabled: false` sets $\alpha = 0$ for pure Cross-Entropy recovery). The $T^2$ factor preserves gradient magnitude parity across temperatures (Hinton et al., 2015).

To separate the value of **prune-and-retrain** from simply using a smaller model, the research protocol also trains a **Compact From Scratch (FP32)** model initialized randomly with the exact pruned `arch_config` using the same optimizer, schedule, and epoch budget as Stage 0.

---

## 4. BatchNorm Folding, PTQ Calibration & INT8 QAT (`stages/3_quantize_qat.py`)

### 4.1 Exact Conv + BatchNorm Folding
Before quantization, every `Conv{1,2}d` + `BatchNorm{1,2}d` pair is analytically folded into a single biased convolution (`fuse_modules_qat` / `fuse_model()`, strictly fusing `["conv", "bn"]` without fusing `ReLU6`):

$$\mathbf{W}_{\text{fold}, c} = \frac{\gamma_c}{\sqrt{\sigma_c^2 + \epsilon}}\, \mathbf{W}_c, \qquad b_{\text{fold}, c} = \beta_c + \frac{\gamma_c (b_c - \mu_c)}{\sqrt{\sigma_c^2 + \epsilon}}$$

Export verification asserts zero remaining `BatchNormalization` nodes in all exported ONNX graphs.

### 4.2 Uniform Affine / Symmetric INT8 Quantization
Real-valued tensors $r$ are mapped to signed/unsigned 8-bit integers $q \in [q_{\min}, q_{\max}]$ via scale $S > 0$ and integer zero-point $Z$:

$$q = \text{clip}\!\left(\left\lfloor \frac{r}{S} \right\rceil + Z,\; q_{\min},\; q_{\max}\right), \qquad \hat{r} = S\,(q - Z)$$

- **Weights** use symmetric quantization with $Z = 0$, per channel or per tensor depending on the backend. QNNPACK uses `[-127, 127]`. FBGEMM, x86 and oneDNN use `[-64, 63]` in INT8 storage. The five EuroSAT QAT runs used oneDNN.
- **Activations**: Per-tensor affine quantization calibrated strictly on the held-out `calibration` split (never on `test`).

### 4.3 Spike-Resilient PTQ Calibration (MinMax vs. Histogram / Percentile)
Standard MinMax calibration sets $S_{\text{MinMax}} = (\max(r) - \min(r)) / (q_{\max} - q_{\min})$. In physical IMU streams (impacts, drops) or satellite imagery (specular glint / hot pixels), rare outliers severely inflate $S_{\text{MinMax}}$ and collapse normal signal resolution.

Stage 3 explicitly measures and logs the **scale inflation ratio**:

$$\rho_{\text{inflate}} = \frac{S_{\text{MinMax}}}{S_{\text{robust}}}$$

comparing `MinMaxObserver` against `HistogramObserver` (KL/L2 quantization-error minimization) or percentile clipping (`99.9%` quantile).

### 4.4 Quantization-Aware Training (QAT)
During QAT, fake-quantization nodes apply the Straight-Through Estimator (STE):

$$\frac{\partial \hat{r}}{\partial r} = \begin{cases} 1 & \text{if } q_{\min} \le \left\lfloor r/S \right\rceil + Z \le q_{\max} \\ 0 & \text{otherwise} \end{cases}$$

Running statistics (`BatchNorm`) and activation observers are frozen after `freeze_bn_after_epoch` and `freeze_observer_after_epoch` to prevent late-epoch scale oscillation prior to integer conversion (`torch.ao.quantization.convert`).

---

## 5. Data Leakage Prevention & Split Auditing (`data/`)

### 5.1 Subject-Wise IMU Isolation (UCI-HAR)
Windowed human-activity streams have strong temporal autocorrelation and subject-specific biomechanics. Random window splitting leaks subject identity and overlapping sliding windows into evaluation splits.

- **`official_subject_holdout` (research default for UCI-HAR)**: Locks the 9 official UCI-HAR test subjects (`[2, 4, 9, 10, 12, 13, 18, 20, 24]`, 2,947 windows) strictly into `test`. The remaining 21 official training subjects (7,352 windows) are partitioned disjointly across `train`, `val`, and `calibration`.
- **Runtime Integrity Audit (`verify_imu_split_integrity`)**: Verifies (1) zero subject ID intersection across all four splits, (2) zero cross-split exact window SHA-256 hash matches, and (3) class presence across all splits.
- **Train-Only Standardization**: Per-channel mean $\mu_c$ and standard deviation $\sigma_c$ are fit exclusively on `train` and applied read-only to `val`, `calibration`, and `test`.

### 5.2 Duplicate Detection & Geographic Splitting (EuroSAT)
Satellite image tiles suffer from both near-duplicate patches and spatial autocorrelation between neighboring tiles.

- **Exact + Perceptual Near-Duplicate Grouping (`detect_vision_duplicates`)**:
  1. Computes exact SHA-256 digests over raw `uint8` image bytes.
  2. Computes a 64-bit difference hash (`dHash`: $8 \times 9$ grayscale horizontal-gradient comparisons) and clusters near-duplicates within Hamming distance $d_H \le \tau$ (default $\tau = 2$) using an exact-recall multi-band LSH index (pigeonhole partitioning into $\tau + 1$ bands) combined with Union-Find connected components.
  3. All images within a connected component are locked into the same split.
- **Geographic Group Splitting (`geographic_or_deduplicated` / `geographic_strict`)**:
  - When explicit spatial metadata (`tile_id`, `geo_group`, `region_id`, `utm_zone`, or `lat`/`lon` quantized into grid cells of size `geo_grid_deg`) is supplied in the `.npz` or via `data.geo_metadata_path`, spatial clusters are merged with duplicate clusters via Union-Find before group-stratified splitting.
  - Because the standard Zenodo `EuroSAT_RGB.zip` JPEG release omits GeoTIFF georeferencing metadata, `geographic_or_deduplicated` transparently falls back to deduplicated stratified splitting and records `geo_metadata_available: false` and `geo_split_status: "deduplicated_stratified_fallback"` in `split_audit` (while `geographic_strict` raises an error if spatial metadata is absent).

---

## 6. Validation-Only Model Selection & Statistical Inference (`eval/statistics.py`)

### 6.1 Validation-Only Selection Invariant
- Every training stage (`0_train_base.py`, `2_retrain.py`, `3_quantize_qat.py`) selects its best checkpoint strictly by maximizing **validation** accuracy (`val_loader`).
- In `eval/run_ablation.py`, selection runs independently for each training seed. Candidates meeting the Flash and arena budgets rank first, followed by higher validation Macro-F1, higher validation accuracy and smaller Flash footprint. The [EuroSAT results](BENCHMARK_PROTOCOL.md#eurosat-validation-results) aggregate the selected candidates’ held-out scores across seeds.

### 6.2 Multi-Seed Confidence Intervals & Paired Tests
Across $n \ge 5$ training seeds on identical fixed data splits, metric summaries report sample mean $\bar{x}$, unbiased standard deviation $s$ ($\text{ddof} = 1$), and the two-sided 95% Student-$t$ confidence interval:

$$\text{CI}_{95\%} = \bar{x} \pm t_{0.975,\, n-1}\, \frac{s}{\sqrt{n}}$$

For any two configurations $(A, B)$ evaluated on the same seed set $\{s_1, \dots, s_n\}$, let $d_i = x_{A,i} - x_{B,i}$ be the paired difference:
1. **Paired Student-$t$ Test** (`scipy.stats.ttest_rel`) and 95% CI on $\bar{d}$.
2. **Wilcoxon Signed-Rank Test** (`scipy.stats.wilcoxon`, exact/non-parametric) when $n \ge 5$ and $\exists i : d_i \neq 0$.
3. **Decision rule**. The report uses `paired_difference_detected` when $n \ge 5$, the paired 95% CI excludes zero and the two-sided paired *t* test gives $p < 0.05$. The seven comparisons use unadjusted p-values. Wilcoxon results are reported separately.

In the [EuroSAT ablation](../README.md#eurosat-rgb-five-seed-results), both recovery arms used the same pruned initialization and eight epochs. Adding KD (`alpha=0.5`, `T=4.0`) reduced accuracy on every seed. The paired difference was −0.54 ± 0.25 pp (95% CI [−0.84, −0.23], paired *t* p = 0.0080, Wilcoxon p = 0.0625). This result applies to that schedule and fixed split. The intervals quantify training-seed variation and cannot establish generalization to unseen geographic regions.

---

## 7. Physical-Domain Robustness Perturbations (`eval/robustness.py`)

All robustness perturbations are applied strictly in the **raw physical input domain** on the held-out test split before re-applying the frozen train-fitted `ChannelStandardizer`:

- **IMU Sensor Perturbations (`esp32`)**:
  - *Gaussian sensor noise*: additive $\mathcal{N}(0, (\sigma \cdot s_c)^2)$ scaled per channel.
  - *DC bias drift*: constant per-channel offset sampled in $[-\delta, +\delta] \cdot s_c$.
  - *Axis gain/scale mismatch*: per-channel multiplicative gain $1 + u$, $u \sim \mathcal{U}[-\epsilon, +\epsilon]$.
  - *3D mounting misalignment*: proper SO(3) Rodrigues rotation matrix $\mathbf{R}(\hat{\mathbf{u}}, \theta)$ applied identically to both the 3-axis accelerometer `(ax, ay, az)` and 3-axis gyroscope `(gx, gy, gz)`.
  - *Transient impact spikes*: sparse impulsive outliers injected at probability $p$ with amplitude $\pm 6 s_c$.
  - *Sample dropout*: Bernoulli zeroing of dropped telemetry packets at probability $p$.
- **Vision Radiometric Perturbations (`gpu_sbc`)**:
  - *Brightness shift*, *contrast/atmospheric haze*, *gamma nonlinearity*, *additive radiometric Gaussian noise*, *RGB channel gain mismatch*, and *impulse hot/dead pixels*, all clipped to $[0, 1]$ before train-split standardization.

### Interpreting EuroSAT retention

For each model and seed, divide perturbed Macro-F1 by clean Macro-F1 on the same 1,000 images and multiply by 100. Average these percentages across the five seeds and then equally across 18 conditions. The [robustness results](BENCHMARK_PROTOCOL.md#eurosat-robustness-results) compare aggregate scores. Equal rounded retention does not imply identical predictions or logits.
