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

- **`official_subject_holdout` (standard and research profiles for UCI-HAR)**: Locks the 9 official UCI-HAR test subjects (`[2, 4, 9, 10, 12, 13, 18, 20, 24]`, 2,947 windows) strictly into `test`. The remaining 21 official training subjects (7,352 windows) are partitioned disjointly across `train`, `val`, and `calibration`.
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
- In `eval/run_ablation.py`, only eligible exports enter the per-seed ranking by validation Macro-F1, validation accuracy and smaller model payload. Missing required evidence blocks selection. See [current selection rules](INTEGRITY_GATES.md) and the [historical EuroSAT results](BENCHMARK_PROTOCOL.md#eurosat-validation-results).

### 6.2 Paired inference on a fixed split

The `paired-v2` protocol in [eval/research.py](../eval/research.py) applies to new ablations. The historical RC1 comparisons used unadjusted tests. The new families were chosen after those results were public and cannot provide retroactive confirmation.

Each observation is one matched training seed. For each endpoint, subtract the reference score from the candidate score in percentage points before averaging. A two-sided paired Student *t* interval uses the mean difference plus or minus the 97.5th percentile of the *t* distribution with $n-1$ degrees of freedom times $s_d / \sqrt{n}$. The sample SD uses $n-1$ in the denominator. The standardized paired effect is Cohen's $d_z = \bar d / s_d$. Invert the noncentral *t* CDF at the observed statistic and divide the noncentrality bounds by $\sqrt n$ for its 95% interval. Intervals are pointwise. Estimates retain full precision for decisions. Normality of the seed differences is difficult to assess with five runs.

- **Primary family per dataset and study.** Accuracy measures the fraction of correct decisions under observed class frequencies. The two engineering decisions are whether to add a teacher to CE recovery and whether to fine-tune after calibration. Compare KD with CE from the same pruned parent and QAT with PTQ from the same recovered parent using the configured observer family. For MinMax, QAT uses MovingAverageMinMaxObserver and PTQ uses MinMaxObserver. The supplementary observer contrast then compares Histogram with MinMax. These contrasts include extra compute. Macro-F1 weights classes equally and exposes minority-class failures.
- **Exploratory family.** All remaining accuracy contrasts and all Macro-F1 contrasts. This gives 12 exploratory tests with the eight-arm design and six when scratch training is omitted. Results generate hypotheses.
- **Multiplicity.** Sort the planned family's raw two-sided *t* probabilities in ascending order. At rank $i$ starting at 1, multiply by $m-i+1$, take the running maximum, then cap at 1. Undefined tests retain a slot in $m$ and a null result. Apply Holm separately to the Wilcoxon sensitivity tests in each family. Report Wilcoxon only for at least five nonzero differences. It cannot replace a failed primary test. There is no study-wide error guarantee across different families, datasets or repeated experiments.
- **Decisions.** A reported difference requires at least five paired seeds, a 95% paired interval excluding zero and Holm-adjusted *p* below the planned `research.alpha` (default and maximum 0.05). The same alpha governs raw and adjusted decisions. For all paired tests, differences within four float64 machine epsilons times the larger of unity and the largest absolute input score are zero. A range within that tolerance counts as constant. With five nonzero pairs even a unanimous sign gives a two-sided exact signed-rank probability of 0.0625. Small panels are descriptive. A singleton has no sample SD or interval. Constant paired differences have no estimable *t* statistic, *t* interval or standardized effect. Undefined values and unavailable numerical bounds are JSON null. A non-significant difference never establishes equivalence.

### 6.3 Practical margins

Both metrics reward higher scores. Before evaluation, justify any positive endpoint-specific margin $M$ in percentage points using the application's acceptable loss. There is no default. Equivalence uses two one-sided paired tests against $-M$ and $+M$. The raw *p* is the larger one-sided *p*. At α = 0.05 both bounds of the 90% two-sided interval must be strictly inside the margins. Non-inferiority requires the one-sided 95% lower bound to exceed $-M$. Within each test kind, Holm corrects all declared endpoints together. At other levels the pointwise confidence levels are 1 − 2α and 1 − α respectively. Either statistical criterion also requires five or more seeds, estimable variance and adjusted *p* below α. A margin should come from a tolerable operational cost, for example an approved maximum number of additional wrong decisions per thousand for accuracy. Macro-F1 needs its own class-sensitive justification. Record that reasoning in `research.margin_rationale` and the external registration. A statistical flag alone cannot authorize a claim. An unestablished claim is inconclusive.

### 6.4 Held-out subject uncertainty

The seed intervals condition on a fixed dataset and split. Repeated predictions on one subject do not create more independent subjects. For UCI-HAR, after selection, align the actual ordered held-out labels and eager predictions with the dataset's subject IDs. Store one confusion matrix per subject, arm and seed. These counts suffice to recompute accuracy and Macro-F1 while keeping individual predictions and identifiers out of the compact report.

Draw as many subjects as observed, with replacement, 5,000 times using NumPy seed 1729. Each draw uses the same subject multiplicities for all arms and seeds. Sum whole-subject matrices, recompute window-weighted accuracy and fixed-class Macro-F1 per seed, then average over the fixed seeds. Absent classes contribute zero F1. Paired effects subtract scores within each draw. Report 2.5th and 97.5th percentiles. Fewer than two subjects or missing predictions leave subject inference pending. Degenerate draws have null bounds.

These intervals describe sensitivity to the sampled people conditional on trained models. Nine held-out subjects give limited resolution. They exclude training variation, new acquisition conditions and geographic generalization. EuroSAT lacks the subject clusters required by this estimator. Neither pooled confusion matrices nor seed summaries recover the original clustering.

---

## 7. Physical-Domain Robustness Perturbations (`eval/robustness.py`)

These simulations invert training standardization, perturb raw units and restore the fixed transform. Use validation for diagnosis and selection. Reserve test for final evaluation. The historical test panels below predate stratified sampling.

- **IMU Sensor Perturbations (`esp32`)**:
  - *Gaussian sensor noise*: additive $\mathcal{N}(0, (\sigma \cdot s_c)^2)$ scaled per channel.
  - *Bias drift* combines a Gaussian per-channel offset with a linear ramp. The slope SD is half the offset SD, both scaled by the channel training SD.
  - *Axis gain/scale mismatch*: per-channel multiplicative gain $1 + u$, $u \sim \mathcal{U}[-\epsilon, +\epsilon]$.
  - *3D mounting misalignment*: proper SO(3) Rodrigues rotation matrix $\mathbf{R}(\hat{\mathbf{u}}, \theta)$ applied identically to both the 3-axis accelerometer `(ax, ay, az)` and 3-axis gyroscope `(gx, gy, gz)`.
  - *Transient impact spikes* add an impulse of ±5 training SDs at each randomly chosen channel and time, with severity specifying the count per window. Sample distinct channel-time positions without replacement. Larger counts extend the same signed prefix in every window.
  - *Sample dropout* uses one independent Bernoulli event per timestamp across all axes. Fill the entire missing prefix with raw zeros, then hold the last observed packet. This simulates isolated losses and chance runs of losses. It does not model correlated radio outages.
- **Vision Radiometric Perturbations (`gpu_sbc`)**:
  - *Brightness shift*, *contrast/atmospheric haze*, *gamma nonlinearity*, *additive radiometric Gaussian noise*, *RGB channel gain mismatch*, and *impulse hot/dead pixels*, all clipped to $[0, 1]$ before train-split standardization.

### Interpreting EuroSAT retention

For each model and seed, divide perturbed Macro-F1 by clean Macro-F1 on the same 1,000 images and multiply by 100. Average these percentages across the five seeds and then equally across 18 conditions. The [robustness results](BENCHMARK_PROTOCOL.md#eurosat-robustness-results) compare aggregate scores. Equal rounded retention does not imply identical predictions or logits.

### Prospective simulations

Use the split digest and zero-based row indices together as sample IDs. When capped, allocate class quotas proportionally with at least one per observed class. Shuffle within strata and cycle through subjects within each class where IDs exist. A cap below the number of classes fails. The full split retains dataset order. The report includes observed class counts, subject coverage, frozen preprocessing, training seeds and artifact digests.

Each sampled window contributes once to the confusion matrix. Subjects with more sampled windows have more influence. Round-robin allocation improves coverage while preserving this window-level estimand. The severity grid tests responses from mild perturbation to failure. It has no empirical frequency weights or field calibration. For example, σ = 0.10 adds Gaussian noise with SD 25.5 on an 8-bit image before clipping. At synthetic values outside [0,1], clipping itself introduces a change.

Draw seeds are independent of sampling and training. Reuse a draw across models and severities in the same family. Average draws within each training seed before computing paired Macro-F1 differences against clean performance. Adjust the panel of model-by-condition contrasts together with Holm. Student-t intervals reflect training variability conditional on these samples and perturbations. They exclude geographic, subject-population and physical-device uncertainty. Inspect per-draw confusion matrices, class metrics and runtime agreement. A zero clean denominator makes retention undefined.

Report the equal-cell average of per-seed retention alongside each family's mean and the worst scheduled mean Macro-F1 and retention. Families with more severities contribute more to the overall mean. Worst case refers only to the scheduled cells. Use disjoint `--confirmation-seeds` to repeat the locked panel. This gives another simulation on the same windows, analyzed separately. Pooling draws as extra training seeds would understate uncertainty.

### Adaptive screen

`eval.adaptive` compares one pruned geometry, initialized from the pruned checkpoint or from scratch, with and without training augmentation. Each uses CE and the four KD pairs from α ∈ {0.25, 0.5} and T ∈ {2, 4}. All 20 arms reset training order. A training sample receives identity or one transform with the label held fixed. This is a label-preservation assumption to check on domain data.

- Vision uses brightness ±0.04, contrast ±12%, noise σ = 0.015, channel gain ±8% and reflected translations up to one pixel.
- IMU uses bias SD 0.1, 5° rotation around a random axis, noise SD 0.08, one spike, axis gain ±8%, dropout probability 0.03 and ±10% interval jitter before endpoint normalization. All axes share a monotone interpolation grid. Bias and noise amplitudes are in training SD units.

Require both full validation accuracy and Macro-F1 within the explicit loss limit relative to the original FP32 model. Rank by equal-weight mean stress Macro-F1 on up to 128 fixed validation samples. Prefer fewer added operations and lower training cost on exact ties. Compare MinMax, Histogram, Percentile PTQ and QAT on the chosen recovery. Evaluate per-channel Histogram eagerly where supported and vision FP16 when export gates pass. Only feasible LiteRT or ORT INT8 exports with a qualified parent can win. Diagnostic compression after failed recovery cannot win.

The adaptive plan fixes three panels before fitting. Only the original mild panel affects selection. After ranking, score all recoveries and available deployment graphs on fresh draws at identical severities and on a second panel using the middle severity of every benchmark family. The shifted panel changes the stress distribution. Only the same-severity gap measures sensitivity to the original random draw. Neither comparison estimates generalization to new samples. Ten paired augmentation controls match initialization path, geometry, KD settings, epochs, training order and estimated model FLOPs. Augmentation overhead can differ.

Standalone cost includes baseline training for pruning and teachers, assumes a known compact geometry for scratch CE, and estimates six FLOPs per training MAC plus two per teacher forward MAC. QAT adds epochs. Search totals count the shared base once and add all recovery and QAT training, including losing candidates. The FLOP estimate excludes calibration, preprocessing and export. Wall-clock training stages include their validation and setup. Search time also includes pruning, calibration, diagnostics, exports and ranking. End-to-end time includes post-selection probes through report assembly. Ablation summaries sum completed per-seed validation searches, excluding interruptions, shared data setup and final scoring. These budgets differ. Selection remains provisional pending independent replication and target qualification.

### Spatial separation

Provide `data.geo_metadata_path` as JSON containing `dataset_sha256` of the ordered dataset file, `epsg` for a single projected WGS84 UTM zone, nonnegative `separation_m` and `footprints_m` in dataset order, each [xmin, ymin, xmax, ymax] in metres. Verify coordinates upstream. No reprojection occurs. Group rectangles whose minimum Euclidean distance is at most the margin, including overlaps and touching edges. Merge connected components transitively with supplied tile/region groups and duplicate groups before splitting. When duplicate union leaves fewer than four independent geographic groups, strict mode fails and fallback mode records the reason and uses duplicate groups alone. Insufficient independent duplicate groups always fail. Group IDs or grid cells alone give no boundary guarantee. The standard EuroSAT JPEG archive lacks geographic evidence and uses `deduplicated_stratified_fallback`.
