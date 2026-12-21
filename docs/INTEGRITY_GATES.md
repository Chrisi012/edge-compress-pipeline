# Evidence for export and model selection

The [optional NVIDIA ModelOpt Max PTQ profile](MODELOPT_PTQ.md) produces validation diagnostics from a pinned Stage 2 checkpoint. Its floating-output evidence stays outside the registered affine and LiteRT qualification paths.

## Scope of the historical results

The published five-seed UCI-HAR and EuroSAT tables, robustness results, plots and selections retain their original RC1 protocol. The old export probes drew on held-out data, QAT observers could update on training batches, and the selector could favor checkpoint-only arms or return a budget violator. A validation ranking alone cannot establish independence of that entire workflow. Historical held-out scores remain descriptive. Neither study has been repeated under the revised controls.

Training and early stopping use training and validation respectively. PTQ and QAT activation observers update only on calibration batches. QAT weight observers track changing parameters through the configured freeze epoch. Stage 4 uses validation for numerical acceptance, class comparisons and firmware vectors. The ablation freezes the complete study across seeds and arms before evaluating any test example. Eager test metrics for the scientific controls and the selected export's final host score are reported separately.

Only passing exports with sufficient budget evidence can win. Checkpoint-only controls remain in the study, with deployment status `unverified`. An empty eligible set returns `no_feasible_solution` and CLI status 2. A blocked seed has no held-out score. The study does not aggregate a partial set of winners. See [runtime scoring and resource limits](hardware_optimization.md).

## EuroSAT seed 42, validation replay

The replay used the existing `gpu_sbc_eurosat_research_v1/ablation_runs/seed_42/06_qat_int8` exports without retraining. The original 128-example check reported mean absolute error 0.0053 and 128 agreements. It did not bound the tail. On the full validation split, **551 of 2,700 images** exceeded the original FP16 absolute logit limit of 0.025 on at least one class. One prediction changed, correcting a River example.

To reproduce the comparison from the original files, verify the SHA-256 inventory and source checkpoint in `export_metrics.json`, the retrained parent in the QAT checkpoint and the ordered splits in the recorded run manifest. Use `build_dataloaders` with the research profile. Evaluate each validation input separately on CPU with the original static graphs (ONNX Runtime 1.32.0, graph optimizations enabled) and PyTorch 2.15.0. Cast only the FP16 graph input to half. Use the fused retrained FP32 parent for both floating references. For INT8 use the QAT checkpoint's folded weights and quantization parameters in `FoldedQDQVisionNet`, with signed input and activation grids for the TensorRT-oriented graph. Compare the paired arrays and validation labels using [paired_quality](../stages/export/quality.py).

| Verified input | SHA-256 |
| --- | --- |
| Ordered validation data | `66c2a20242f15151077ea12c056861b59f7519ded00e8b4fdbbab4204ce1d296` |
| QAT checkpoint | `ff569bcce073a87f687a604628d5a99a120d7a66628dc5a1b8490412b1e9c808` |
| FP32 ONNX | `407901e61333a84ae11ca634d3c4cf10776491637d8bfa17b8435c2f7de9772f` |
| FP16 ONNX | `0d892f4c21ac9adf70381f341b7b0b32a6a827246a3851cc582c7baa107da6c3` |
| Affine QDQ | `2fd69627a51f9582a34ee89a43dd4ba7b389d1ca092b2df74566a63e9b21c4eb` |
| Signed QDQ | `9e237b7cf6a2fe669d28315e267b1c9c325b739146e2b98d5d45233d28c176f4` |

Errors pool 27,000 logits. Relative L1 divides total absolute error by total absolute reference magnitude, avoiding unstable per-logit division near zero. An all-zero reference yields null. INT8 step errors divide by the matching output scale.

| Graph | Mean absolute | P95 | P99 | Max | Relative L1 | Output step | Mean / P95 / P99 / max in steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| FP32 | 8.169e-7 | 2.861e-6 | 3.815e-6 | 9.537e-6 | 1.509e-7 | — | — |
| FP16 | 0.007127 | 0.028004 | 0.049893 | 0.092564 | 0.001316 | — | — |
| Affine QDQ | 0.019049 | 0.128230 | 0.128230 | 0.256459 | 0.003122 | 0.128230 | 0.149 / 1 / 1 / 2 |
| Signed QDQ | 0.024397 | 0.165588 | 0.165588 | 0.165588 | 0.003970 | 0.165588 | 0.147 / 1 / 1 / 1 |

Drops are reference minus graph, in percentage points. All unlisted classes had zero disagreements.

| Graph | Top-1 matches | Disagreements by true class | Accuracy % (drop) | Macro-F1 % (drop) |
| --- | ---: | --- | ---: | ---: |
| FP32 | 2700 (100%) | None | 90.8148 (0) | 90.4503 (0) |
| FP16 | 2699 (99.9630%) | River 1/250 | 90.8519 (−0.0370) | 90.4955 (−0.0452) |
| Affine QDQ | 2700 (100%) | None | 91.2222 (0) | 90.8871 (0) |
| Signed QDQ | 2696 (99.8519%) | AnnualCrop 1/300, Highway 1/250, River 2/250 | 91.0370 (+0.0741) | 90.6850 (+0.0870) |

## RC1 numerical audit and signed drift

The preceding historical INT8 rows compare each wrapper with its own graph. They measure serialization error. A signed wrapper changes the grid on which inference runs, so one step of serialization error does not bound the difference from eager QAT.

A validation-only replay used the two ONNX hashes and ordered split hash above, ORT 1.32.0 CPU, basic optimizations, one intra-op thread and batch size one. This replay could verify the original graphs and 2,700 ordered examples. The matching QAT checkpoint and original inventory were unavailable. The **18.53049 signed steps** below are independently reproduced **against affine ONNX**. The reported historical eager comparison remains unverified.

| Reference → candidate | Mean absolute | P95 | P99 | Max | Max in reference steps | Top-1 matches | Accuracy drop | Macro-F1 drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Affine → signed | 0.161529 | 0.523016 | 1.011743 | 3.068428 | 23.92914 | 2,685/2,700 | 0.18519 pp | 0.20209 pp |

The output step changes from 0.128230 to 0.165588. Per-class disagreements in dataset label order were `[5, 2, 4, 1, 0, 1, 0, 0, 2, 0]`. Nine predictions went from correct to incorrect and four changed the other way.

To isolate the cause, start each diagnostic from the affine graph. Keep all weights, weight scales and biases identical. Replace each selected activation scale with the signed graph's corresponding initializer and point **both** Q and DQ zero inputs at a scalar INT8 zero. Run the same validation inputs again without optimizing any thresholds.

| Grids replaced | Max absolute change | Top-1 changes |
| --- | ---: | ---: |
| Input only | 2.308135 | 17 |
| Four block outputs including pooled output | 1.923447 | 9 |
| Classifier output only | 3.730780 | 2 |
| All activation grids | 3.068428 | 15 |

Replacing all six grids reproduced the signed graph's logits exactly. These effects interact. The affine output zero point of 164 limits positive logits to `91 × 0.128230 ≈ 11.67`. Zero-centering expands the positive endpoint to `127 × 0.165588 ≈ 21.03` and coarsens the grid. The input step also changes from 0.026178 to 0.039988. This explains why a small wrapper-to-graph error can accompany substantial conversion drift. No historical graph is newly qualified by this diagnostic.

## Acceptance policy

- Each affine, signed and compact graph must pass three comparisons on identical labeled validation indices. Wrapper → graph retains the **2.5 graph-step** serialization maximum including the extra numerical probes. Eager → wrapper and eager → final graph each have independent limits of **12.75 maximum and 2.55 mean eager steps** over labeled probes. These RC1 engineering budgets limit any one logit to 5% of the original 255-interval span and average drift to 1%. A coarser candidate scale cannot make these limits easier to pass. The existing top-1 and metric gates apply to each comparison. Compact logits must also equal source logits exactly.
- Export, compaction, scoring, robustness and bundled inference share ORT CPU basic optimization with one intra-op thread. The inventory binds model hashes, the hardware report and complete export metrics, including ordered probe identity, runtime versions, scales, thresholds and all three comparisons. Checkpoint geometry and graph operators must agree. Earlier exports without this evidence require regeneration in a fresh directory.
- Stage 4 uses a single-writer rollback journal and publishes the inventory last. Readers reject an unfinished transaction. The next enabled export restores the previous generation before retrying. Preserve the journal and previous files together. These hashes detect changes against retained evidence and provide no signature against replacement of the entire directory.
- Without LiteRT, IMU structural exports remain diagnostic. Eager predictions cannot qualify a bundle, Pareto point or final deployment. Physical research deployments remain pending. The [synthetic C3 qualification](C3_USB_QUALIFICATION.md#verified-campaign) covers only its own application.

- The research FP16 cap is **0.10**. Rounding the observed maximum up to the next hundredth leaves 0.00744 headroom. There is no evidence here requiring 0.15. The standard vision limit stays at 0.025. The QDQ limit stays at 2.5 output steps, half a step beyond the observed affine maximum.
- Real-data profiles require at least 99.9% floating and 99% INT8 agreement, and at most 0.5 pp degradation in **each** of accuracy and Macro-F1. At 2,700 examples these allow at most two and 27 flips respectively and 13 net lost correct predictions. The separate F1 cap also protects minority classes. Synthetic profiles use a smoke-test policy of 99.9% floating, 90% INT8 and 10 pp loss, allowing at most 12 INT8 flips on 128 probes. These are engineering acceptance rules. They provide no confidence bound on generalization.
- Use all validation examples up to the configured cap (2,700 EuroSAT, 2,048 UCI-HAR, 128 synthetic). Above the cap, sample across classes and input amplitudes, retaining extremes when two slots are available. Stage 4 records the indices. Zero and seeded Gaussian ONNX probes add numerical checks only. The classification denominator contains only labeled validation samples.
- **Pending** under this protocol are the other EuroSAT seeds, historical compact graphs, UCI-HAR exports, and physical TFLM and TensorRT checks. The seed-42 comparison informed the threshold and cannot independently certify it. Signed QDQ ran in ORT. No board measurements were made for those research exports.

## Canonical study inputs

Both named profiles use split seed 42 independently of training order. UCI-HAR uses only the official training subjects to allocate training, validation and calibration. The official test partition stays intact. The full tree requires 7,352 training and 2,947 test windows with the expected subject roster. Missing class coverage, inconsistent activity labels, shared subjects or duplicate windows across splits invalidate the study.

Both EuroSAT profiles require exact and dHash duplicate grouping (Hamming distance ≤ 2). Apply geographic grouping only if at least four groups remain **after** union with duplicates. Strict mode fails otherwise. Fallback reports the reason, keeps duplicate groups intact and makes no geographic independence claim. Explicit sample counts cap the total at the available size. Whole groups may shift individual split counts. A smaller requested total must be attainable without cutting groups. Ratios use the full dataset.

A local read-only comparison on 27,000 EuroSAT RGB patches gave identical ordered split digests for both profiles. Counts were 18,900 / 2,700 / 1,350 / 4,050. Two extra duplicate members were isolated with zero cross-split group overlaps. The validation SHA-256 remained `66c2a20242f15151077ea12c056861b59f7519ded00e8b4fdbbab4204ce1d296`. There was no spatial metadata. UCI-HAR checks used fixtures because the full local dataset was unavailable.

## Study-wide validation freeze

- Training, pruning, recovery, quantization and export report validation diagnostics. A normal pipeline benchmark writes `val_accuracy_pct`. When the complete single-seed deployment qualifies, `validation_freeze.json` records the chosen binary, ordered inputs, artifacts, validation runtime and resource evidence.
- For a final single-seed benchmark, pass `--final-test` to `run_pipeline.py` with the same configuration and experiment name. It verifies the freeze without training and writes separate `final_benchmark_*` reports. A missing, changed or blocked panel cannot score. The ONNX INT8 row uses the deployment selected in the configuration.
- Ablation first validates all declared seeds and arms. The scientific checkpoint controls remain eager. All three deployment arms must qualify, even if a different arm would win. Each selected binary is scored separately from the controls. The freeze binds the analysis plan, validation decisions and inventories before the first test loader opens. Any blocked seed prevents all final scores. A missing LiteRT interpreter permits validation diagnostics only. A host graph score remains provisional. Requested target validation must be complete, and strict measurement policies still apply.
- Robustness defaults to `--split val`. For `--split test` supply the complete ordered list of frozen seed directories, or a qualified single-run directory. The chosen PTQ or QAT checkpoint and actual deployment graph follow the freeze. `--eager-only` is diagnostic. Use a fresh output directory and plot path. `robustness_plan.json` binds the sampling seed, perturbation seeds, severities, split and runtime provenance. Reports retain the selected row IDs.

## Resume policy

Use a new experiment name and a fresh study directory. Schema 5 separates validation-only `seed_result.json` from `final_result.json`. `--resume` accepts an unchanged plan and identity. Completed seeds are checked before reuse. An interrupted, uncommitted seed directory is preserved under `.interrupted-…` and that seed restarts. A corrupt completed cache or stale freeze fails closed. Keep older outputs read-only for historical review. No automatic migration or historical rescoring occurs.

The shared loader uses `experiment.order_seed` (defaulting to the training seed) directly for training. Synthetic generation retains its own offsets. Consequently older vision sampler orders may differ. Manifests include ordered source-index and feature digests, subject IDs where available, train-fitted preprocessing, worker settings, effective backend, scoped implementation and platform lock hashes, and content hashes of supplied qualification files. Unchanged paths may move. Unsupported platforms record no applicable lock. A lock digest identifies the prescribed dependencies and cannot attest to the installed environment. Digests detect accidental changes and do not authenticate the producer.
