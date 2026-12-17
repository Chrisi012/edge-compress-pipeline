# Evidence for export and model selection

## Scope of the historical results

The published five-seed UCI-HAR and EuroSAT tables, robustness results, plots and selections retain their original RC1 protocol. The old export probes drew on held-out data, QAT observers could update on training batches, and the selector could favor checkpoint-only arms or return a budget violator. A validation ranking alone cannot establish independence of that entire workflow. Historical held-out scores remain descriptive. Neither study has been repeated under the revised controls.

Training and early stopping use training and validation respectively. PTQ and QAT observer updates use only calibration batches. Stage 4 uses validation for numerical acceptance, class comparisons and firmware vectors. The ablation freezes a decision for each seed before evaluating any test example. Eager test metrics for the scientific controls and the selected export's final host score are reported separately.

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

## Acceptance policy

- The research FP16 cap is **0.10**. Rounding the observed maximum up to the next hundredth leaves 0.00744 headroom. There is no evidence here requiring 0.15. The standard vision limit stays at 0.025. The QDQ limit stays at 2.5 output steps, half a step beyond the observed affine maximum.
- Real-data profiles require at least 99.9% floating and 99% INT8 agreement, and at most 0.5 pp degradation in **each** of accuracy and Macro-F1. At 2,700 examples these allow at most two and 27 flips respectively and 13 net lost correct predictions. The separate F1 cap also protects minority classes. Synthetic profiles use a smoke-test policy of 99.9% floating, 90% INT8 and 10 pp loss, allowing at most 12 INT8 flips on 128 probes. These are engineering acceptance rules. They provide no confidence bound on generalization.
- Use all validation examples up to the configured cap (2,700 EuroSAT, 2,048 UCI-HAR, 128 synthetic). Above the cap, sample across classes and input amplitudes, retaining extremes when two slots are available. Stage 4 records the indices. Zero and seeded Gaussian ONNX probes add numerical checks only. The classification denominator contains only labeled validation samples.
- **Pending** under this protocol are the other EuroSAT seeds, historical compact graphs, UCI-HAR exports, and physical TFLM and TensorRT checks. The seed-42 comparison informed the threshold and cannot independently certify it. Signed QDQ ran in ORT. No board measurements were made.

## Resume policy

Use a fresh output directory for the revised protocol. Schema 4 adds the [prospective analysis plan](BENCHMARK_PROTOCOL.md#prospective-analysis-and-evidence) and subject counts to the schema 3 evidence. It binds the effective configuration, seed and training order, ordered features, labels and subjects, fitted preprocessing, geographic metadata, backend, device and library versions. Source files and external measurement campaigns are hashed by content. Directory datasets are identified by their loaded split data. Checkpoint and export inventories use seed-relative names, so moving an unchanged study does not invalidate it. Resume rebuilds the data identity and checks the result digest and inventory before reuse. An incomplete or mismatched seed is an error. Preserve the original evidence and start a fresh run. The hashes detect accidental changes and do not authenticate the producer.
