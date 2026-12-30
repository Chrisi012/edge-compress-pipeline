# Validation results for hardware-aware selection

**The storage limit changed the winning model on both targets.** With the shipped budgets, the best validation scores among the evaluated candidates came from 50% pruning for UCI-HAR and 70% for EuroSAT. Re-scoring those same binaries with illustrative 8 KiB and 32 KiB storage caps excluded each winner. The replacements gave up 1.65 and 5.67 percentage points of validation accuracy respectively.

All eligible results here have **estimated feasibility**. Storage is the exported file length. MACs describe the structural model. Live bytes come from the unfused graph, with unknown scratch excluded. No ESP32 or Jetson latency, memory, power or energy measurements were supplied. The caps illustrate selection behavior and do not describe the boards' specifications.

## UCI-HAR on the ESP32 profile

LiteRT evaluated 1,088 subject-held-out validation windows. Every candidate was on the first front under the shipped limits. The 8 KiB limit removes the 50% candidate and selects the 70% candidate.

| Pruned | Channels | Validation accuracy | Macro-F1 | MACs | FlatBuffer bytes | Est. folded weight bytes | Peak live bytes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50% | 16 / 32 / 48 | 88.79% | 90.58% | 198,944 | 14,184 | 8,536 | 2,112 |
| 70% | 8 / 16 / 28 | 87.13% | 88.87% | 63,656 | 7,312 | 2,720 | 1,572 |
| 80% | 4 / 12 / 16 | 71.78% | 73.97% | 27,744 | 5,344 | 1,232 | 1,572 |
| 85% | 4 / 8 / 12 | 68.20% | 73.49% | 20,552 | 4,728 | 808 | 1,572 |

![Three validation projections for UCI-HAR with an 8 KiB storage limit](assets/optimization_uci.png)

The last three models have the same activation peak. Their first padding operation keeps both the 768-byte input and 804-byte padded output live. Further pruning reduces compute and storage without reducing that buffer pair.

## EuroSAT on the GPU/SBC profile

ONNX Runtime CPU evaluated the compact signed QDQ graphs on 2,700 stratified validation images. Both candidates were on the first front before the 32 KiB limit. Only the 85% candidate fits that storage scenario.

| Pruned | Channels | Validation accuracy | Macro-F1 | MACs | Compact ONNX bytes | Est. folded weight bytes | Peak live bytes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 70% | 8 / 16 / 36 / 76 | 89.63% | 89.25% | 1,242,616 | 42,259 | 32,520 | 112,576 |
| 85% | 8 / 8 / 16 / 36 | 83.96% | 83.30% | 525,672 | 17,535 | 7,800 | 82,784 |

![Three validation projections for EuroSAT with a 32 KiB storage limit](assets/optimization_eurosat.png)

The original signed QDQ files occupied 138,808 and 40,740 bytes respectively. Folding five static weight quantizers per graph gave identical ORT logits on three deterministic verification inputs. The 85% model fits the example storage cap only after compaction. Engine building and execution on a Jetson remain unverified.

## Quantization findings

The per-channel experiment changed convolution weight quantization only. Both PTQ variants used the configured observer, calibration split and validation loader. QAT deployment used the existing per-tensor weight path. The diagnostics below describe the two winners under the shipped budgets.

| Profile | Per-tensor PTQ accuracy | Per-channel PTQ accuracy | Highest estimated convolution saturation | Classifier MAE vs. retrained FP32 |
| --- | ---: | ---: | ---: | ---: |
| UCI-HAR 50% | 87.78% | 87.41% | 0.0129% in block 0 | 0.4125 |
| EuroSAT 70% | 82.63% | 88.37% | 0.2295% in block 3 | 0.5966 |

The EuroSAT result supports further testing of per-channel QAT and export. The UCI-HAR comparison shows that the gain does not generalize to every configuration. Saturation is reconstructed at quantization boundaries. Classifier error includes QAT weight changes and accumulated upstream drift.

## Reproduction

The runs used seed 42, existing provenance-checked FP32 baselines, the shipped split and training-order settings, CPU PyTorch 2.16.0, LiteRT 2.4.1 and ONNX Runtime 1.32.0 under Linux. UCI-HAR used two CPU threads and EuroSAT used four. A fresh baseline may yield a different checkpoint. This is a finite, single-seed comparison. The test set had no role in ranking.

After preparing the datasets as described in the [quickstart](TECHNICAL_REFERENCE.md#quickstart), run the following commands. Retain each sweep directory when exporting measurements.

```bash
python -m eval.pareto_sweep --config configs/imu_esp32_uci_har.yaml --ratios .50 .70 .80 .85
python -m eval.pareto_sweep --config configs/imu_esp32_uci_har.yaml \
  --rescore artifacts/imu_esp32_uci_har_v1/pareto_sweep.json --flash-budget-kb 8
python -m eval.pareto_sweep --config configs/gpu_sbc_eurosat.yaml --ratios .70 .85
python -m eval.pareto_sweep --config configs/gpu_sbc_eurosat.yaml \
  --rescore artifacts/gpu_sbc_eurosat_v1/pareto_sweep.json --flash-budget-kb 32
```

See the [optimization guide](hardware_optimization.md) for the measurement schema, objective configuration and report fields.
