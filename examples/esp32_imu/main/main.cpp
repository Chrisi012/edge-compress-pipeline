#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "esp_err.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "model_data.h"
#include "sensor_params.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "test_sample.h"

// Set to 1 to continuously sample a physical MPU-6050 sensor over I2C after
// verifying the golden test window parity and latency benchmark.
#define USE_LIVE_MPU6050 0

#if USE_LIVE_MPU6050
#include "imu_preprocessing.h"
#include "mpu6050_i2c.h"
#endif

namespace {

constexpr const char* kTag = "esp32_imu_tflm";
constexpr size_t kTensorArenaSize = 16U * 1024U;
constexpr int kWarmupRuns = 5;
constexpr int kBenchmarkRuns = 50;

alignas(16) uint8_t tensor_arena[kTensorArenaSize];

int ArgmaxInt8(const int8_t* logits, int count) {
  int best_idx = 0;
  int8_t best_val = logits[0];
  for (int i = 1; i < count; ++i) {
    if (logits[i] > best_val) {
      best_val = logits[i];
      best_idx = i;
    }
  }
  return best_idx;
}

bool ValidateTensorShapes(const TfLiteTensor* input,
                          const TfLiteTensor* output) {
  if (input == nullptr || output == nullptr) {
    ESP_LOGE(kTag, "Missing input or output TFLM tensor");
    return false;
  }
  if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8) {
    ESP_LOGE(kTag, "Expected int8 I/O tensors (got in=%d, out=%d)",
             input->type, output->type);
    return false;
  }
  if (input->dims == nullptr || input->dims->size != 4 ||
      input->dims->data[0] != 1 || input->dims->data[1] != 1 ||
      input->dims->data[2] != kWindowLength ||
      input->dims->data[3] != kInputChannels) {
    ESP_LOGE(kTag, "Unexpected TFLM input tensor shape");
    return false;
  }
  if (output->dims == nullptr || output->dims->size != 2 ||
      output->dims->data[0] != 1 || output->dims->data[1] != kNumClasses) {
    ESP_LOGE(kTag, "Unexpected TFLM output tensor shape");
    return false;
  }
  return true;
}

bool RunGoldenParityCheck(tflite::MicroInterpreter& interpreter,
                          TfLiteTensor* input,
                          const TfLiteTensor* output) {
  if (input->params.scale != kTestSampleInputScale ||
      output->params.scale != kTestSampleOutputScale ||
      input->params.zero_point != kTestSampleInputZeroPoint ||
      output->params.zero_point != kTestSampleOutputZeroPoint) {
    ESP_LOGE(kTag, "Model quantization differs from golden sample");
    return false;
  }
  if (!kGoldenFromLiteRT) {
    ESP_LOGW(kTag, "Golden logits use PyTorch fallback, regenerate with LiteRT for deployment");
  }
  std::memcpy(input->data.int8, kTestSampleInputInt8,
              sizeof(kTestSampleInputInt8));

  if (interpreter.Invoke() != kTfLiteOk) {
    ESP_LOGE(kTag, "Golden sample Invoke() failed");
    return false;
  }

  const int8_t* logits = output->data.int8;
  const int predicted_class = ArgmaxInt8(logits, kNumClasses);

  int max_abs_diff = 0;
  for (int c = 0; c < kNumClasses; ++c) {
    const int diff = std::abs(static_cast<int>(logits[c]) -
                              static_cast<int>(kTestSampleExpectedLogitsInt8[c]));
    if (diff > max_abs_diff) {
      max_abs_diff = diff;
    }
  }

  ESP_LOGI(kTag,
           "Golden test #%d | truth=%d (%s) | expected=%d (%s) | predicted=%d (%s) | max_int8_diff=%d",
           kTestSampleIndex, kTestSampleGroundTruthClass,
           kClassNames[kTestSampleGroundTruthClass], kTestSampleExpectedClass,
           kClassNames[kTestSampleExpectedClass], predicted_class,
           kClassNames[predicted_class], max_abs_diff);

  if (kGoldenFromLiteRT && max_abs_diff > 1) {
    ESP_LOGE(kTag, "Golden logits exceed one quantization step");
    return false;
  }
  if (predicted_class != kTestSampleExpectedClass) {
    ESP_LOGE(kTag, "Golden class mismatch: expected %d, got %d",
             kTestSampleExpectedClass, predicted_class);
    return false;
  }
  return true;
}

void RunLatencyBenchmark(tflite::MicroInterpreter& interpreter,
                         TfLiteTensor* input) {
  std::memcpy(input->data.int8, kTestSampleInputInt8,
              sizeof(kTestSampleInputInt8));

  for (int i = 0; i < kWarmupRuns; ++i) {
    if (interpreter.Invoke() != kTfLiteOk) {
      ESP_LOGE(kTag, "Warmup Invoke() failed at iter %d", i);
      return;
    }
  }

  std::array<int64_t, kBenchmarkRuns> latencies_us{};
  int64_t sum_us = 0;
  for (int i = 0; i < kBenchmarkRuns; ++i) {
    const int64_t start_us = esp_timer_get_time();
    if (interpreter.Invoke() != kTfLiteOk) {
      ESP_LOGE(kTag, "Benchmark Invoke() failed at iter %d", i);
      return;
    }
    const int64_t elapsed_us = esp_timer_get_time() - start_us;
    latencies_us[static_cast<size_t>(i)] = elapsed_us;
    sum_us += elapsed_us;
  }

  std::sort(latencies_us.begin(), latencies_us.end());
  const int64_t min_us = latencies_us.front();
  const int64_t p50_us = latencies_us[kBenchmarkRuns / 2];
  const int64_t p95_us =
      latencies_us[static_cast<size_t>((95 * (kBenchmarkRuns - 1)) / 100)];
  const int64_t max_us = latencies_us.back();
  const double mean_us =
      static_cast<double>(sum_us) / static_cast<double>(kBenchmarkRuns);

  ESP_LOGI(kTag,
           "Benchmark (N=%d) | min=%lld us | p50=%lld us | p95=%lld us | max=%lld us | mean=%.1f us",
           kBenchmarkRuns, static_cast<long long>(min_us),
           static_cast<long long>(p50_us), static_cast<long long>(p95_us),
           static_cast<long long>(max_us), mean_us);
}

}  // namespace

extern "C" void app_main(void) {
  ESP_LOGI(kTag, "Loaded INT8 TFLM flatbuffer (%u bytes, shape=[1,1,%d,%d], classes=%d)",
           model_data_len, kWindowLength, kInputChannels, kNumClasses);

  const tflite::Model* model = tflite::GetModel(model_data);
  if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
    ESP_LOGE(kTag, "TFLite schema mismatch (got %lu, expected %d)",
             model ? static_cast<unsigned long>(model->version()) : 0UL,
             TFLITE_SCHEMA_VERSION);
    return;
  }

  // Strictly register only the 5 TFLM operators used by IMUNet (no AllOpsResolver).
  tflite::MicroMutableOpResolver<5> resolver;
  if (resolver.AddConv2D() != kTfLiteOk ||
      resolver.AddAveragePool2D() != kTfLiteOk ||
      resolver.AddFullyConnected() != kTfLiteOk ||
      resolver.AddReshape() != kTfLiteOk ||
      resolver.AddPad() != kTfLiteOk) {
    ESP_LOGE(kTag, "Failed to register IMUNet operators");
    return;
  }

  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       kTensorArenaSize);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    ESP_LOGE(kTag, "AllocateTensors() failed (arena=%u bytes)",
             static_cast<unsigned int>(kTensorArenaSize));
    return;
  }

  ESP_LOGI(kTag, "AllocateTensors OK | arena_used_bytes=%u / %u",
           static_cast<unsigned int>(interpreter.arena_used_bytes()),
           static_cast<unsigned int>(kTensorArenaSize));

  TfLiteTensor* input = interpreter.input(0);
  const TfLiteTensor* output = interpreter.output(0);
  if (!ValidateTensorShapes(input, output)) {
    return;
  }

  if (!RunGoldenParityCheck(interpreter, input, output)) {
    ESP_LOGE(kTag, "Golden sample parity verification FAILED");
    return;
  }
  RunLatencyBenchmark(interpreter, input);

#if USE_LIVE_MPU6050
  esp32_imu::Mpu6050I2c imu;
  ESP_ERROR_CHECK(imu.Init());
  ESP_LOGI(kTag, "Live MPU-6050 I2C streaming enabled (SDA=%d, SCL=%d)",
           MPU6050_I2C_SDA_PIN, MPU6050_I2C_SCL_PIN);

  const float input_scale = input->params.scale;
  const int32_t input_zp = input->params.zero_point;
  constexpr TickType_t period = static_cast<TickType_t>(configTICK_RATE_HZ / kSampleRateHz);
  static_assert(period > 0 && period * kSampleRateHz == configTICK_RATE_HZ,
                "FreeRTOS tick rate must support the model sample rate exactly");
  TickType_t wake_time = xTaskGetTickCount();
  esp32_imu::ImuPreprocessor preprocess;

  while (true) {
    for (int t = 0; t < kWindowLength;) {
      vTaskDelayUntil(&wake_time, period);
      esp32_imu::ImuSample sample{};
      if (imu.ReadSample(sample) != ESP_OK) {
        ESP_LOGW(kTag, "MPU-6050 read error at t=%d", t);
        t = 0;
        wake_time = xTaskGetTickCount();
        preprocess = esp32_imu::ImuPreprocessor{};
        continue;
      }
      const float raw_channels[kInputChannels] = {
          sample.ax, sample.ay, sample.az, sample.gx, sample.gy, sample.gz,
      };
      preprocess.Convert(raw_channels, input->data.int8 + t * kInputChannels,
                         input_scale, input_zp);
      ++t;
    }

    const int64_t t0 = esp_timer_get_time();
    if (interpreter.Invoke() == kTfLiteOk) {
      const int64_t dt_us = esp_timer_get_time() - t0;
      const int pred = ArgmaxInt8(output->data.int8, kNumClasses);
      ESP_LOGI(kTag, "Live prediction=%d (%s) | raw_int8=%d | latency=%lld us",
               pred, kClassNames[pred],
               static_cast<int>(output->data.int8[pred]),
               static_cast<long long>(dt_us));
    } else {
      ESP_LOGE(kTag, "Live Invoke() failed");
    }
  }
#endif
}
