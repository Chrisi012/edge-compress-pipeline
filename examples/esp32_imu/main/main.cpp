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
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "test_sample.h"

#include <cstdio>
#include "esp_heap_caps.h"
#include "esp_ota_ops.h"
#include "esp_image_format.h"
#include "freertos/queue.h"
#include "mbedtls/sha256.h"
#include "window_ring.h"

#ifdef CONFIG_EDGE_LIVE_IMU
#ifdef CONFIG_EDGE_USB_QUALIFICATION
#include <unistd.h>
#include "esp_random.h"
#define MPU6050_I2C_SDA_PIN 6
#define MPU6050_I2C_SCL_PIN 7
#endif
#include "imu_preprocessing.h"
#include "mpu6050_i2c.h"
#endif

namespace {

constexpr const char* kTag = "esp32_imu_tflm";
constexpr size_t kTensorArenaSize = CONFIG_EDGE_ARENA_BYTES;
constexpr int kWarmupRuns = 10;
constexpr int kBenchmarkRuns = CONFIG_EDGE_BENCH_RUNS;

alignas(16) uint8_t tensor_arena[kTensorArenaSize];

// Only an armed session tags evidence. UART and unattended output stay unchanged.
#ifdef CONFIG_EDGE_USB_QUALIFICATION
char session[42]{};  // 8 hex boot ID, dot, 32 hex campaign ID, NUL
void Tag() {
  if (session[0]) std::printf("@%s ", session);
}
#else
inline void Tag() {}
#endif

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

bool VerifyGolden(tflite::MicroInterpreter& interpreter, TfLiteTensor* input,
                  const TfLiteTensor* output) {
  if (input->params.scale != kTestSampleInputScale ||
      output->params.scale != kTestSampleOutputScale ||
      input->params.zero_point != kTestSampleInputZeroPoint ||
      output->params.zero_point != kTestSampleOutputZeroPoint) {
    ESP_LOGE(kTag, "Model quantization differs from the golden reference");
    return false;
  }
  if (!kGoldenFromLiteRT) {
    ESP_LOGW(kTag, "PyTorch fallback: class check only, numerical parity unverified");
  }
  for (const auto& vector : kGoldenVectors) {
    std::memcpy(input->data.int8, vector.input, sizeof(vector.input));
    if (interpreter.Invoke() != kTfLiteOk) return false;
    int max_diff = 0;
    for (int c = 0; c < kNumClasses; ++c) {
      max_diff = std::max(max_diff, std::abs(output->data.int8[c] - vector.logits[c]));
    }
    const int predicted = ArgmaxInt8(output->data.int8, kNumClasses);
    Tag();
    std::printf("Golden index=%d expected=%d predicted=%d max_int8_diff=%d\n",
             vector.index, vector.predicted, predicted, max_diff);
    if (predicted != vector.predicted ||
        (kGoldenFromLiteRT && max_diff > CONFIG_EDGE_LOGIT_TOLERANCE)) return false;
  }
  return true;
}

bool VerifyModelHash() {
  unsigned char digest[32];
  if (mbedtls_sha256(model_data, model_data_len, digest, 0) != 0) return false;
  char hex[65]{};
  for (int i = 0; i < 32; ++i) std::snprintf(hex + 2 * i, 3, "%02x", digest[i]);
  return std::strcmp(hex, kModelSHA256) == 0;
}

#ifdef CONFIG_EDGE_LIVE_IMU
TaskHandle_t acquisition_task;
#endif

void LogMemory(const char* phase) {
  constexpr uint32_t caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
  Tag();
  std::printf("EDGE_MEMORY phase=%s free_internal=%u min_free_internal=%u "
           "largest_block=%u stack_watermark=%u heap_total=%u acquisition_stack=%u\n", phase,
           unsigned(heap_caps_get_free_size(caps)), unsigned(heap_caps_get_minimum_free_size(caps)),
           unsigned(heap_caps_get_largest_free_block(caps)),
           unsigned(uxTaskGetStackHighWaterMark(nullptr)), unsigned(heap_caps_get_total_size(caps)),
#ifdef CONFIG_EDGE_LIVE_IMU
           acquisition_task ? unsigned(uxTaskGetStackHighWaterMark(acquisition_task)) : 0U
#else
           0U
#endif
  );
}

bool Benchmark(tflite::MicroInterpreter& interpreter, TfLiteTensor* input) {
  std::memcpy(input->data.int8, kGoldenVectors[0].input, input->bytes);
  for (int i = 0; i < kWarmupRuns; ++i) {
    if (interpreter.Invoke() != kTfLiteOk) return false;
  }
  static std::array<uint32_t, kBenchmarkRuns> samples{};
  const auto start = esp_timer_get_time();
  for (auto& sample : samples) {
    const auto t = esp_timer_get_time();
    if (interpreter.Invoke() != kTfLiteOk) return false;
    sample = static_cast<uint32_t>(esp_timer_get_time() - t);
  }
  const int64_t elapsed = esp_timer_get_time() - start;
  if (elapsed <= 0) return false;
  std::sort(samples.begin(), samples.end());
  auto percentile = [](int q) { return samples[(q * kBenchmarkRuns + 99) / 100 - 1]; };
  const auto* app = esp_ota_get_running_partition();
  const esp_partition_pos_t part{app->address, app->size};
  esp_image_metadata_t meta{};
  if (esp_image_verify(ESP_IMAGE_VERIFY_SILENT, &part, &meta) != ESP_OK) return false;
  // Hash exactly the linked application binary, including the appended image hash.
  esp_partition_mmap_handle_t mapping;
  const void* image = nullptr;
  if (esp_partition_mmap(app, 0, meta.image_len, ESP_PARTITION_MMAP_DATA, &image, &mapping) != ESP_OK)
    return false;
  unsigned char digest[32];
  const int status = mbedtls_sha256(static_cast<const unsigned char*>(image), meta.image_len, digest, 0);
  esp_partition_munmap(mapping);
  if (status != 0) return false;
  char hex[65]{};
  for (int i = 0; i < 32; ++i) std::snprintf(hex + 2 * i, 3, "%02x", digest[i]);
  constexpr uint32_t caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
  Tag();
  std::printf(
           "EDGE_BENCH {\"chip\":\"%s\",\"artifact_sha256\":\"%s\","
           "\"application_sha256\":\"%s\",\"golden_sha256\":\"%s\","
           "\"logit_tolerance\":%d,\"warmup\":%d,\"vectors\":%d,\"numerical_parity\":%s,\"runs\":%d,"
           "\"start_us\":%lld,\"elapsed_us\":%lld,\"p50_us\":%u,\"p95_us\":%u,"
           "\"p99_us\":%u,\"throughput_hz\":%.3f,\"model_bytes\":%u,"
           "\"flash_bytes\":%u,\"arena_bytes\":%u,\"arena_capacity\":%u,"
           "\"internal_heap_total\":%u,\"internal_heap_min_free\":%u}\n",
           CONFIG_IDF_TARGET, kModelSHA256, hex, EDGE_GOLDEN_SHA, CONFIG_EDGE_LOGIT_TOLERANCE,
           kWarmupRuns, kGoldenCount, kGoldenFromLiteRT ? "true" : "false",
           kBenchmarkRuns, static_cast<long long>(start), static_cast<long long>(elapsed),
           unsigned(percentile(50)), unsigned(percentile(95)), unsigned(percentile(99)),
           1e6 * kBenchmarkRuns / elapsed, unsigned(model_data_len), unsigned(meta.image_len),
           unsigned(interpreter.arena_used_bytes()), unsigned(kTensorArenaSize),
           unsigned(heap_caps_get_total_size(caps)), unsigned(heap_caps_get_minimum_free_size(caps)));
  return true;
}

#ifdef CONFIG_EDGE_LIVE_IMU
constexpr int64_t kPeriodUs = static_cast<int64_t>(1000000 / kSampleRateHz);
constexpr TickType_t kTicks = static_cast<TickType_t>(configTICK_RATE_HZ / kSampleRateHz);
static_assert(kTicks > 0 && kTicks * kSampleRateHz == configTICK_RATE_HZ);
struct Reading {
  int64_t time_us;
  uint32_t sequence;
  float raw[6];
  uint32_t dropped;
  uint32_t errors;
};
QueueHandle_t queue;
esp32_imu::Mpu6050I2c imu;

// Optional, host-driven validation before acquisition. Acknowledge small chunks
// so the default nonblocking UART console never needs to buffer an entire window.
int ReadChar(int64_t timeout_us = 2000000, bool unarmed_start = false) {
  const auto deadline = esp_timer_get_time() + timeout_us;
  while (esp_timer_get_time() < deadline) {
    const int c = std::getchar();
    if (c != EOF) {
      // Ignore terminal noise only before a live exchange, within this one deadline.
      if (unarmed_start && c != 'V' && c != 'X') continue;
      return c;
    }
    clearerr(stdin);
    vTaskDelay(1);
  }
  return EOF;
}

#ifdef CONFIG_EDGE_USB_QUALIFICATION
// The host must echo this boot's beacon before the first golden invocation.
bool ArmUsb() {
  char boot[9];
  std::snprintf(boot, sizeof(boot), "%08x", unsigned(esp_random()));
  const auto deadline = esp_timer_get_time() + 60000000;
  while (esp_timer_get_time() < deadline) {
    std::printf("EDGE_ARM %s\n", boot);
    std::fflush(stdout);
    const int cmd = ReadChar(500000);
    if (cmd == EOF) continue;
    if (cmd != 'Q') return false;
    for (int i = 0; i < 8; ++i) {
      if (ReadChar() != boot[i]) return false;
    }
    for (int i = 9; i < 41; ++i) {
      const int c = ReadChar();
      if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
      session[i] = static_cast<char>(c);
    }
    std::memcpy(session, boot, 8);
    session[8] = '.';
    Tag();
    std::printf("EDGE_BEGIN\n");
    return true;
  }
  return true;  // No host. Continue standalone live inference.
}
#endif

bool FlushPrompt() {
#ifdef CONFIG_EDGE_USB_QUALIFICATION
  // With the session tag and CRLF, ready is exactly one 64-byte USB packet.
  // IDF 5.3.2 console fsync waits for FIFO space and issues the terminating
  // zero-length packet. fflush alone only reaches the VFS.
  if (session[0]) return std::fflush(stdout) == 0 && fsync(fileno(stdout)) == 0;
#endif
  return true;
}

bool ValidationFailure(const char* stage, int row, int digit = -1, int rx = -1,
                       int64_t wait_us = 0) {
#ifdef CONFIG_EDGE_USB_QUALIFICATION
  if (session[0]) {
    Tag();
    std::printf("EDGE_FAIL stage=%s row=%d digit=%d rx=%d wait_us=%lld\n",
                stage, row, digit, rx, static_cast<long long>(wait_us));
    FlushPrompt();  // Best effort only. Never continue a failed exchange.
  }
#endif
  return false;
}

bool ValidateSerial(tflite::MicroInterpreter& interpreter) {
  auto* input = interpreter.input(0);
  Tag();
  std::printf("EDGE_VALIDATE ready\n");
  if (!FlushPrompt()) return ValidationFailure("ready_flush", 0);
  auto start = esp_timer_get_time();
#ifdef CONFIG_EDGE_USB_QUALIFICATION
  const bool armed = session[0] != '\0';
#else
  constexpr bool armed = false;
#endif
  int cmd = ReadChar(2000000, !armed);
  if (armed && cmd != 'V')
    return ValidationFailure(cmd == EOF ? "start_timeout" : "expected_V", 0, -1,
                             cmd, esp_timer_get_time() - start);
  for (int i = 0; cmd == 'V'; ++i) {
    for (size_t j = 0; j < input->bytes; ++j) {
      if (j % 32 == 0) {
        Tag();
        std::printf("EDGE_NEXT\n");
        if (!FlushPrompt()) return ValidationFailure("credit_flush", i, 2 * j);
      }
      unsigned value = 0;
      for (int digit = 0; digit < 2; ++digit) {
        start = esp_timer_get_time();
        int c = ReadChar();
        if (c >= '0' && c <= '9') c -= '0';
        else if (c >= 'a' && c <= 'f') c -= 'a' - 10;
        else return ValidationFailure(c == EOF ? "hex_timeout" : "invalid_hex",
                                      i, 2 * j + digit, c, esp_timer_get_time() - start);
        value = value * 16 + c;
      }
      input->data.uint8[j] = static_cast<uint8_t>(value);
    }
    unsigned char hash[32];
    if (mbedtls_sha256(input->data.uint8, input->bytes, hash, 0) != 0)
      return ValidationFailure("hash", i);
    if (interpreter.Invoke() != kTfLiteOk) return ValidationFailure("invoke", i);
    Tag();
    std::printf("EDGE_PRED %d %d ", i, ArgmaxInt8(interpreter.output(0)->data.int8, kNumClasses));
    for (unsigned char byte : hash) std::printf("%02x", static_cast<unsigned>(byte));
    std::printf("\n");
    if (!FlushPrompt()) return ValidationFailure("prediction_flush", i);
    start = esp_timer_get_time();
    cmd = ReadChar();
    if (cmd == EOF)
      return ValidationFailure("command_timeout", i, -1, cmd, esp_timer_get_time() - start);
#ifdef CONFIG_EDGE_USB_QUALIFICATION
    if (session[0] && cmd != (i == 39 ? 'X' : 'V'))
      return ValidationFailure(i == 39 ? "expected_X" : "expected_V", i, -1,
                               cmd, esp_timer_get_time() - start);
#endif
  }
  return cmd == EOF || cmd == 'X';
}

void Acquire(void*) {
  ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
  TickType_t wake = xTaskGetTickCount();
  uint32_t seq = 0, dropped = 0, errors = 0;
  for (;;) {
    vTaskDelayUntil(&wake, kTicks);
    const auto now = esp_timer_get_time();
    ++seq;
    esp32_imu::ImuSample s{};
    if (imu.ReadSample(s) != ESP_OK) {
      if (++errors == 1 || errors % 100 == 0) ESP_LOGW(kTag, "I2C errors=%u", unsigned(errors));
      wake = xTaskGetTickCount();
      continue;
    }
    Reading item{now, seq, {s.ax, s.ay, s.az, s.gx, s.gy, s.gz}, dropped, errors};
    if (xQueueSend(queue, &item, 0) != pdTRUE) ++dropped;
    // Do not burst-read the same sensor register after missing a deadline.
    if (xTaskGetTickCount() - wake >= kTicks) wake = xTaskGetTickCount();
  }
}

void Infer(void* context) {
  auto& interpreter = *static_cast<tflite::MicroInterpreter*>(context);
  auto* input = interpreter.input(0);
  // Both stacks and the queue now exist. Keep acquisition paused during the timed run.
  if (!Benchmark(interpreter, input)) abort();
  LogMemory("benchmark");
  xTaskNotifyGive(acquisition_task);
  static esp32_imu::WindowRing<kWindowLength, kInputChannels, CONFIG_EDGE_WINDOW_HOP> ring;
  esp32_imu::ImuPreprocessor filter;
  int64_t last = 0, max_jitter = 0, sum_jitter = 0;
  uint32_t prev = 0, gaps = 0, intervals = 0;
  Reading item{};
  for (;;) {
    if (xQueueReceive(queue, &item, portMAX_DELAY) != pdTRUE) continue;
    if (last) {
      const auto jitter = std::abs(item.time_us - last - kPeriodUs);
      max_jitter = std::max(jitter, max_jitter);
      sum_jitter += jitter;
      ++intervals;
      if (item.sequence != prev + 1 || jitter > kPeriodUs / 2) {
        ring.Reset();
        filter = esp32_imu::ImuPreprocessor{};
        ++gaps;
        ESP_LOGW(kTag, "Sample discontinuity, gaps=%u", unsigned(gaps));
      }
    }
    last = item.time_us;
    prev = item.sequence;
#ifdef CONFIG_EDGE_RECORD_IMU
    Tag();
    std::printf("EDGE_IMU,%lld,%lu,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                static_cast<long long>(last), static_cast<unsigned long>(prev),
                item.raw[0], item.raw[1], item.raw[2], item.raw[3], item.raw[4], item.raw[5]);
#endif
    int8_t sample[kInputChannels];
    filter.Convert(item.raw, sample, input->params.scale, input->params.zero_point);
    static int64_t timestamps[kWindowLength] = {};
    static size_t cursor = 0;
    timestamps[cursor] = item.time_us;
    cursor = (cursor + 1) % kWindowLength;
    if (!ring.Push(sample, input->data.int8)) continue;
    const int64_t first_sample_us = timestamps[cursor];
    if (interpreter.Invoke() != kTfLiteOk) {
      ESP_LOGE(kTag, "Live inference failed");
      continue;
    }
    const auto prediction = ArgmaxInt8(interpreter.output(0)->data.int8, kNumClasses);
    const int64_t result_us = esp_timer_get_time();
    Tag();
    std::printf("class=%s seq=%u dropped=%u errors=%u gaps=%u "
             "jitter_abs_mean_us=%lld jitter_max_us=%lld queue=%u "
             "last_sample_to_result_us=%lld window_to_result_us=%lld\n",
             kClassNames[prediction], unsigned(prev), unsigned(item.dropped),
             unsigned(item.errors), unsigned(gaps),
             static_cast<long long>(intervals ? sum_jitter / intervals : 0),
             static_cast<long long>(max_jitter), unsigned(uxQueueMessagesWaiting(queue)),
             static_cast<long long>(result_us - item.time_us),
             static_cast<long long>(result_us - first_sample_us));
    LogMemory("stream");
#ifdef CONFIG_EDGE_USB_QUALIFICATION
    static int windows = 0;
    if (session[0] && ++windows == 100) {
      Tag();
      std::printf("EDGE_END\n");
      session[0] = '\0';
    }
#endif
    max_jitter = sum_jitter = intervals = 0;
  }
}
#endif

}  // namespace

extern "C" void app_main(void) {
#ifdef CONFIG_EDGE_USB_QUALIFICATION
  if (!ArmUsb()) return;
#endif
  Tag();
  std::printf("Loaded INT8 TFLM flatbuffer (%u bytes, shape=[1,1,%d,%d], classes=%d)\n",
           model_data_len, kWindowLength, kInputChannels, kNumClasses);

  if (!VerifyModelHash()) {
    ESP_LOGE(kTag, "Model SHA-256 mismatch");
    return;
  }
  LogMemory("boot");
  const tflite::Model* model = tflite::GetModel(model_data);
  if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
    ESP_LOGE(kTag, "TFLite schema mismatch (got %lu, expected %d)",
             model ? static_cast<unsigned long>(model->version()) : 0UL,
             TFLITE_SCHEMA_VERSION);
    return;
  }

  // Strictly register only the 5 TFLM operators used by IMUNet (no AllOpsResolver).
  static tflite::MicroMutableOpResolver<5> resolver;
  if (resolver.AddConv2D() != kTfLiteOk ||
      resolver.AddAveragePool2D() != kTfLiteOk ||
      resolver.AddFullyConnected() != kTfLiteOk ||
      resolver.AddReshape() != kTfLiteOk ||
      resolver.AddPad() != kTfLiteOk) {
    ESP_LOGE(kTag, "Failed to register IMUNet operators");
    return;
  }

  static tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       kTensorArenaSize);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    ESP_LOGE(kTag, "AllocateTensors() failed (arena=%u bytes)",
             static_cast<unsigned int>(kTensorArenaSize));
    return;
  }

  Tag();
  std::printf("AllocateTensors OK | arena_used_bytes=%u / %u\n",
           static_cast<unsigned int>(interpreter.arena_used_bytes()),
           static_cast<unsigned int>(kTensorArenaSize));

  TfLiteTensor* input = interpreter.input(0);
  const TfLiteTensor* output = interpreter.output(0);
  if (!ValidateTensorShapes(input, output)) {
    return;
  }

  if (!VerifyGolden(interpreter, input, output)) {
    ESP_LOGE(kTag, "Golden parity or benchmark FAILED");
    return;
  }
#ifndef CONFIG_EDGE_LIVE_IMU
  if (!Benchmark(interpreter, input)) abort();
  LogMemory("benchmark");
#else
  if (!ValidateSerial(interpreter)) {
#ifdef CONFIG_EDGE_USB_QUALIFICATION
    if (session[0]) return;  // Require manual reset. No benchmark or live data.
#endif
    abort();
  }
  ESP_ERROR_CHECK(imu.Init());
  queue = xQueueCreate(CONFIG_EDGE_QUEUE_DEPTH, sizeof(Reading));
  if (!queue || xTaskCreate(Acquire, "edge_sample", 4096, nullptr, 6, &acquisition_task) != pdPASS ||
      xTaskCreate(Infer, "edge_infer", 8192, &interpreter, 4, nullptr) != pdPASS) {
    ESP_LOGE(kTag, "Stream task allocation failed");
    abort();
  }
#endif
}
