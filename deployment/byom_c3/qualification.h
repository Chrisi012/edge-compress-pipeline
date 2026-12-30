#pragma once

#include <cstdarg>

#include "esp_heap_caps.h"
#include "esp_image_format.h"
#include "esp_mac.h"
#include "esp_ota_ops.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

// Included only by the opt-in, single-task USB diagnostic.
namespace {
char session[50];  // boot.campaign
mbedtls_sha256_context transcript;

void Hex(const uint8_t* src, size_t count, char* dst) {
  constexpr char digits[] = "0123456789abcdef";
  for (size_t i = 0; i < count; ++i) {
    *dst++ = digits[src[i] >> 4];
    *dst++ = digits[src[i] & 15];
  }
  *dst = '\0';
}

bool Record(const char* fmt, ...) {
  char line[384];
  const int prefix = std::snprintf(line, sizeof(line), "@%s ", session);
  if (prefix != 51) return false;
  va_list args;
  va_start(args, fmt);
  const int n = std::vsnprintf(line + prefix, sizeof(line) - prefix, fmt, args);
  va_end(args);
  if (n <= 0 || size_t(n + prefix + 2) > sizeof(line)) return false;
  line[prefix + n] = '\n';
  line[prefix + n + 1] = '\0';
  if (mbedtls_sha256_update(&transcript, reinterpret_cast<uint8_t*>(line), prefix + n + 1))
    return false;
  if (std::fputs(line, stdout) < 0 || std::fflush(stdout)) return false;
  vTaskDelay(2);
  return true;
}

int ReadUntil(int64_t deadline) {
  while (esp_timer_get_time() < deadline) {
    const int c = std::getchar();
    if (c != EOF) return c;
    clearerr(stdin);
    vTaskDelay(1);
  }
  return EOF;
}

bool Arm(const uint8_t* payload) {
  uint8_t mac[6], boot[8];
  if (esp_efuse_mac_get_default(mac) != ESP_OK) return false;
  esp_fill_random(boot, sizeof(boot));
  char device[13], nonce[17];
  Hex(mac, sizeof(mac), device);
  Hex(boot, sizeof(boot), nonce);
  // One paste, under the 64-byte USB FIFO size. No second attempt this boot.
  const auto expiry = esp_timer_get_time() + 300000000;
  int cmd = EOF;
  while (cmd == EOF && esp_timer_get_time() < expiry) {
    std::printf("BYOM_ARM %s %s\n", nonce, device);
    std::fflush(stdout);
    cmd = ReadUntil(esp_timer_get_time() + 1000000);
  }
  if (cmd != 'Q') return false;
  const auto deadline = esp_timer_get_time() + 5000000;
  for (int i = 0; i < 16; ++i) {
    if (ReadUntil(deadline) != nonce[i]) return false;
    session[i] = nonce[i];
  }
  session[16] = '.';
  for (int i = 17; i < 49; ++i) {
    const int c = ReadUntil(deadline);
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    session[i] = static_cast<char>(c);
  }

  const auto* app = esp_ota_get_running_partition();
  if (!app) return false;
  const esp_partition_pos_t part{app->address, app->size};
  esp_image_metadata_t meta{};
  if (esp_image_verify(ESP_IMAGE_VERIFY_SILENT, &part, &meta) != ESP_OK ||
      !meta.image_len || meta.image_len > 256 * 1024) return false;
  esp_partition_mmap_handle_t mapping;
  const void* image = nullptr;
  if (esp_partition_mmap(app, 0, meta.image_len, ESP_PARTITION_MMAP_DATA, &image, &mapping) != ESP_OK)
    return false;
  uint8_t hash[32];
  const int status = mbedtls_sha256(static_cast<const uint8_t*>(image), meta.image_len, hash, 0);
  esp_partition_munmap(mapping);
  if (status) return false;
  char binary[65], data[65];
  Hex(hash, 32, binary);
  Hex(payload, 32, data);
  mbedtls_sha256_init(&transcript);
  return !mbedtls_sha256_starts(&transcript, 0) &&
         Record("BEGIN 1 esp32c3 %s %s %u %s %s %zu %d", device, binary,
                unsigned(meta.image_len), kModelSha, data, kVectors, kTolerance);
}

bool InputHash(const int8_t* codes, uint8_t* digest) {
  return !mbedtls_sha256(reinterpret_cast<const uint8_t*>(codes), kInputBytes, digest, 0);
}

bool Vector(size_t i, const uint8_t* digest, const int8_t* codes) {
  char hex[97];
  Hex(digest, 32, hex);
  if (!Record("INPUT %zu %s", i, hex)) return false;
  for (size_t off = 0; off < kOutputBytes; off += 48) {
    const size_t count = kOutputBytes - off;
    Hex(reinterpret_cast<const uint8_t*>(codes + off), count < 48 ? count : 48, hex);
    if (!Record("OUTPUT %zu %zu %s", i, off, hex)) return false;
  }
  return true;
}

bool Benchmark(tflite::MicroInterpreter& engine, TfLiteTensor* input, const int8_t* first) {
  // Same warmup, sample count and input policy as the IMU firmware.
  std::memcpy(input->data.int8, first, kInputBytes);
  for (int i = 0; i < 10; ++i)
    if (engine.Invoke() != kTfLiteOk) return false;
  uint32_t samples[100];
  const auto start = esp_timer_get_time();
  for (auto& sample : samples) {
    const auto t = esp_timer_get_time();
    if (engine.Invoke() != kTfLiteOk) return false;
    const auto duration = esp_timer_get_time() - t;
    if (duration <= 0 || duration > UINT32_MAX) return false;
    sample = static_cast<uint32_t>(duration);
  }
  const auto elapsed = esp_timer_get_time() - start;
  if (!Record("BENCH 0 10 100 %lld", static_cast<long long>(elapsed))) return false;
  for (size_t i = 0; i < 100; ++i)
    if (!Record("US %zu %u", i, unsigned(samples[i]))) return false;
  constexpr auto caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
  multi_heap_info_t info{};
  heap_caps_get_info(&info, caps);
  return Record("MEM %zu %zu %zu %zu %zu", engine.arena_used_bytes(), kArenaBytes,
                heap_caps_get_total_size(caps), info.total_free_bytes, info.minimum_free_bytes);
}

void Finish() {
  uint8_t digest[32];
  if (mbedtls_sha256_finish(&transcript, digest)) {
    std::printf("BYOM_FAIL stage=digest\n");
    return;
  }
  char hex[65];
  Hex(digest, 32, hex);
  std::printf("@%s END %s\n", session, hex);
  std::fflush(stdout);
}
}  // namespace
