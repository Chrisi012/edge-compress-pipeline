// Exercise the firmware's command loop without serial devices, TFLM or real time.
#include <cassert>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#define CONFIG_EDGE_USB_QUALIFICATION 1

namespace fixture {
constexpr int kNumClasses = 5, kTfLiteOk = 0;
int64_t tick;
int64_t esp_timer_get_time() { return tick; }
void vTaskDelay(int ticks) { tick += ticks * 1000; }
unsigned esp_random() { return 0; }

struct Tensor {
  struct { uint8_t uint8[768]; int8_t int8[5]; } data;
  size_t bytes = 768;
};
namespace tflite {
struct MicroInterpreter {
  Tensor t{};
  int count = 0;
  Tensor* input(int) { return &t; }
  Tensor* output(int) { return &t; }
  int Invoke() { ++count; return kTfLiteOk; }
};
}
int ArgmaxInt8(const int8_t*, int) { return 0; }
int mbedtls_sha256(const uint8_t* input, size_t n, unsigned char* hash, int) {
  assert(n == 768);
  for (size_t i = 0; i < n; ++i) assert(input[i] == 0xab);
  ::memset(hash, 0, 32);
  return 0;
}

::std::string tx, rx, error, scenario;
int credits, predictions, syncs;
constexpr char tag[] = "89abcdef.11111111111111111111111111111111";

void deliver() {
  assert(tx.find(::std::string("@") + tag + " ") == 0 && rx.empty());
  if (tx.find("EDGE_FAIL") != tx.npos) {
    error = tx;
  } else if (tx.find("EDGE_VALIDATE ready") != tx.npos) {
    assert(tx.size() == 64);
    if (scenario != "timeout") rx = scenario == "wrong" ? "X" : "V";
  } else if (tx.find("EDGE_NEXT") != tx.npos) {
    ++credits;
    for (int i = 0; i < 32; ++i) rx += "ab";
    if (scenario == "bad_hex") rx = "aG";
    if (scenario == "short") rx = "a";
  } else if (tx.find("EDGE_PRED") != tx.npos) {
    ++predictions;
    if (scenario != "no_command")
      rx = predictions == 40 || scenario == "early_exit" ? "X" : "V";
  } else {
    assert(false);
  }
  tx.clear();
}

// Model the C3 VFS's CRLF conversion. A full endpoint packet alone does
// not complete the host transfer. A short packet or fsync's ZLP does.
namespace std {
using ::std::memcpy;
using ::std::snprintf;
int printf(const char* fmt, ...) {
  char buf[256];
  va_list args;
  va_start(args, fmt);
  int n = ::vsnprintf(buf, sizeof buf, fmt, args);
  va_end(args);
  assert(n > 0 && n < int(sizeof buf));
  for (int i = 0; i < n; ++i) {
    if (buf[i] == '\n') tx += '\r';
    tx += buf[i];
    if (buf[i] == '\n' && tx.size() % 64) deliver();
  }
  return n;
}
int fflush(FILE*) { return 0; }
int getchar() {
  if (rx.empty()) return EOF;
  int c = rx.front();
  rx.erase(0, 1);
  return c;
}
}
int fsync(int) {
  ++syncs;
  if (scenario == "sync_error" && syncs == 1) return -1;
  if (scenario != "no_zlp" && !tx.empty()) deliver();
  return 0;
}

#include "transport.inc"

void run(const char* mode, const char* failure = nullptr) {
  scenario = mode;
  tick = credits = predictions = syncs = 0;
  rx.clear();
  tx.clear();
  error.clear();
  ::strcpy(session, tag);
  tflite::MicroInterpreter interpreter;
  bool ok = ValidateSerial(interpreter);
  assert(ok == (failure == nullptr));
  if (ok) {
    assert(credits == 960 && predictions == 40 && interpreter.count == 40);
    assert(syncs == 1001 && rx.empty() && tx.empty() && error.empty());
  } else if (scenario == "no_zlp") {
    assert(credits == 0 && tick == 2000000);
    assert(error.find("EDGE_VALIDATE ready\r\n@") != error.npos);
  } else {
    assert(error.find(failure) != error.npos);
  }
}
}

int main() {
  using fixture::run;
  run("no_zlp", "timeout");
  run("normal");
  run("sync_error", "stage=ready_flush");
  run("timeout", "stage=start_timeout row=0 digit=-1 rx=-1 wait_us=2000000");
  run("wrong", "stage=expected_V row=0 digit=-1 rx=88");
  run("bad_hex", "stage=invalid_hex row=0 digit=1 rx=71");
  run("short", "stage=hex_timeout row=0 digit=1 rx=-1 wait_us=2000000");
  run("early_exit", "stage=expected_V row=0 digit=-1 rx=88");
  run("no_command", "stage=command_timeout row=0 digit=-1 rx=-1 wait_us=2000000");
}
