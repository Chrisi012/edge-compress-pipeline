#include <cstdio>
#include <cstring>

#include "mbedtls/sha256.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#include "compare.h"
#include "model_data.h"
#if BYOM_QUALIFICATION
#include "qualification.h"
#endif

namespace {
alignas(16) uint8_t arena[kArenaBytes];

template <size_t Rank>
bool Matches(const TfLiteTensor* t, const int (&shape)[Rank], size_t bytes,
             float scale, int zero) {
  if (!t || !t->dims || !t->data.int8 || t->type != kTfLiteInt8 ||
      t->dims->size != int(Rank) || t->bytes != bytes ||
      t->params.scale != scale || t->params.zero_point != zero) return false;
  for (size_t i = 0; i < Rank; ++i) {
    if (t->dims->data[i] != shape[i]) return false;
  }
  return true;
}

const char* Diagnose() {
  unsigned char digest[32];
  if (mbedtls_sha256(kPayload, kPayloadBytes, digest, 0) != 0 ||
      std::memcmp(digest, kPayloadDigest, sizeof(digest))) return "payload";
  const auto* model = tflite::GetModel(kPayload);
  if (!model || model->version() != TFLITE_SCHEMA_VERSION) return "schema";
  static Resolver resolver;
  if (!Register(resolver)) return "resolver";
  static tflite::MicroInterpreter interpreter(model, resolver, arena, sizeof(arena));
  if (interpreter.AllocateTensors() != kTfLiteOk) return "allocation";
  if (interpreter.inputs_size() != 1 || interpreter.outputs_size() != 1) return "arity";
  auto* input = interpreter.input(0);
  const auto* output = interpreter.output(0);
  if (!Matches(input, kInputShape, kInputBytes, kInputScale, kInputZero) ||
      !Matches(output, kOutputShape, kOutputBytes, kOutputScale, kOutputZero)) return "metadata";
#if BYOM_QUALIFICATION
  if (!Arm(digest)) return "session";
#else
  std::printf("BYOM_BEGIN model=%s vectors=%zu arena_used=%zu\n",
              kModelSha, kVectors, interpreter.arena_used_bytes());
#endif
  const auto* inputs = reinterpret_cast<const int8_t*>(kPayload + kModelBytes);
  const auto* expected = inputs + kVectors * kInputBytes;
  bool passed = true;
  for (size_t i = 0; i < kVectors; ++i) {
    std::memcpy(input->data.int8, inputs + i * kInputBytes, kInputBytes);
#if BYOM_QUALIFICATION
    if (!InputHash(input->data.int8, digest)) return "input";
#endif
    if (interpreter.Invoke() != kTfLiteOk) return "invoke";
    if (!Matches(output, kOutputShape, kOutputBytes, kOutputScale, kOutputZero)) return "output";
    const auto result = Compare(output->data.int8, expected + i * kOutputBytes, kOutputBytes);
    const bool ok = result.max_error <= kTolerance && (!kCheckWinner || result.winner_matches);
#if BYOM_QUALIFICATION
    if (!Vector(i, digest, output->data.int8)) return "vector";
#else
    std::printf("BYOM_VECTOR index=%zu elements=%zu changed=%zu max_int8_diff=%d pass=%d\n",
                i, kOutputBytes, result.changed, result.max_error, int(ok));
#endif
    passed &= ok;
  }
#if BYOM_QUALIFICATION
  if (passed && !Benchmark(interpreter, input, inputs)) return "benchmark";
#endif
  return passed ? nullptr : "parity";
}
}  // namespace

extern "C" void app_main() {
  const char* failure = Diagnose();
  if (failure) std::printf("BYOM_FAIL stage=%s\n", failure);
#if BYOM_QUALIFICATION
  else Finish();
#else
  else std::printf("BYOM_PASS vectors=%zu elements=%zu\n", kVectors, kVectors * kOutputBytes);
#endif
}
