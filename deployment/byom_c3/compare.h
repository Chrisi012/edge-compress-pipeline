#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

struct Comparison {
  int max_error;
  size_t changed;
  bool winner_matches;
};

// Promote both signed codes before subtraction. Never stop at the first
// mismatch or reduce spatial outputs to one class.
inline Comparison Compare(const int8_t* actual, const int8_t* reference,
                          size_t count) {
  Comparison result{0, 0, true};
  size_t a = 0, b = 0;
  for (size_t i = 0; i < count; ++i) {
    const int error = std::abs(int(actual[i]) - int(reference[i]));
    if (error > result.max_error) result.max_error = error;
    if (error) ++result.changed;
    if (actual[i] > actual[a]) a = i;
    if (reference[i] > reference[b]) b = i;
  }
  result.winner_matches = a == b;
  return result;
}
