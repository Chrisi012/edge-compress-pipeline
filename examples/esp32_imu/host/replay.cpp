// Feed timestamped, scaled samples from recording.py through the firmware code.
#include <cstdint>
#include <cstdlib>
#include <iostream>

#include "imu_preprocessing.h"
#include "test_sample.h"
#include "window_ring.h"

#ifndef EDGE_REPLAY_HOP
#define EDGE_REPLAY_HOP 64
#endif

int main() {
  esp32_imu::ImuPreprocessor filter;
  esp32_imu::WindowRing<kWindowLength, kInputChannels, EDGE_REPLAY_HOP> ring;
  int8_t codes[6], window[kWindowLength * kInputChannels];
  int reset;
  float raw[6];
  while (std::cin >> reset) {
    for (auto& value : raw) if (!(std::cin >> value)) return 2;
    if (reset) {
      ring.Reset();
      filter = {};
    }
    filter.Convert(raw, codes, kTestSampleInputScale, kTestSampleInputZeroPoint);
    if (ring.Push(codes, window))
      std::cout.write(reinterpret_cast<char*>(window), sizeof(window));
  }
  return std::cin.eof() ? 0 : 2;
}
