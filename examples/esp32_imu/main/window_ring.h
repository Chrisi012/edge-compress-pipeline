#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace esp32_imu {

// Single owner: only the consumer writes the history or copies a window.
template <size_t Length, size_t Channels, size_t Hop>
class WindowRing {
 public:
  static_assert(Length > 0 && Hop > 0 && Hop <= Length);
  void Reset() { next_ = count_ = 0; }

  bool Push(const int8_t* sample, int8_t* output) {
    std::memcpy(data_[next_], sample, Channels);
    next_ = (next_ + 1) % Length;
    if (++count_ < Length) return false;
    const size_t tail = Length - next_;
    std::memcpy(output, data_[next_], tail * Channels);
    std::memcpy(output + tail * Channels, data_, next_ * Channels);
    count_ -= Hop;
    return true;
  }

 private:
  int8_t data_[Length][Channels]{};
  size_t next_ = 0;
  size_t count_ = 0;
};

}  // namespace esp32_imu
