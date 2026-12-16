#pragma once

#include <cmath>
#include <cstdint>

#include "sensor_params.h"

namespace esp32_imu {

// Keep one instance for the stream. Initialize at rest and retain gravity
// across window boundaries. Raw order is ax, ay, az [g], gx, gy, gz [deg/s].
class ImuPreprocessor {
 public:
  void Convert(const float (&raw)[6], int8_t* output, float scale, int32_t zp) {
    static_assert(kInputChannels == 6, "MPU-6050 requires six channels");
    for (int axis = 0; axis < 3; ++axis) {
      const int mapping = kSensorAxes[axis];
      const int source = std::abs(mapping) - 1;
      const float sign = mapping < 0 ? -1.0f : 1.0f;
      float acc = sign * raw[source];
      float gyro = sign * raw[source + 3];
      if constexpr (kBodyMotion) {
        // Causal 0.3 Hz gravity estimate for the UCI-HAR body channels.
        if (!initialized_) gravity_[axis] = acc;
        gravity_[axis] += kGravityAlpha * (acc - gravity_[axis]);
        acc -= gravity_[axis];
        gyro *= 0.017453292519943295f;
      }
      output[axis] = QuantizeNormalizedToInt8(NormalizeSensorChannel(acc, axis), scale, zp);
      output[axis + 3] = QuantizeNormalizedToInt8(
          NormalizeSensorChannel(gyro, axis + 3), scale, zp);
    }
    initialized_ = true;
  }

 private:
  float gravity_[3]{};
  bool initialized_ = false;
};

}  // namespace esp32_imu
