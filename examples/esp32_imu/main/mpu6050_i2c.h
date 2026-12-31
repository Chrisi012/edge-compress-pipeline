#ifndef ESP32_IMU_MPU6050_I2C_H_
#define ESP32_IMU_MPU6050_I2C_H_

#include <cstdint>
#include <cstdio>

#include "driver/i2c.h"
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "sdkconfig.h"
#include "sensor_params.h"
#include "freertos/task.h"

#ifndef MPU6050_I2C_PORT
#define MPU6050_I2C_PORT I2C_NUM_0
#endif

#ifndef MPU6050_I2C_ADDR
#define MPU6050_I2C_ADDR 0x68
#endif

#if defined(CONFIG_EDGE_C3_SUPERMINI) || defined(CONFIG_EDGE_USB_QUALIFICATION)
#if !defined(CONFIG_IDF_TARGET_ESP32C3) || !CONFIG_IDF_TARGET_ESP32C3
#error "SuperMini wiring requires ESP32-C3"
#endif
#if (defined(MPU6050_I2C_SDA_PIN) && MPU6050_I2C_SDA_PIN != 6) || \
    (defined(MPU6050_I2C_SCL_PIN) && MPU6050_I2C_SCL_PIN != 7)
#error "SuperMini wiring conflicts with I2C pin overrides"
#endif
#ifndef MPU6050_I2C_SDA_PIN
#define MPU6050_I2C_SDA_PIN 6
#endif
#ifndef MPU6050_I2C_SCL_PIN
#define MPU6050_I2C_SCL_PIN 7
#endif
#else
#ifndef MPU6050_I2C_SDA_PIN
#if defined(CONFIG_IDF_TARGET_ESP32C3) && CONFIG_IDF_TARGET_ESP32C3
#define MPU6050_I2C_SDA_PIN 8
#else
#define MPU6050_I2C_SDA_PIN 21
#endif
#endif

#ifndef MPU6050_I2C_SCL_PIN
#if defined(CONFIG_IDF_TARGET_ESP32C3) && CONFIG_IDF_TARGET_ESP32C3
#define MPU6050_I2C_SCL_PIN 9
#else
#define MPU6050_I2C_SCL_PIN 22
#endif
#endif
#endif

namespace esp32_imu {

struct ImuSample {
  float ax;  // Accelerometer X [g]
  float ay;  // Accelerometer Y [g]
  float az;  // Accelerometer Z [g]
  float gx;  // Gyroscope X [deg/s]
  float gy;  // Gyroscope Y [deg/s]
  float gz;  // Gyroscope Z [deg/s]
};

class Mpu6050I2c {
 public:
  static constexpr uint8_t kRegWhoAmI = 0x75;
  static constexpr uint8_t kWhoAmI = 0x68;  // AD0 changes the bus address only.
  static constexpr uint8_t kRegPwrMgmt1 = 0x6B;
  static constexpr uint8_t kRegGyroConfig = 0x1B;
  static constexpr uint8_t kRegAccelConfig = 0x1C;
  static constexpr uint8_t kRegAccelXoutH = 0x3B;

  // Sensitivity scale factors matching +/-2g and +/-250 deg/s full-scale ranges.
  static constexpr float kAccelLsbPerG = 16384.0f;
  static constexpr float kGyroLsbPerDps = 131.0f;

  explicit Mpu6050I2c(int sda_pin = MPU6050_I2C_SDA_PIN,
                      int scl_pin = MPU6050_I2C_SCL_PIN,
                      i2c_port_t port = MPU6050_I2C_PORT,
                      uint8_t address = MPU6050_I2C_ADDR,
                      uint32_t clk_hz = 400000U)
      : sda_pin_(sda_pin),
        scl_pin_(scl_pin),
        port_(port),
        address_(address),
        clk_hz_(clk_hz) {}

  esp_err_t Init(void (*tag)() = nullptr) const {
    const auto fail = [&](const char* op, esp_err_t error, int observed = -1) {
      if (tag) tag();
      std::printf("EDGE_FAIL stage=imu_init op=%s sda=%d scl=%d addr=0x%02x err=0x%x",
                  op, sda_pin_, scl_pin_, unsigned(address_), unsigned(error));
      if (observed >= 0)
        std::printf(" expected=0x%02x observed=0x%02x", unsigned(kWhoAmI), unsigned(observed));
      std::printf("\n");
      return error;
    };
    i2c_config_t conf = {};
    conf.mode = I2C_MODE_MASTER;
    conf.sda_io_num = sda_pin_;
    conf.scl_io_num = scl_pin_;
    conf.sda_pullup_en = GPIO_PULLUP_ENABLE;
    conf.scl_pullup_en = GPIO_PULLUP_ENABLE;
    conf.master.clk_speed = clk_hz_;

    esp_err_t err = i2c_param_config(port_, &conf);
    if (err != ESP_OK) return fail("bus_config", err);
    err = i2c_driver_install(port_, conf.mode, 0, 0, 0);
    if (err != ESP_OK) return fail("driver_install", err);

    // Check identity before writing any configuration to the addressed device.
    uint8_t id = 0;
    err = i2c_master_write_read_device(port_, address_, &kRegWhoAmI, 1, &id, 1,
                                       pdMS_TO_TICKS(50));
    if (err != ESP_OK) return fail("who_am_i_read", err);
    if (id != kWhoAmI) return fail("who_am_i", ESP_ERR_INVALID_RESPONSE, id);

    // Wake MPU-6050 (clear sleep bit) and select +/-2g and +/-250 deg/s ranges.
    err = WriteReg(kRegPwrMgmt1, 0x00);
    if (err != ESP_OK) return fail("wake", err);
    vTaskDelay(pdMS_TO_TICKS(100));
    // DLPF enabled: the internal gyroscope sample clock is 1 kHz.
    static_assert(kSampleRateHz == 50 || kSampleRateHz == 100);
    err = WriteReg(0x1A, kSampleRateHz == 50 ? 4 : 3);
    if (err != ESP_OK) return fail("dlpf", err);
    err = WriteReg(0x19, static_cast<uint8_t>(1000 / kSampleRateHz - 1));
    if (err != ESP_OK) return fail("sample_rate", err);
    err = WriteReg(kRegAccelConfig, 0x00);
    if (err != ESP_OK) return fail("accel_range", err);
    err = WriteReg(kRegGyroConfig, 0x00);
    return err == ESP_OK ? ESP_OK : fail("gyro_range", err);
  }

  esp_err_t ReadSample(ImuSample& out) const {
    uint8_t reg = kRegAccelXoutH;
    uint8_t raw[14] = {};
    esp_err_t err = i2c_master_write_read_device(
        port_, address_, &reg, 1, raw, sizeof(raw), pdMS_TO_TICKS(50));
    if (err != ESP_OK) {
      return err;
    }

    const int16_t raw_ax = static_cast<int16_t>((raw[0] << 8) | raw[1]);
    const int16_t raw_ay = static_cast<int16_t>((raw[2] << 8) | raw[3]);
    const int16_t raw_az = static_cast<int16_t>((raw[4] << 8) | raw[5]);
    const int16_t raw_gx = static_cast<int16_t>((raw[8] << 8) | raw[9]);
    const int16_t raw_gy = static_cast<int16_t>((raw[10] << 8) | raw[11]);
    const int16_t raw_gz = static_cast<int16_t>((raw[12] << 8) | raw[13]);

    out.ax = static_cast<float>(raw_ax) / kAccelLsbPerG;
    out.ay = static_cast<float>(raw_ay) / kAccelLsbPerG;
    out.az = static_cast<float>(raw_az) / kAccelLsbPerG;
    out.gx = static_cast<float>(raw_gx) / kGyroLsbPerDps;
    out.gy = static_cast<float>(raw_gy) / kGyroLsbPerDps;
    out.gz = static_cast<float>(raw_gz) / kGyroLsbPerDps;
    return ESP_OK;
  }

 private:
  esp_err_t WriteReg(uint8_t reg, uint8_t value) const {
    const uint8_t payload[2] = {reg, value};
    return i2c_master_write_to_device(
        port_, address_, payload, sizeof(payload), pdMS_TO_TICKS(50));
  }

  int sda_pin_;
  int scl_pin_;
  i2c_port_t port_;
  uint8_t address_;
  uint32_t clk_hz_;
};

}  // namespace esp32_imu

#endif  // ESP32_IMU_MPU6050_I2C_H_
