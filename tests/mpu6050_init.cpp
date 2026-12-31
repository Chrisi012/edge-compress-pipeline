// Compile the actual sensor header against an ordered, fault-injecting I2C bus.
#include <cassert>
#include <cstdint>
#include <cstdio>

using i2c_port_t = int;
using esp_err_t = int;
constexpr int I2C_NUM_0 = 0, I2C_MODE_MASTER = 1, GPIO_PULLUP_ENABLE = 1;
constexpr int ESP_OK = 0, ESP_ERR_INVALID_RESPONSE = 0x108;
constexpr int kSampleRateHz = 50;
struct i2c_config_t {
  int mode, sda_io_num, scl_io_num, sda_pullup_en, scl_pullup_en;
  struct { uint32_t clk_speed; } master;
};

int step, fault;
int next() { return ++step == fault ? 0x107 : ESP_OK; }
int pdMS_TO_TICKS(int n) { return n; }
void vTaskDelay(int ticks) { assert(step == 4 && ticks == 100); }
int i2c_param_config(int, const i2c_config_t* c) {
  assert(step == 0 && c->sda_io_num == SDA && c->scl_io_num == SCL);
  return next();
}
int i2c_driver_install(int, int, int, int, int) {
  assert(step == 1);
  return next();
}
int i2c_master_write_read_device(int, uint8_t addr, const uint8_t* reg,
                                 size_t n, uint8_t* data, size_t count, int ms) {
  assert(step == 2 && addr == 0x69 && n == 1 && *reg == 0x75 && count == 1 && ms == 50);
  *data = fault == -1 ? 0x69 : 0x68;
  return next();
}
int i2c_master_write_to_device(int, uint8_t addr, const uint8_t* data, size_t n, int ms) {
  constexpr uint8_t expected[][2] = {{0x6b, 0}, {0x1a, 4}, {0x19, 19}, {0x1c, 0}, {0x1b, 0}};
  assert(step >= 3 && step < 8 && addr == 0x69 && n == 2 && ms == 50);
  assert(data[0] == expected[step - 3][0] && data[1] == expected[step - 3][1]);
  return next();
}

#include "mpu6050_i2c.h"

int main() {
  // AD0 high changes the address but a genuine MPU-6050 still reports 0x68.
  esp32_imu::Mpu6050I2c imu;
  for (fault = -1; fault <= 8; ++fault) {
    step = 0;
    const auto status = imu.Init([] { std::printf("@test "); });
    assert(status == (fault < 0 ? ESP_ERR_INVALID_RESPONSE : fault ? 0x107 : ESP_OK));
    assert(step == (fault < 0 ? 3 : fault ? fault : 8));
  }
}
