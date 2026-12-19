set(REQUIRED_EXPORT_FILES
    "model_data.h"
    "model_data.cc"
    "sensor_params.h"
    "test_sample.h"
)

foreach(export_file IN LISTS REQUIRED_EXPORT_FILES)
    if(NOT EXISTS "${CMAKE_CURRENT_LIST_DIR}/${export_file}")
        message(FATAL_ERROR
            "Missing exported model file '${export_file}' in ${CMAKE_CURRENT_LIST_DIR}.\n"
            "Run the Stage 4 export first, then copy the generated firmware files:\n"
            "  python run_pipeline.py --config configs/imu_esp32_uci_har.yaml\n"
            "  cp artifacts/imu_esp32_uci_har_v1/{model_data.h,model_data.cc,sensor_params.h,test_sample.h} examples/esp32_imu/main/"
        )
    endif()
endforeach()

idf_component_register(
    SRCS "main.cpp" "model_data.cc"
    INCLUDE_DIRS "."
    REQUIRES driver esp_timer esp-tflite-micro esp_partition app_update bootloader_support mbedtls
)

file(SHA256 "${CMAKE_CURRENT_LIST_DIR}/test_sample.h" GOLDEN_HEADER_SHA)
target_compile_definitions(${COMPONENT_LIB} PRIVATE EDGE_GOLDEN_SHA="${GOLDEN_HEADER_SHA}")
target_compile_features(${COMPONENT_LIB} PRIVATE cxx_std_17)
