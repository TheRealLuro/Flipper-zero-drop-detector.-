# Host check for model.c: runs the firmware's own forward pass on a PC.
#   cmake -S flipper-zero/drop-dect/test -B build-host
#   cmake --build build-host --config Release
#   ctest --test-dir build-host -C Release --output-on-failure
cmake_minimum_required(VERSION 3.16)
project(drop_dect_host_test C)

set(CMAKE_C_STANDARD 11)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(APP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(RUN_DIR ${APP_DIR}/../../model/runs/2026-05-27_08-04-51)

add_executable(model_host_test model_host_test.c ${APP_DIR}/model.c)
target_include_directories(model_host_test PRIVATE ${APP_DIR})
target_compile_definitions(model_host_test PRIVATE MODEL_HOST_TEST _CRT_SECURE_NO_WARNINGS)
if(MSVC)
    target_compile_options(model_host_test PRIVATE /W4)
else()
    target_compile_options(model_host_test PRIVATE -Wall -Wextra)
    target_link_libraries(model_host_test PRIVATE m)
endif()

enable_testing()
# The shipped weights must score what the run they came from recorded.
add_test(NAME shipped_model_reproduces_metrics
    COMMAND model_host_test ${APP_DIR}/assets/model.json ${RUN_DIR}/TEST.bin ${RUN_DIR}/metrics.json)
