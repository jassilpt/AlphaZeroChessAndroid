cmake_minimum_required(VERSION 3.22.1)
project("alphazero_native" LANGUAGES CXX)

add_library(
    alphazero_native
    SHARED
    resnet_native.cpp
)

target_compile_features(alphazero_native PRIVATE cxx_std_17)
target_compile_options(alphazero_native PRIVATE -O3 -ffast-math)

if(ANDROID_ABI STREQUAL "armeabi-v7a")
    target_compile_options(alphazero_native PRIVATE -mfpu=neon)
endif()

find_library(log-lib log)
target_link_libraries(alphazero_native ${log-lib})
