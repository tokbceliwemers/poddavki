cmake_minimum_required(VERSION 3.15)
project(poddavki VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Optimization flags (Using persistent C++ std::thread pool, zero handle leakage)
if(MSVC)
    add_compile_options(/O2 /Oi /Ot /Ox /arch:AVX2 /fp:fast /W4)
else()
    add_compile_options(-O3 -march=native -mavx2 -mbmi -mbmi2 -funroll-loops -fomit-frame-pointer -ffast-math -Wall -Wextra)
endif()

include_directories(include)

# Core library source files
set(CORE_SOURCES
    src/poddavki_tables.cpp
    src/poddavki_board.cpp
    src/poddavki_movegen.cpp
    src/poddavki_game.cpp
    src/poddavki_ai.cpp
    src/poddavki_searcher.cpp
    src/poddavki_mcts.cpp
    src/poddavki_vec_env.cpp
    src/poddavki_c_api.cpp
)

# 1. Shared library for Python / C API
add_library(poddavki_engine SHARED ${CORE_SOURCES})

# 2. Main CLI executable
add_executable(poddavki src/main.cpp ${CORE_SOURCES})

# 3. Unit tests executables
add_executable(poddavki_test src/test_engine.cpp ${CORE_SOURCES})
add_executable(test_engine_rules tests/test_engine_rules.cpp ${CORE_SOURCES})
add_executable(test_vec_env tests/test_vec_env.cpp ${CORE_SOURCES})

# Set output directories
set_target_properties(poddavki_engine PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
