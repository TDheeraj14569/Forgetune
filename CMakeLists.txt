cmake_minimum_required(VERSION 3.20)
project(ForgeTune VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Position independent code for shared library compatibility
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options(-Wall -Wextra -fno-signed-zeros)
elseif(MSVC)
    add_compile_options(/W4 /fp:precise)
endif()

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Core library sources
set(FORGETUNE_SOURCES
    src/ir.cpp
    src/graph_verifier.cpp
    src/interpreter.cpp
    src/pass_manager.cpp
    src/optimizer.cpp
    src/fusion.cpp
    src/codegen.cpp
    src/json_io.cpp
    src/memory_planner.cpp
)

# Library target
add_library(forgetune_lib STATIC ${FORGETUNE_SOURCES})
target_include_directories(forgetune_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# CLI compiler engine executable
add_executable(forgetune_engine src/main.cpp)
target_link_libraries(forgetune_engine PRIVATE forgetune_lib)
set_target_properties(forgetune_engine PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
)

# C++ native test suite
add_executable(forgetune_test_suite tests/cpp/test_main.cpp)
target_link_libraries(forgetune_test_suite PRIVATE forgetune_lib)
set_target_properties(forgetune_test_suite PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
)

option(FORGETUNE_BUILD_TEST_HOOKS "Embed native C++ test harness hooks into the Python extension" OFF)

# Pybind11 extension target (if pybind11 is discovered)
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
    find_package(Python3 COMPONENTS Interpreter Development QUIET)
    if(Python3_FOUND)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmake
            OUTPUT_VARIABLE pybind11_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(pybind11_DIR)
            find_package(pybind11 CONFIG QUIET PATHS "${pybind11_DIR}")
        endif()
    endif()
endif()
if(pybind11_FOUND)
    if(FORGETUNE_BUILD_TEST_HOOKS)
        pybind11_add_module(_forgetune_cpp src/bindings.cpp tests/cpp/test_main.cpp)
        target_compile_definitions(_forgetune_cpp PRIVATE FORGETUNE_EXCLUDE_MAIN FORGETUNE_BUILD_TEST_HOOKS)
    else()
        pybind11_add_module(_forgetune_cpp src/bindings.cpp)
    endif()
    target_link_libraries(_forgetune_cpp PRIVATE forgetune_lib)
    set_target_properties(_forgetune_cpp PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/forgetune"
    )
endif()

enable_testing()
add_test(NAME CppNativeTestSuite COMMAND forgetune_test_suite)
