cmake_minimum_required(VERSION 3.26)
project(macseek LANGUAGES C CXX OBJCXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
find_program(CCACHE ccache)
if(CCACHE)
  set(CMAKE_CXX_COMPILER_LAUNCHER ${CCACHE})
  set(CMAKE_OBJCXX_COMPILER_LAUNCHER ${CCACHE})
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -mcpu=native -DNDEBUG")
set(CMAKE_OBJCXX_FLAGS_RELEASE "-O3 -mcpu=native -DNDEBUG")
set(CMAKE_OBJCXX_FLAGS "${CMAKE_OBJCXX_FLAGS} -fobjc-arc")

# ---- Metal kernels: bundle src/kernels/*.metal into build/macseek.metal, compile-check with `metalc`
# (newLibraryWithSource, Metal 4), and precompile build/macseek.metallib when `xcrun metal` + `xcrun metallib`
# are available (falling back cleanly to build/macseek.metal when offline Metal CLI tools are absent). ----
add_executable(metalc ${CMAKE_SOURCE_DIR}/tools/metalc/metalc.mm)
target_compile_options(metalc PRIVATE -fobjc-arc)
target_link_libraries(metalc PRIVATE "-framework Metal" "-framework Foundation")
file(GLOB METAL_SRCS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/kernels/*.metal)
file(GLOB METAL_HDRS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/kernels/*.h)
set(METALLIB_SRC ${CMAKE_BINARY_DIR}/macseek.metal)
set(METALLIB_BIN ${CMAKE_BINARY_DIR}/macseek.metallib)
find_program(XCRUN_EXECUTABLE xcrun)
set(HAVE_OFFLINE_METAL FALSE)
if(XCRUN_EXECUTABLE)
  execute_process(COMMAND ${XCRUN_EXECUTABLE} -sdk macosx -f metal
                  RESULT_VARIABLE _metal_rc OUTPUT_QUIET ERROR_QUIET)
  execute_process(COMMAND ${XCRUN_EXECUTABLE} -sdk macosx -f metallib
                  RESULT_VARIABLE _metallib_rc OUTPUT_QUIET ERROR_QUIET)
  if(_metal_rc EQUAL 0 AND _metallib_rc EQUAL 0)
    set(HAVE_OFFLINE_METAL TRUE)
  endif()
endif()
if(HAVE_OFFLINE_METAL)
  message(STATUS "MacSeek: offline Metal CLI found; precompiling ${METALLIB_BIN} (fallback: ${METALLIB_SRC})")
  set(METALLIB ${METALLIB_BIN})
  add_custom_command(OUTPUT ${METALLIB_SRC} ${METALLIB_BIN}
    COMMAND metalc --metallib ${METALLIB_BIN} ${METALLIB_SRC} ${METAL_SRCS}
    DEPENDS metalc ${METAL_SRCS} ${METAL_HDRS} VERBATIM)
  add_custom_target(metallib ALL DEPENDS ${METALLIB_SRC} ${METALLIB_BIN})
else()
  message(STATUS "MacSeek: offline Metal CLI unavailable; using bundled source ${METALLIB_SRC}")
  set(METALLIB ${METALLIB_SRC})
  add_custom_command(OUTPUT ${METALLIB_SRC}
    COMMAND metalc ${METALLIB_SRC} ${METAL_SRCS}
    DEPENDS metalc ${METAL_SRCS} ${METAL_HDRS} VERBATIM)
  add_custom_target(metallib ALL DEPENDS ${METALLIB_SRC})
endif()

# ---- engine library: every module dir under src/ except app ----
file(GLOB_RECURSE LIB_SRCS CONFIGURE_DEPENDS
  ${CMAKE_SOURCE_DIR}/src/core/*.cpp ${CMAKE_SOURCE_DIR}/src/core/*.mm
  ${CMAKE_SOURCE_DIR}/src/gguf/*.cpp ${CMAKE_SOURCE_DIR}/src/store/*.cpp ${CMAKE_SOURCE_DIR}/src/store/*.mm
  ${CMAKE_SOURCE_DIR}/src/kernels/*.cpp ${CMAKE_SOURCE_DIR}/src/kernels/*.mm
  ${CMAKE_SOURCE_DIR}/src/model/*.cpp ${CMAKE_SOURCE_DIR}/src/model/*.mm
  ${CMAKE_SOURCE_DIR}/src/tok/*.cpp ${CMAKE_SOURCE_DIR}/src/sample/*.cpp ${CMAKE_SOURCE_DIR}/src/sample/*.mm
  ${CMAKE_SOURCE_DIR}/src/server/*.cpp)
add_library(macseek_lib STATIC ${LIB_SRCS})
target_include_directories(macseek_lib PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(macseek_lib PUBLIC
  MACSEEK_METALLIB="${METALLIB}"
  MACSEEK_METAL_SOURCE="${METALLIB_SRC}")
target_link_libraries(macseek_lib PUBLIC "-framework Metal" "-framework Foundation" "-framework QuartzCore" "-framework ImageIO" "-framework CoreGraphics")
add_dependencies(macseek_lib metallib)

file(GLOB APP_SRCS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/app/*.cpp ${CMAKE_SOURCE_DIR}/src/app/*.mm)
if(APP_SRCS)
  add_executable(macseek ${APP_SRCS})
  target_link_libraries(macseek PRIVATE macseek_lib)
endif()

# ---- tests: every tests/test_*.cpp|mm is its own executable + ctest; tests/ref/*.cpp is shared CPU reference code ----
enable_testing()
file(GLOB REF_SRCS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/ref/*.cpp)
if(REF_SRCS)
  add_library(macseek_ref STATIC ${REF_SRCS})
  target_include_directories(macseek_ref PUBLIC ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(macseek_ref PUBLIC macseek_lib)
endif()
file(GLOB TEST_SRCS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/test_*.cpp ${CMAKE_SOURCE_DIR}/tests/test_*.mm)
foreach(t ${TEST_SRCS})
  get_filename_component(n ${t} NAME_WE)
  add_executable(${n} ${t})
  target_link_libraries(${n} PRIVATE macseek_lib)
  if(REF_SRCS)
    target_link_libraries(${n} PRIVATE macseek_ref)
  endif()
  add_test(NAME ${n} COMMAND ${n})
endforeach()

# ---- microbenchmarks: bench/*.cpp|mm ----
file(GLOB BENCH_SRCS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/bench/*.cpp ${CMAKE_SOURCE_DIR}/bench/*.mm)
foreach(b ${BENCH_SRCS})
  get_filename_component(n ${b} NAME_WE)
  add_executable(bench_${n} ${b})
  target_link_libraries(bench_${n} PRIVATE macseek_lib)
endforeach()
