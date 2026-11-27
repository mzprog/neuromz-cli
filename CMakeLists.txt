# neuromz-cli — the `neuromz` command-line program for the NeuroMZ library.
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build                     build/neuromz (build\Release\neuromz.exe with MSVC)
#   cmake --build build --target test       build, then the CLI smoke test (= ctest)
#   cmake --build build --target sanitize   ASan + UBSan build in build-san/, then its tests (GCC/Clang)
#   cmake --build build --target examples   train the bundled XOR, XOR+AND and Iris examples
#   cmake --build build --target data       MNIST into data/ (the library's checksum-verified script)
#   cmake --build build --target data-text  Alice and Kalila wa-Dimna into data/
#   cmake --build build --target bench      the slow CLI benchmarks (README "Results")
#
# The library comes from one of three places:
#   default                    FetchContent of the release tag NMZ_LIBRARY_TAG from GitHub
#   -DNMZ_LOCAL_PATH=../neuromz  a local checkout (for working on both at once)
#   -DNMZ_USE_INSTALLED=ON     an installed package: find_package(neuromz)
cmake_minimum_required(VERSION 3.21)
project(neuromz_cli VERSION 2.3.0 DESCRIPTION "Command-line program for the NeuroMZ library" LANGUAGES C)

set(NMZ_LIBRARY_TAG "v2.2.0" CACHE STRING "Release tag of the NeuroMZ library fetched from GitHub")
set(NMZ_LIBRARY_REPO "https://github.com/mzprog/neuromz.git" CACHE STRING "Git URL of the NeuroMZ library")
set(NMZ_LOCAL_PATH "" CACHE PATH "Use a local checkout of the library instead of fetching it (e.g. ../neuromz)")
option(NMZ_USE_INSTALLED "Use an installed NeuroMZ (find_package) instead of fetching it" OFF)
option(NMZ_CLI_WERROR "Treat compiler warnings in the CLI as errors" ON)
option(NMZ_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer (GCC/Clang)" OFF)
option(NMZ_OPENMP "Multi-threaded matrix products and attention heads in the library (OpenMP)" OFF)
option(NMZ_CUDA "Build the library's CUDA backend: --device cuda trains on an NVIDIA GPU" OFF)
set(NMZP_TAG "v2.0.0" CACHE STRING "Release tag of neuromz-protocol (the remote mode's protocol 2)")
set(NMZP_REPO "https://github.com/mzprog/neuromz-protocol.git" CACHE STRING "Git URL of neuromz-protocol")
set(NMZP_LOCAL_PATH "" CACHE PATH "A local checkout of neuromz-protocol instead (e.g. ../neuromz-protocol)")
set(NMZ_SERVER "" CACHE FILEPATH "A neuromz-server program for the smoke test's remote section (else skipped)")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# flags for this project's code (and, with NMZ_SANITIZE, the library's)
add_library(cli_flags INTERFACE)
if(MSVC)
  target_compile_options(cli_flags INTERFACE /W4 /wd4244 /wd4267 /wd4305 /utf-8 $<$<BOOL:${NMZ_CLI_WERROR}>:/WX>)
  target_compile_definitions(cli_flags INTERFACE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(cli_flags INTERFACE -Wall -Wextra -pedantic -Wshadow -Wstrict-prototypes
                                             -Wmissing-prototypes -Wvla -ffp-contract=off
                                             $<$<BOOL:${NMZ_CLI_WERROR}>:-Werror>)
endif()
if(NMZ_SANITIZE)
  if(MSVC)
    message(FATAL_ERROR "NMZ_SANITIZE is for GCC/Clang")
  endif()
  set(NMZ_SAN_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_compile_options(${NMZ_SAN_FLAGS}) # the library too
  add_link_options(${NMZ_SAN_FLAGS})
endif()

# ------------------------------------------------------------- the library
# The library compiles its CUDA backend itself (NMZ_CUDA, NMZ_CUDA_ARCHITECTURES
# reach it as cache variables); CUDA must be enabled in the top directory,
# because the program links the CUDA runtime through the library.
if(NMZ_CUDA AND NOT NMZ_USE_INSTALLED)
  enable_language(CUDA)
endif()
if(NMZ_USE_INSTALLED)
  find_package(neuromz 2.2 REQUIRED)
  set(NMZ_LIB_SOURCE_DIR "")
elseif(NMZ_LOCAL_PATH)
  get_filename_component(NMZ_LOCAL_PATH_ABS "${NMZ_LOCAL_PATH}" ABSOLUTE BASE_DIR "${PROJECT_SOURCE_DIR}")
  if(NOT EXISTS "${NMZ_LOCAL_PATH_ABS}/include/neuromz.h")
    message(FATAL_ERROR "NMZ_LOCAL_PATH=${NMZ_LOCAL_PATH}: no NeuroMZ checkout there (include/neuromz.h missing)")
  endif()
  message(STATUS "NeuroMZ library: local checkout ${NMZ_LOCAL_PATH_ABS}")
  add_subdirectory("${NMZ_LOCAL_PATH_ABS}" _deps/neuromz-local) # not "neuromz": that is the program
  set(NMZ_LIB_SOURCE_DIR "${NMZ_LOCAL_PATH_ABS}")
else()
  include(FetchContent)
  message(STATUS "NeuroMZ library: ${NMZ_LIBRARY_REPO} at ${NMZ_LIBRARY_TAG}")
  FetchContent_Declare(neuromz GIT_REPOSITORY "${NMZ_LIBRARY_REPO}" GIT_TAG "${NMZ_LIBRARY_TAG}" GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(neuromz)
  set(NMZ_LIB_SOURCE_DIR "${neuromz_SOURCE_DIR}")
endif()

# the remote mode's protocol 2 (frames, MessagePack, the handshake): neuromz-protocol's nmzp
if(NMZP_LOCAL_PATH)
  get_filename_component(_proto "${NMZP_LOCAL_PATH}" ABSOLUTE BASE_DIR "${PROJECT_SOURCE_DIR}")
  message(STATUS "NeuroMZ protocol: local checkout ${_proto}")
  add_subdirectory("${_proto}" _deps/neuromz-protocol-local)
else()
  include(FetchContent)
  message(STATUS "NeuroMZ protocol: ${NMZP_REPO} at ${NMZP_TAG}")
  FetchContent_Declare(neuromz_protocol GIT_REPOSITORY "${NMZP_REPO}" GIT_TAG "${NMZP_TAG}" GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(neuromz_protocol)
endif()

# ----------------------------------------------------------------- the CLI
add_executable(neuromz_cli
    src/main.c src/commands.c src/cmd_new.c src/cmd_seq.c src/device.c src/remote.c src/util.c src/line.c src/platform.c
    src/print.c src/print_conv.c src/print_seq.c src/print_attn.c)
set_target_properties(neuromz_cli PROPERTIES OUTPUT_NAME neuromz C_STANDARD 11 C_STANDARD_REQUIRED ON
                                             C_EXTENSIONS OFF)
target_link_libraries(neuromz_cli PRIVATE neuromz::neuromz nmzp::nmzp cli_flags)
# the program's own version (since 2.3 it is not always the library's)
target_compile_definitions(neuromz_cli PRIVATE NMZ_CLI_VERSION="${PROJECT_VERSION}")
if(WIN32)
  target_link_libraries(neuromz_cli PRIVATE shell32) # CommandLineToArgvW (UTF-8 argv)
endif()
include(GNUInstallDirs)
install(TARGETS neuromz_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# ------------------------------------------------------------------- tests
# The smoke test is a POSIX shell script (on Windows: Git for Windows' bash).
enable_testing()
find_program(NMZ_SH NAMES sh bash)
add_test(NAME build COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} "$<$<BOOL:$<CONFIG>>:--config;$<CONFIG>>"
         COMMAND_EXPAND_LISTS)
set_tests_properties(build PROPERTIES FIXTURES_SETUP built)
add_test(NAME version COMMAND neuromz_cli --version)
set_tests_properties(version PROPERTIES FIXTURES_REQUIRED built PASS_REGULAR_EXPRESSION "neuromz 2\\.")
if(NMZ_SH)
  add_test(NAME cli_smoke COMMAND ${NMZ_SH} tests/cli_smoke.sh $<TARGET_FILE:neuromz_cli>
           WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  set_tests_properties(cli_smoke PROPERTIES FIXTURES_REQUIRED built)
  if(NMZ_SERVER) # the remote section starts this server on a random port
    set_property(TEST cli_smoke APPEND PROPERTY ENVIRONMENT "NMZ_SERVER=${NMZ_SERVER}")
  endif()
  if(NMZ_SANITIZE)
    set_property(TEST cli_smoke PROPERTY ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1" "UBSAN_OPTIONS=print_stacktrace=1")
  endif()
endif()

# ------------------------------------------------- convenience targets
if(NMZ_SH)
  add_custom_target(examples COMMAND ${NMZ_SH} examples/run_examples.sh $<TARGET_FILE:neuromz_cli>
                    DEPENDS neuromz_cli WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} USES_TERMINAL
                    COMMENT "Training the bundled examples")
  add_custom_target(bench
      COMMAND ${NMZ_SH} examples/benchmark.sh $<TARGET_FILE:neuromz_cli>
      COMMAND ${NMZ_SH} examples/benchmark_mnist.sh $<TARGET_FILE:neuromz_cli>
      COMMAND ${NMZ_SH} examples/benchmark_gated.sh $<TARGET_FILE:neuromz_cli>
      COMMAND ${NMZ_SH} examples/benchmark_transformer.sh $<TARGET_FILE:neuromz_cli>
      DEPENDS neuromz_cli WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} USES_TERMINAL
      COMMENT "CLI benchmarks (slow: several hours; the books need --target data-text)")
endif()
# the data scripts live in the library (one copy of the checksums)
if(NMZ_LIB_SOURCE_DIR)
  if(WIN32)
    set(NMZ_PS powershell -NoProfile -ExecutionPolicy Bypass -File)
    set(NMZ_DATA_MNIST ${NMZ_PS} ${NMZ_LIB_SOURCE_DIR}/scripts/get_mnist.ps1 data)
    set(NMZ_DATA_TEXT ${NMZ_PS} ${NMZ_LIB_SOURCE_DIR}/scripts/get_text.ps1 data)
  else()
    set(NMZ_DATA_MNIST sh ${NMZ_LIB_SOURCE_DIR}/scripts/get_mnist.sh data)
    set(NMZ_DATA_TEXT sh ${NMZ_LIB_SOURCE_DIR}/scripts/get_text.sh data)
  endif()
  add_custom_target(data COMMAND ${NMZ_DATA_MNIST} WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} USES_TERMINAL
                    COMMENT "Downloading MNIST into data/")
  add_custom_target(data-text COMMAND ${NMZ_DATA_TEXT} WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} USES_TERMINAL
                    COMMENT "Downloading the texts into data/")
endif()
if(NOT MSVC AND NOT NMZ_SANITIZE)
  add_custom_target(sanitize
      COMMAND ${CMAKE_COMMAND} -S ${PROJECT_SOURCE_DIR} -B ${PROJECT_SOURCE_DIR}/build-san -DCMAKE_BUILD_TYPE=Debug
              -DNMZ_SANITIZE=ON -DNMZ_OPENMP=${NMZ_OPENMP} -DNMZ_LOCAL_PATH=${NMZ_LOCAL_PATH}
              -DNMZ_USE_INSTALLED=${NMZ_USE_INSTALLED} -DNMZ_LIBRARY_TAG=${NMZ_LIBRARY_TAG}
              -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
      COMMAND ${CMAKE_COMMAND} --build ${PROJECT_SOURCE_DIR}/build-san
      COMMAND ${CMAKE_CTEST_COMMAND} --test-dir ${PROJECT_SOURCE_DIR}/build-san --output-on-failure
      USES_TERMINAL
      COMMENT "ASan + UBSan build and tests in build-san/")
endif()
