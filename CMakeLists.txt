# neuromz-cli — the `neuromz` command-line program for the NeuroMZ library: a terminal for the NeuroMZ
# command layer (neuromz-client), which has the commands themselves.
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build                     build/neuromz (build\Release\neuromz.exe with MSVC)
#   cmake --build build --target test       build, then the CLI smoke test (= ctest)
#   cmake --build build --target sanitize   ASan + UBSan build in build-san/, then its tests (GCC/Clang)
#   cmake --build build --target examples   train the bundled XOR, XOR+AND and Iris examples
#   cmake --build build --target data       MNIST into data/ (the library's checksum-verified script)
#   cmake --build build --target data-text  Alice and Kalila wa-Dimna into data/
#   cmake --build build --target data-cifar10  CIFAR-10 into data/cifar-10-batches-bin/
#   cmake --build build --target bench      the slow CLI benchmarks (README "Results")
#
# The library comes from one of three places:
#   default                    FetchContent from GitHub of the commit NMZ_LIBRARY_REF (a full SHA on
#                              the library's 2.3.0-dev: update it with a change it needs)
#   -DNMZ_LOCAL_PATH=../neuromz  a local checkout (for working on both at once)
#   -DNMZ_USE_INSTALLED=ON     an installed package: find_package(neuromz)
# The protocol (nmzp) likewise: NMZP_REF, or -DNMZP_LOCAL_PATH=../neuromz-protocol.
# The command layer likewise: NMZ_CLIENT_REF, or -DNMZ_CLIENT_LOCAL_PATH=../neuromz-client.
cmake_minimum_required(VERSION 3.21)
project(neuromz_cli VERSION 2.3.0 DESCRIPTION "Command-line program for the NeuroMZ library" LANGUAGES C)

# The program's version string: CMake's VERSION holds numbers only, so the
# whole string (X.Y.Z-dev between releases; 2.0.0-dev until the first release) is here; the
# program gets it as NMZ_CLI_VERSION. MINOR and PATCH are the program's own.
set(NMZ_CLI_VERSION_STRING "2.3.0-dev")
if(NOT NMZ_CLI_VERSION_STRING MATCHES "^${PROJECT_VERSION}(-|$)")
  message(FATAL_ERROR "NMZ_CLI_VERSION_STRING (${NMZ_CLI_VERSION_STRING}) does not match VERSION ${PROJECT_VERSION}")
endif()

set(NMZ_LIBRARY_REF "3cf55e5e05a8c3484bfba965e99e34c1803b42a2" CACHE STRING
    "Commit of the NeuroMZ library fetched from GitHub (a full SHA on its 2.3.0-dev; a branch or tag to try one)")
set(NMZ_LIBRARY_REPO "https://github.com/mzprog/neuromz.git" CACHE STRING "Git URL of the NeuroMZ library")
set(NMZ_LOCAL_PATH "" CACHE PATH "Use a local checkout of the library instead of fetching it (e.g. ../neuromz)")
option(NMZ_USE_INSTALLED "Use an installed NeuroMZ (find_package) instead of fetching it" OFF)
option(NMZ_CLI_WERROR "Treat compiler warnings in the CLI as errors" ON)
option(NMZ_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer (GCC/Clang)" OFF)
option(NMZ_OPENMP "Multi-threaded CPU kernels in the library (OpenMP, when the compiler has it; the fast kernels' threads)" ON)
option(NMZ_CUDA "Build the library's CUDA backend: --device cuda trains on an NVIDIA GPU" OFF)
set(NMZP_REF "6c70462ec3de19b8a1ef82d3f4ef31842fc0d9de" CACHE STRING
    "Commit of neuromz-protocol fetched from GitHub (a full SHA on its 2.3.0-dev; a branch or tag to try one)")
set(NMZP_REPO "https://github.com/mzprog/neuromz-protocol.git" CACHE STRING "Git URL of neuromz-protocol")
set(NMZP_LOCAL_PATH "" CACHE PATH "A local checkout of neuromz-protocol instead (e.g. ../neuromz-protocol)")
set(NMZ_CLIENT_REF "4a4c5293d395f98a1a37993d35008785a5c28318" CACHE STRING
    "Commit of neuromz-client fetched from GitHub (a full SHA on its 2.0.0-dev; a branch or tag to try one)")
set(NMZ_CLIENT_REPO "https://github.com/mzprog/neuromz-client.git" CACHE STRING "Git URL of neuromz-client")
set(NMZ_CLIENT_LOCAL_PATH "" CACHE PATH "A local checkout of neuromz-client instead (e.g. ../neuromz-client)")
set(NMZ_SERVER "" CACHE FILEPATH "A neuromz-server program for the smoke test's remote section (else skipped)")
set(NMZ_OLDER_SERVER "" CACHE FILEPATH
    "A neuromz-server before 2.2.0, for the JSON contract test's older-server section (else skipped)")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# flags for this project's code (and, with NMZ_SANITIZE, the library's)
add_library(cli_flags INTERFACE)
if(MSVC)
  target_compile_options(cli_flags INTERFACE /W4 /wd4244 /wd4267 /wd4305 /utf-8 $<$<BOOL:${NMZ_CLI_WERROR}>:/WX>)
  target_compile_definitions(cli_flags INTERFACE _CRT_SECURE_NO_WARNINGS)
  if(CMAKE_C_COMPILER_ID MATCHES "Clang") # clang-cl contracts a·b + c as Clang does (MSVC's cl does not)
    target_compile_options(cli_flags INTERFACE /clang:-ffp-contract=off)
  endif()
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
  # -O1, with the debug information and the frame pointers kept: the sanitizers' usual level, several times faster
  # than none, with whole stacks
  add_compile_options(${NMZ_SAN_FLAGS} -O1 -g) # the library too
  add_link_options(${NMZ_SAN_FLAGS})
endif()

# a commit SHA cannot be fetched shallowly (git clone --depth 1 takes a
# branch or a tag), so the pinned commits are fetched with their history
function(nmz_cli_shallow ref out)
  if(ref MATCHES "^[0-9a-f]+$")
    set(${out} FALSE PARENT_SCOPE)
  else()
    set(${out} TRUE PARENT_SCOPE)
  endif()
endfunction()

# ------------------------------------------------------------- the library
# The library builds its CUDA module itself (NMZ_CUDA, NMZ_CUDA_ARCHITECTURES
# reach it as cache variables): the program links
# nothing of CUDA and loads the module at run time from next to itself.
if(NMZ_CUDA AND NOT NMZ_USE_INSTALLED)
  enable_language(CUDA)
endif()
if(NMZ_USE_INSTALLED)
  find_package(neuromz 2.0 REQUIRED) # any 2.x; src/cli.h checks the features it needs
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
  message(STATUS "NeuroMZ library: ${NMZ_LIBRARY_REPO} at ${NMZ_LIBRARY_REF}")
  nmz_cli_shallow("${NMZ_LIBRARY_REF}" _shallow)
  FetchContent_Declare(neuromz GIT_REPOSITORY "${NMZ_LIBRARY_REPO}" GIT_TAG "${NMZ_LIBRARY_REF}" GIT_SHALLOW ${_shallow})
  FetchContent_MakeAvailable(neuromz)
  set(NMZ_LIB_SOURCE_DIR "${neuromz_SOURCE_DIR}")
endif()

# the remote mode's protocol (frames, MessagePack, the handshake): neuromz-protocol's nmzp
if(NMZP_LOCAL_PATH)
  get_filename_component(_proto "${NMZP_LOCAL_PATH}" ABSOLUTE BASE_DIR "${PROJECT_SOURCE_DIR}")
  message(STATUS "NeuroMZ protocol: local checkout ${_proto}")
  add_subdirectory("${_proto}" _deps/neuromz-protocol-local)
else()
  include(FetchContent)
  message(STATUS "NeuroMZ protocol: ${NMZP_REPO} at ${NMZP_REF}")
  nmz_cli_shallow("${NMZP_REF}" _shallow)
  FetchContent_Declare(neuromz_protocol GIT_REPOSITORY "${NMZP_REPO}" GIT_TAG "${NMZP_REF}" GIT_SHALLOW ${_shallow})
  FetchContent_MakeAvailable(neuromz_protocol)
endif()

# the command layer: every command, its options, what it prints and its --json (neuromz-client); it takes the
# library and the protocol above
if(NMZ_CLIENT_LOCAL_PATH)
  get_filename_component(_client "${NMZ_CLIENT_LOCAL_PATH}" ABSOLUTE BASE_DIR "${PROJECT_SOURCE_DIR}")
  if(NOT EXISTS "${_client}/include/neuromz_client.h")
    message(FATAL_ERROR "NMZ_CLIENT_LOCAL_PATH=${NMZ_CLIENT_LOCAL_PATH}: no neuromz-client checkout there")
  endif()
  message(STATUS "NeuroMZ command layer: local checkout ${_client}")
  add_subdirectory("${_client}" _deps/neuromz-client-local)
  set(NMZ_CLIENT_SOURCE_DIR "${_client}")
else()
  include(FetchContent)
  message(STATUS "NeuroMZ command layer: ${NMZ_CLIENT_REPO} at ${NMZ_CLIENT_REF}")
  nmz_cli_shallow("${NMZ_CLIENT_REF}" _shallow)
  FetchContent_Declare(neuromz_client GIT_REPOSITORY "${NMZ_CLIENT_REPO}" GIT_TAG "${NMZ_CLIENT_REF}" GIT_SHALLOW ${_shallow})
  FetchContent_MakeAvailable(neuromz_client)
  set(NMZ_CLIENT_SOURCE_DIR "${neuromz_client_SOURCE_DIR}")
endif()

# ----------------------------------------------------------------- the CLI
# the terminal: the shell and its line editor, Ctrl-C, the progress line; the rest is the layer's
add_executable(neuromz_cli src/main.c src/term.c src/edit.c src/duration.c src/build.c)
set_target_properties(neuromz_cli PROPERTIES OUTPUT_NAME neuromz C_STANDARD 11 C_STANDARD_REQUIRED ON
                                             C_EXTENSIONS OFF)
target_link_libraries(neuromz_cli PRIVATE neuromz_client::neuromz_client cli_flags $<$<NOT:$<PLATFORM_ID:Windows>>:m>)
if(TARGET neuromz_cuda) # the CUDA module, next to the program (where the library loads it from)
  add_dependencies(neuromz_cli neuromz_cuda)
endif()
# The build id (cli_build_id): the source's git short SHA and the build date, written at every build into a
# generated header (rewritten only when it changes); "unknown" without git.
find_package(Git QUIET)
set(NMZC_BUILD_ID_H ${CMAKE_CURRENT_BINARY_DIR}/generated/nmzc_build_id.h)
add_custom_target(nmzc_build_id
  COMMAND ${CMAKE_COMMAND} -DSRC=${PROJECT_SOURCE_DIR} -DOUT=${NMZC_BUILD_ID_H} -DPREFIX=NMZC "-DGIT=${GIT_EXECUTABLE}"
          -P ${PROJECT_SOURCE_DIR}/cmake/build_id.cmake
  BYPRODUCTS ${NMZC_BUILD_ID_H} VERBATIM)
add_dependencies(neuromz_cli nmzc_build_id)
target_include_directories(neuromz_cli PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
# the program's version (`neuromz --version` adds the library's and the protocol's)
target_compile_definitions(neuromz_cli PRIVATE NMZ_CLI_VERSION="${NMZ_CLI_VERSION_STRING}")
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
add_executable(duration_test tests/duration_test.c src/duration.c)
target_link_libraries(duration_test PRIVATE neuromz_client::neuromz_client cli_flags $<$<NOT:$<PLATFORM_ID:Windows>>:m>) # libm: part of the C runtime on Windows (MSVC and clang-cl)
add_test(NAME duration COMMAND duration_test)
if(NMZP_LOCAL_PATH) # the pin is the commit of the protocol this is built and tested with
  add_test(NAME protocol_pin COMMAND ${CMAKE_COMMAND} -DREF=${NMZP_REF} -DCHECKOUT=${_proto}
           -P ${PROJECT_SOURCE_DIR}/cmake/protocol_pin.cmake)
endif()
add_test(NAME version COMMAND neuromz_cli --version)
set_tests_properties(version PROPERTIES FIXTURES_REQUIRED built PASS_REGULAR_EXPRESSION "^neuromz 2\\.[0-9]+\\.[0-9]+[^ \n]*\n$")
add_test(NAME version_full COMMAND neuromz_cli --version --full)
set_tests_properties(version_full PROPERTIES FIXTURES_REQUIRED built PASS_REGULAR_EXPRESSION
                     "^neuromz-cli 2\\.[0-9]+\\.[0-9]+[^ ]* \\(build [^ ]+ [0-9-]+; library 2\\.[^ ]+, build [^;]+; protocol 1\\.[^ ]+, build [^)]+\\)")
if(NMZ_SH)
  # the guard every script that runs the program goes through (tests/isolate.sh): it refuses a
  # client.conf outside the test's own directory and any server but the test's own (a fake program)
  add_test(NAME isolation COMMAND ${NMZ_SH} tests/isolation_test.sh WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  add_test(NAME cli_smoke COMMAND ${NMZ_SH} tests/cli_smoke.sh $<TARGET_FILE:neuromz_cli>
           WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  set_tests_properties(cli_smoke PROPERTIES FIXTURES_REQUIRED built)
  # every help page well below C99's 4,095-character string literal, and new's examples run as written
  # (the commands' tables are the layer's src/commands.c: the test runs in its folder)
  add_test(NAME help_pages COMMAND ${NMZ_SH} ${PROJECT_SOURCE_DIR}/tests/help_pages_test.sh $<TARGET_FILE:neuromz_cli>
           WORKING_DIRECTORY ${NMZ_CLIENT_SOURCE_DIR})
  set_tests_properties(help_pages PROPERTIES FIXTURES_REQUIRED built)
  if(NMZ_SERVER) # the remote section starts this server on a random port
    set_property(TEST cli_smoke APPEND PROPERTY ENVIRONMENT "NMZ_SERVER=${NMZ_SERVER}")
  endif()
  if(NMZ_SANITIZE)
    # OMP_TOOL=disabled: LLVM's OpenMP runtime would load its tool library (libarcher, with libstdc++), whose
    # thread-local storage Clang 14's leak checker cannot walk at the exit of a training stopped by Ctrl-C
    set_property(TEST cli_smoke APPEND PROPERTY ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1" "UBSAN_OPTIONS=print_stacktrace=1"
                 "OMP_TOOL=disabled")
  endif()
endif()
# the Windows package script's checks (dist/package-windows-checks.sh) with fake dependency lists: bash, for
# pipefail (Debian's sh, dash, has none); on Windows Git for Windows' sh is bash (and a bare "bash" may be WSL's)
if(WIN32)
  set(NMZ_BASH ${NMZ_SH})
else()
  find_program(NMZ_BASH NAMES bash)
endif()
if(NMZ_BASH)
  # with this build's program (the output checks on real outputs) and, outside Windows, the server (srvdev)
  set(_nmz_srv "")
  if(NMZ_SERVER AND NOT WIN32)
    set(_nmz_srv "${NMZ_SERVER}")
  endif()
  add_test(NAME package_checks COMMAND ${NMZ_BASH} tests/package_checks_test.sh $<TARGET_FILE:neuromz_cli> ${_nmz_srv}
           WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  set_tests_properties(package_checks PROPERTIES FIXTURES_REQUIRED built)
endif()
if(WIN32)
  # Ctrl-C as a console delivers it (Git Bash's kill and timeout cannot, so cli_smoke.sh skips those checks on
  # Windows): importance keeps its finished repeats, training stops after its batch and saves (a second Ctrl-C
  # ends it), the shell keeps the model, `jobs wait` detaches (with the server)
  find_program(NMZ_POWERSHELL NAMES powershell pwsh)
  if(NMZ_POWERSHELL)
    set(_nmz_ctrlc -NoProfile -ExecutionPolicy Bypass -File ${PROJECT_SOURCE_DIR}/tests/ctrl_c_windows.ps1
                   -Exe $<TARGET_FILE:neuromz_cli>)
    if(NMZ_SERVER)
      list(APPEND _nmz_ctrlc -Server ${NMZ_SERVER})
    endif()
    add_test(NAME ctrl_c_windows COMMAND ${NMZ_POWERSHELL} ${_nmz_ctrlc})
    set_tests_properties(ctrl_c_windows PROPERTIES FIXTURES_REQUIRED built)
  endif()
endif()
if(NMZ_SH AND (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR WIN32))
  # the Python-based tests' Python 3 (on Windows: a python.org or py-launcher install found in the registry or
  # on PATH; Python3_EXECUTABLE=... names another)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  # the --json contract (docs/JSON.md): every command prints exactly one JSON object, checked by Python; the
  # server's commands too when NMZ_SERVER names a neuromz-server program (not on Windows). Without a Python 3
  # that runs, the test says so and is skipped
  set(_nmz_old "") # (after the server: an older one beside it)
  if(_nmz_srv AND NMZ_OLDER_SERVER)
    set(_nmz_old "${NMZ_OLDER_SERVER}")
  endif()
  if(Python3_Interpreter_FOUND)
    add_test(NAME json_contract COMMAND ${NMZ_SH} tests/json_contract_test.sh $<TARGET_FILE:neuromz_cli>
             ${Python3_EXECUTABLE} ${_nmz_srv} ${_nmz_old} WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(json_contract PROPERTIES SKIP_RETURN_CODE 77)
  else()
    add_test(NAME json_contract COMMAND ${CMAKE_COMMAND} -E echo
             "json_contract: skipped: no Python 3 found (it checks each JSON object); install one or configure with -DPython3_EXECUTABLE=PATH")
    set_tests_properties(json_contract PROPERTIES SKIP_REGULAR_EXPRESSION "json_contract: skipped")
  endif()
  set_tests_properties(json_contract PROPERTIES FIXTURES_REQUIRED built)
endif()
if(NMZ_SH AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # dist/check-linux-package.sh's checks, on fake tool outputs and this build's program (ldd, objdump)
  add_test(NAME linux_package_checks COMMAND ${NMZ_SH} tests/linux_package_checks_test.sh $<TARGET_FILE:neuromz_cli>
           WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  set_tests_properties(linux_package_checks PROPERTIES FIXTURES_REQUIRED built)
  # dist/quickstart_check.py (the Windows package test's QUICKSTART checker) on this build's program: QUICKSTART's
  # numbers are those of an x86-64 build, so there only
  if(Python3_Interpreter_FOUND AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    add_test(NAME quickstart_check COMMAND ${NMZ_SH} tests/quickstart_check_test.sh ${Python3_EXECUTABLE}
             $<TARGET_FILE:neuromz_cli> WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(quickstart_check PROPERTIES FIXTURES_REQUIRED built)
  endif()
  # the shell's line editor on a pseudo-terminal: POSIX (Python's pty module)
  if(Python3_Interpreter_FOUND)
    add_test(NAME line_edit COMMAND ${Python3_EXECUTABLE} tests/line_edit_test.py $<TARGET_FILE:neuromz_cli>
             WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(line_edit PROPERTIES FIXTURES_REQUIRED built)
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
    set(NMZ_DATA_CIFAR10 ${NMZ_PS} ${NMZ_LIB_SOURCE_DIR}/scripts/get_cifar10.ps1 data)
  else()
    set(NMZ_DATA_MNIST sh ${NMZ_LIB_SOURCE_DIR}/scripts/get_mnist.sh data)
    set(NMZ_DATA_TEXT sh ${NMZ_LIB_SOURCE_DIR}/scripts/get_text.sh data)
    set(NMZ_DATA_CIFAR10 sh ${NMZ_LIB_SOURCE_DIR}/scripts/get_cifar10.sh data)
  endif()
  add_custom_target(data COMMAND ${NMZ_DATA_MNIST} WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} USES_TERMINAL
                    COMMENT "Downloading MNIST into data/")
  add_custom_target(data-text COMMAND ${NMZ_DATA_TEXT} WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} USES_TERMINAL
                    COMMENT "Downloading the texts into data/")
  add_custom_target(data-cifar10 COMMAND ${NMZ_DATA_CIFAR10} WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} USES_TERMINAL
                    COMMENT "Downloading CIFAR-10 into data/cifar-10-batches-bin/")
endif()
if(NOT MSVC AND NOT NMZ_SANITIZE)
  add_custom_target(sanitize
      COMMAND ${CMAKE_COMMAND} -S ${PROJECT_SOURCE_DIR} -B ${PROJECT_SOURCE_DIR}/build-san -DCMAKE_BUILD_TYPE=Debug
              -DNMZ_SANITIZE=ON -DNMZ_OPENMP=${NMZ_OPENMP} -DNMZ_LOCAL_PATH=${NMZ_LOCAL_PATH}
              -DNMZ_USE_INSTALLED=${NMZ_USE_INSTALLED} -DNMZ_LIBRARY_REF=${NMZ_LIBRARY_REF}
              -DNMZP_REF=${NMZP_REF} -DNMZP_LOCAL_PATH=${NMZP_LOCAL_PATH}
              -DNMZ_CLIENT_REF=${NMZ_CLIENT_REF} -DNMZ_CLIENT_LOCAL_PATH=${NMZ_CLIENT_LOCAL_PATH}
              -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
      COMMAND ${CMAKE_COMMAND} --build ${PROJECT_SOURCE_DIR}/build-san
      COMMAND ${CMAKE_CTEST_COMMAND} --test-dir ${PROJECT_SOURCE_DIR}/build-san --output-on-failure
      USES_TERMINAL
      COMMENT "ASan + UBSan build and tests in build-san/")
endif()
