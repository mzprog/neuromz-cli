# package-windows-checks.sh — the checks of dist/package-windows.sh, sourced by it and by
# tests/package_checks_test.sh, which runs them on Linux with fake dependency lists. For a shell with
# `set -o pipefail` (package-windows.sh sets it): each function's status is its answer, a grep that finds
# nothing is an answer (no), not an error, and a real error (a grep that fails, status 2) still fails.
#
#   nmz_dll_list                 dumpbin /dependents output on stdin -> the DLL names, one per line, lower
#                                case; nothing when there are none (status 0)
#   nmz_cuda_imports NAME        a DLL list on stdin -> "  NAME: dll" for each CUDA one (cuda*, cublas*,
#                                nvrtc*, cudnn*); status 0 when there is none, 1 when there are some
#   nmz_missing_imports NAME DIR a DLL list on stdin -> "  NAME: dll" for each that is neither Windows' own nor
#                                in DIR; status 0 when there is none, 1 when there are some

# grep, except that "no line matched" (status 1) is success; an error (status 2) stays an error
nmz_grep_any() { grep "$@" || [ $? -eq 1 ]; }

nmz_dll_list() {
    tr -d '\r' | nmz_grep_any -i '^ *[a-z0-9_.-]*\.dll$' | tr -d ' ' | tr 'A-Z' 'a-z'
}

nmz_cuda_imports() {
    nmz_hits=$(nmz_grep_any -i 'cuda\|cublas\|nvrtc\|cudnn') || return 2
    [ -n "$nmz_hits" ] || return 0
    printf '%s\n' "$nmz_hits" | sed "s|^|  $1: |"
    return 1
}

nmz_missing_imports() {
    nmz_m=0
    while IFS= read -r nmz_dl; do
        [ -n "$nmz_dl" ] || continue
        case $nmz_dl in
        api-ms-win-* | kernel32.dll | advapi32.dll | shell32.dll | ws2_32.dll | bcrypt.dll | user32.dll | ole32.dll) continue ;;
        esac
        [ -f "$2/$nmz_dl" ] || { echo "  $1: $nmz_dl"; nmz_m=1; }
    done
    return $nmz_m
}

# --- the checks of dist/test-package-windows.sh, on the program's outputs (files; CRLF is ignored)
#   nmz_cpu_fallback FILE      show device: auto is the CPU with the short note of a machine without a usable GPU
#   nmz_cpu_package FILE VER [PKG]  show device of the CPU package where NVIDIA's driver is: auto is the CPU, and
#                              its note names the -cuda package of version VER (PKG: its name after the version,
#                              windows-x64-cuda.zip by default)
#   nmz_gpu_ready FILE         show device: the cuda line says ready
#   nmz_trained FILE DEVICE    a train's output: on DEVICE (its "device:" line), epoch lines, no error
#   nmz_same_generation A B    two generate outputs: the same text (the timing line after it aside)
nmz_cpu_fallback() { tr -d '\r' <"$1" | grep -q '^Device: cpu \[auto\] no usable GPU, using the CPU$'; }
nmz_cpu_package() {
    tr -d '\r' <"$1" | grep -q -x -F "Device: cpu [auto] NVIDIA driver found, but this package is CPU-only: download neuromz-$2-${3:-windows-x64-cuda.zip} to use the GPU"
}
nmz_gpu_ready() { tr -d '\r' <"$1" | grep -E -q '^ *cuda +ready'; }
nmz_trained() {
    tr -d '\r' <"$1" >"$1.lf" || return 1
    grep -E -q "^ *device: $2 " "$1.lf" && grep -q '^  epoch ' "$1.lf" && ! grep -q '^error:\|^warning:' "$1.lf"
}
nmz_same_generation() {
    nmz_a=$(tr -d '\r' <"$1" | sed '/^(generated/,$d') && nmz_b=$(tr -d '\r' <"$2" | sed '/^(generated/,$d') &&
        [ -n "$nmz_a" ] && [ "$nmz_a" = "$nmz_b" ]
}
