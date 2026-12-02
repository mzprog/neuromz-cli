# package-windows-checks.sh — the checks of dist/package-windows.sh (DESIGN C46), sourced by it and by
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
