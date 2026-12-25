#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=1 RDT_JOBS="${RDT_JOBS:-1}"
unset RDT_KERNELS RDT_OUTPUTS
export RDT_EXPERT_CACHE=0
backend=auto
cache=yes
usage() {
    printf '%s\n' \
        "Usage: bash verify.sh [OPTIONS] [MODE] [STAGE ...]" \
        "Public checkout: use --demo for synthetic data. Other modes need the research archive." \
        "With the archive: default refits and compares NLL. STAGE is H through P." \
        "Options before MODE:" \
        "--jobs N|auto           parallel groups, default 1" \
        "--memory-mib N          budget for estimated worker memory" \
        "--python                use NumPy policy selection" \
        "--expert-cache          enable persistent training-only model reuse" \
        "--no-cache              run without persistent build or expert caches" \
        "--outputs NAME[,NAME]   request a subset with --frozen" \
        "Modes:" \
        "--demo                  train and check all six outputs using synthetic data" \
        "--frozen [STAGE ...]    replay saved models (requires g++)" \
        "--suite                 refit, rebuild and audit with shared trees (requires g++)" \
        "--rebuild               reconstruct all 72 model packs" \
        "--exact                 match pre-optimization probability bytes (Python only with --python)" \
        "--check                 test storage, geometry and available kernels" \
        "--grid                  compare all C++ and Python candidates (requires g++)" \
        "--profile [STAGE [N]]   time one stage serially, default P, 3 trials"
}
fail() { echo "$1" >&2; exit 2; }
while [ "$#" -gt 0 ]; do
    case "$1" in
        --jobs) export RDT_JOBS="${2:?Supply N or auto}"; shift 2 ;;
        --memory-mib) export RDT_MEMORY_MIB="${2:?Supply MiB}"; shift 2 ;;
        --outputs) export RDT_OUTPUTS="${2:?Supply output names}"; shift 2 ;;
        --expert-cache) export RDT_EXPERT_CACHE=1; shift ;;
        --no-cache) cache=no; shift ;;
        --python) backend=python; shift ;;
        --help|-h) usage; exit 0 ;;
        *) break ;;
    esac
done
if ! [[ "$RDT_JOBS" =~ ^(auto|[1-9][0-9]*)$ ]]; then fail "Invalid job count"; fi
if [[ -v RDT_MEMORY_MIB && ! "$RDT_MEMORY_MIB" =~ ^[1-9][0-9]*$ ]]; then fail "Invalid MiB"; fi
if [[ "$cache" = no && "$RDT_EXPERT_CACHE" = 1 ]]; then fail "Conflicting cache options"; fi
if [[ -v RDT_OUTPUTS && "${1:-}" != --frozen ]]; then fail "--outputs requires --frozen"; fi
if [[ "$RDT_EXPERT_CACHE" = 1 && "${1:-}" = --frozen ]]; then fail "--frozen uses archived models"; fi
case "${1:-}" in
    --demo|--check|--grid|--rebuild|--suite|--exact)
        if (( $# != 1 )); then usage >&2; exit 2; fi ;;
    --profile)
        if (( $# > 3 )) || ! [[ "${2-P}" =~ ^[H-P]$ && "${3-3}" =~ ^[1-9][0-9]*$ ]]; then
            usage >&2; exit 2
        fi ;;
    *)
        start=1
        if [[ "${1:-}" = --frozen ]]; then start=2; fi
        seen=""
        for stage in "${@:start}"; do
            if ! [[ "$stage" =~ ^[H-P]$ ]] || [[ "$seen" = *"$stage"* ]]; then
                usage >&2; exit 2
            fi
            seen+="$stage"
        done ;;
esac
if [[ "${1:-}" != --demo && ! -d common/prefix ]]; then
    fail "This mode needs the separate research data. Run bash verify.sh --demo for the public example."
fi
if [ "$backend" = auto ] && command -v g++ >/dev/null; then
    d=$(mktemp -d)
    trap 'rm -rf -- "$d"' EXIT
    if [ "$cache" = no ]; then export RDT_CACHE_DIR="$d"; fi
    RDT_KERNELS=$(python -m common.cache "$d")
    export RDT_KERNELS
fi
case "${1:-}" in
    --grid|--frozen|--suite)
        if [[ -z "${RDT_KERNELS:-}" ]]; then fail "This mode requires g++ and the native backend"; fi ;;
esac
case "${1:-}" in
    --demo) python -m src.demo ;;
    --suite) python -m src.suite ;;
    --rebuild) python -m src.rebuild ;;
    --grid) python -m src.check --grid ;;
    --exact) python -m src.exact ;;
    --check) python -m src.check ;;
    --profile) shift; python -m src.profile_costs "$@" ;;
    --frozen)
        shift
        if [ "$#" = 0 ]; then set -- P H I J K L M N O; fi
        python native/test.py "$RDT_KERNELS" "$@" ;;
    *)
        if [ "$#" = 0 ]; then set -- P H I J K L M N O; fi
        python -m src.run "$@" ;;
esac
