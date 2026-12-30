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
        "Use --demo with the public files. All other modes require the research archive." \
        "The default mode refits the models and checks NLL for stages H through P." \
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
        "--parity                compare NumPy, frozen and native predictions and winners" \
        "--exact                 compare probability bytes with archived hashes" \
        "--reference             reproduce both hash sets with the archive CPU dispatch" \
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
    --demo|--check|--grid|--parity|--rebuild|--suite|--exact|--reference)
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
    fail "Research archive missing. Run bash verify.sh --demo to use synthetic data."
fi
if [[ "${1:-}" == --reference ]]; then
    [[ "$backend" == auto ]] || fail "--reference requires Python and C++"
    # Use NumPy's runtime CPU test before requesting an AVX-512 BLAS kernel.
    # Never force that kernel on CPUs where the OS cannot save the registers.
    unset NPY_DISABLE_CPU_FEATURES OPENBLAS_CORETYPE
    python - <<'PY'
from numpy._core._multiarray_umath import __cpu_features__
if not __cpu_features__.get("AVX512_SKX"):
    raise SystemExit("Reference dispatch needs AVX512_SKX. See docs/Archive.md for the tested host.")
PY
    export OPENBLAS_CORETYPE=SkylakeX
fi
if [ "$backend" = auto ] && command -v g++ >/dev/null; then
    build_dir=$(mktemp -d)
    trap 'rm -rf -- "$build_dir"' EXIT
    if [ "$cache" = no ]; then export RDT_CACHE_DIR="$build_dir"; fi
    RDT_KERNELS=$(python -m common.cache "$build_dir")
    export RDT_KERNELS
fi
case "${1:-}" in
    --grid|--frozen|--suite|--parity|--reference)
        if [[ -z "${RDT_KERNELS:-}" ]]; then fail "This mode requires g++ and the native backend"; fi ;;
esac
case "${1:-}" in
    --demo) python -m src.demo ;;
    --suite) python -m src.suite ;;
    --rebuild) python -m src.rebuild ;;
    --grid) python -m src.check --grid ;;
    --parity) python -m src.parity ;;
    --reference) python -m src.exact && python -m src.parity --require-raw ;;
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
