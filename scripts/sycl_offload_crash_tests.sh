#!/usr/bin/env bash
# Tests that separate the two hypotheses in docs/dev/sycl-offload-crash.md.
#
# Usage: scripts/sycl_offload_crash_tests.sh [variant ...]
#   variants: baseline noprefetch pinnedoff   (default: baseline noprefetch)
#
# Env:
#   MODEL_DIR  directory holding the three model files (default: .)
#   PYTHON     interpreter with cyllama-sycl installed (default: python)
#   RUNS       runs per variant (default: 3)
#   LABEL      tag for this session, e.g. wsl16g / wsl24g (default: run)
#   TIMEOUT    seconds per run before Ctrl-C is sent (default: 1800)
#
# Test 2 (memory limit): run "baseline" once, raise memory= in the Windows
# %UserProfile%\.wslconfig, run `wsl --shutdown`, then run "baseline" again
# with a different LABEL. The summary records MemTotal for each session.
#
# Source oneAPI first: source /opt/intel/oneapi/setvars.sh

set -u

MODEL_DIR=${MODEL_DIR:-.}
PYTHON=${PYTHON:-python}
RUNS=${RUNS:-3}
LABEL=${LABEL:-run}
TIMEOUT=${TIMEOUT:-1800}
VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(baseline noprefetch)

DIFFUSION="$MODEL_DIR/z_image_turbo-Q6_K.gguf"
VAE="$MODEL_DIR/ae.safetensors"
LLM="$MODEL_DIR/Qwen3-4B-Q8_0.gguf"

for f in "$DIFFUSION" "$VAE" "$LLM"; do
    [ -f "$f" ] || { echo "missing model file: $f (set MODEL_DIR)" >&2; exit 2; }
done
"$PYTHON" -c "import cyllama" 2>/dev/null || { echo "cyllama not importable with $PYTHON" >&2; exit 2; }

OUT="sycl-tests-$LABEL-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.txt"

mem_kb() { awk -v k="$1:" '$1 == k {print $2}' /proc/meminfo; }

{
    echo "label:      $LABEL"
    echo "date:       $(date -Is)"
    echo "kernel:     $(uname -r)"
    echo "cyllama:    $("$PYTHON" -c 'import cyllama; print(cyllama.__version__)')"
    echo "MemTotal:   $(( $(mem_kb MemTotal) / 1024 )) MiB"
    echo "SwapTotal:  $(( $(mem_kb SwapTotal) / 1024 )) MiB"
    echo "nproc:      $(nproc)"
    echo "SYCL devices:"
    sycl-ls 2>&1 | sed 's/^/  /' || echo "  sycl-ls not found"
    echo
} > "$SUMMARY"
cat "$SUMMARY"

# Sample system memory once a second until killed.
# Columns: seconds, MemAvailable MiB, MemFree MiB, SwapUsed MiB, Mlocked MiB
sample_memory() {
    local csv=$1 t0=$SECONDS
    echo "t,mem_available_mib,mem_free_mib,swap_used_mib,mlocked_mib" > "$csv"
    while :; do
        echo "$((SECONDS - t0)),$(( $(mem_kb MemAvailable) / 1024 )),$(( $(mem_kb MemFree) / 1024 )),$(( ($(mem_kb SwapTotal) - $(mem_kb SwapFree)) / 1024 )),$(( $(mem_kb Mlocked) / 1024 ))" >> "$csv"
        sleep 1
    done
}

# 139 is 128+SIGSEGV (cyllama >= 1.0.0); 1.0.0a0 exits 245 for the same crash.
describe_exit() {
    case $1 in
        0) echo ok ;;
        124) echo timeout ;;
        139|245) echo SIGSEGV ;;
        *) echo "exit $1" ;;
    esac
}

printf "%-11s %-4s %-9s %-6s %-8s %-10s %-9s %-9s\n" \
    variant run result steps pin_fail min_avail max_swap max_mlock >> "$SUMMARY"

for variant in "${VARIANTS[@]}"; do
    extra_args=()
    extra_env=()
    case $variant in
        baseline) ;;
        noprefetch) extra_args=(--disable-prefetch) ;;
        pinnedoff) extra_env=(GGML_SYCL_ENABLE_HOST_PINNED_MEM=0) ;;
        *) echo "unknown variant: $variant" >&2; exit 2 ;;
    esac
    if [ "$variant" = noprefetch ] && \
        ! "$PYTHON" -m cyllama.sd txt2img --help 2>/dev/null | grep -q -- --disable-prefetch; then
        echo "skipping noprefetch: this cyllama has no --disable-prefetch flag" | tee -a "$SUMMARY"
        continue
    fi

    for run in $(seq 1 "$RUNS"); do
        tag="$variant-$run"
        echo "=== $tag ==="
        sample_memory "$OUT/$tag.mem.csv" &
        sampler=$!
        env ${extra_env[@]+"${extra_env[@]}"} timeout -s INT -k 60 "$TIMEOUT" "$PYTHON" -m cyllama.sd txt2img \
            --diffusion-model "$DIFFUSION" --vae "$VAE" --llm "$LLM" \
            --steps 8 --cfg-scale 1.0 --seed 42 -H 1024 -W 512 \
            --offload-to-cpu --vae-on-cpu -p "a lovely cat" \
            --output "$OUT/$tag.png" ${extra_args[@]+"${extra_args[@]}"} > "$OUT/$tag.log" 2>&1
        rc=$?
        kill "$sampler" 2>/dev/null
        wait "$sampler" 2>/dev/null

        # Last "N/8" progress mark; the bar redraws with \r, so split on it.
        steps=$(tr '\r' '\n' < "$OUT/$tag.log" | grep -oE '\| *[0-9]+/8 ' | tail -1 | grep -oE '[0-9]+/8')
        pin_fail=$(grep -c 'failed to allocate .* pinned memory' "$OUT/$tag.log")
        stats=$(awk -F, 'NR > 1 {
                if (min == "" || $2 < min) min = $2
                if ($4 > swap) swap = $4
                if ($5 > lock) lock = $5
            } END {printf "%s %d %d", min, swap, lock}' "$OUT/$tag.mem.csv")
        read -r min_avail max_swap max_mlock <<< "$stats"
        printf "%-11s %-4s %-9s %-6s %-8s %-10s %-9s %-9s\n" \
            "$variant" "$run" "$(describe_exit $rc)" "${steps:-0/8}" "$pin_fail" \
            "$min_avail" "$max_swap" "$max_mlock" | tee -a "$SUMMARY"
    done
done

echo
echo "Memory columns are MiB. Logs, memory CSVs and images are in $OUT/."
echo "Send back the whole $OUT/ directory, or at least $SUMMARY."
