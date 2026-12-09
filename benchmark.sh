#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 <model.engine> [shape]"
    echo "Example: $0 /path/to/model.engine"
    echo "Example: $0 /path/to/model.engine images:1x3x640x640"
    exit 1
fi

ENGINE="$1"
SHAPE="${2:-}"

[[ -f "$ENGINE" ]] || {
    echo "Engine not found: $ENGINE" >&2
    exit 1
}

command -v trtexec >/dev/null || {
    echo "trtexec not found in PATH" >&2
    exit 1
}

SHAPE_SOURCE="user"
if command -v python3 >/dev/null; then
    INSPECT_OUT="$(python3 - "$ENGINE" <<'EOF'
import contextlib
import json
import sys
from pathlib import Path

engine_path = Path(sys.argv[1])
size = engine_path.stat().st_size
if size >= 4:
    with open(engine_path, "rb") as f:
        n = int.from_bytes(f.read(4), byteorder="little", signed=True)
        if 0 < n <= size - 4:
            with contextlib.suppress(ValueError, UnicodeDecodeError):
                json.loads(f.read(n).decode("utf-8"))
                print("HEADER_ERROR")
                sys.exit(0)

try:
    import tensorrt as trt
except ImportError:
    print("NO_TRT")
    sys.exit(0)

logger = trt.Logger(trt.Logger.ERROR)
runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
if engine is None:
    print("DESERIALIZE_ERROR")
    sys.exit(0)

is_trt10 = not hasattr(engine, "num_bindings")
num = range(engine.num_io_tensors) if is_trt10 else range(engine.num_bindings)
opt_specs = []
static_specs = []
input_names = []

for i in num:
    if is_trt10:
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) != trt.TensorIOMode.INPUT:
            continue
        input_names.append(name)
        shape = [int(d) for d in engine.get_tensor_shape(name)]
        if -1 in shape and getattr(engine, "num_optimization_profiles", 0) > 0:
            _, opt_s, _ = engine.get_tensor_profile_shape(name, 0)
            opt_specs.append(f"{name}:{'x'.join(str(int(d)) for d in opt_s)}")
        else:
            static_specs.append(f"{name}:{'x'.join(str(d) for d in shape)}")
    else:
        if not engine.binding_is_input(i):
            continue
        name = engine.get_binding_name(i)
        input_names.append(name)
        shape = [int(d) for d in engine.get_binding_shape(i)]
        if -1 in shape and getattr(engine, "num_optimization_profiles", 0) > 0:
            _, opt_s, _ = engine.get_profile_shape(0, i)
            opt_specs.append(f"{name}:{'x'.join(str(int(d)) for d in opt_s)}")
        else:
            static_specs.append(f"{name}:{'x'.join(str(d) for d in shape)}")

first_input = input_names[0] if len(input_names) == 1 else ""
if opt_specs:
    print("DYNAMIC", ",".join(opt_specs), first_input)
else:
    print("STATIC", ",".join(static_specs), first_input)
EOF
)"
    read -r INSPECT_STATUS INSPECT_SHAPE FIRST_INPUT <<<"$INSPECT_OUT"
    case "$INSPECT_STATUS" in
        HEADER_ERROR)
            echo "Engine has Ultralytics metadata header; trtexec requires a raw TensorRT engine (run before add_engine_metadata.sh)." >&2
            exit 1
            ;;
        DESERIALIZE_ERROR)
            echo "Failed to deserialize TensorRT engine: $ENGINE" >&2
            exit 1
            ;;
        DYNAMIC)
            if [[ -z "$SHAPE" ]]; then
                SHAPE="$INSPECT_SHAPE"
                SHAPE_SOURCE="auto-opt"
            fi
            ;;
        STATIC)
            if [[ -z "$SHAPE" ]]; then
                SHAPE=""
                SHAPE_SOURCE="static ($INSPECT_SHAPE)"
            fi
            ;;
        NO_TRT)
            [[ -z "$SHAPE" ]] && SHAPE_SOURCE="auto-omitted (python3 tensorrt not installed)"
            ;;
        *)
            echo "Unexpected engine inspection output: $INSPECT_OUT" >&2
            exit 1
            ;;
    esac

    if [[ -n "$SHAPE" && "$SHAPE" != *":"* && -n "${FIRST_INPUT:-}" ]]; then
        SHAPE="${FIRST_INPUT}:${SHAPE}"
    fi
fi

DIR="$(dirname "$ENGINE")"
BASE="$(basename "$ENGINE")"
STEM="${BASE%.*}"

BENCHMARK_OUT="$DIR/${STEM}_benchmark.json"
PROFILE_OUT="$DIR/${STEM}_profile.json"
LAYER_OUT="$DIR/${STEM}_layers.json"
LOG_FILE="$DIR/${STEM}_log.txt"

# Save all console output to a text log in the same directory as the engine
exec > >(tee "$LOG_FILE") 2>&1

printf 'Engine: %s\n' "$ENGINE"
if [[ -n "$SHAPE" ]]; then
    printf 'Shape: %s (%s)\n' "$SHAPE" "$SHAPE_SOURCE"
else
    printf 'Shape: %s\n' "$SHAPE_SOURCE"
fi
printf 'Log file: %s\n' "$LOG_FILE"
printf '\nBenchmark output: %s\n' "$BENCHMARK_OUT"
printf 'Profile output: %s\n' "$PROFILE_OUT"
printf 'Layer info: %s\n' "$LAYER_OUT"

BENCHMARK_ARGS=(
    "--loadEngine=$ENGINE"
    --warmUp="${WARMUP:-2000}"
    --duration="${DURATION:-30}"
    --useCudaGraph
    --useSpinWait
    --noDataTransfers
    --exportTimes="$BENCHMARK_OUT"
)

PROFILE_ARGS=(
    "--loadEngine=$ENGINE"
    --warmUp="${PROFILE_WARMUP:-1000}"
    --duration="${PROFILE_DURATION:-10}"
    --useCudaGraph
    --separateProfileRun
    --dumpProfile
    --dumpLayerInfo
    --exportProfile="$PROFILE_OUT"
    --exportLayerInfo="$LAYER_OUT"
)

if [[ -n "$SHAPE" ]]; then
    BENCHMARK_ARGS+=("--shapes=$SHAPE")
    PROFILE_ARGS+=("--shapes=$SHAPE")
fi

# Benchmark: timing stats
trtexec "${BENCHMARK_ARGS[@]}"

# Per-layer profiling
trtexec "${PROFILE_ARGS[@]}"

printf '\nAll printed output has been saved to %s\n' "$LOG_FILE"
