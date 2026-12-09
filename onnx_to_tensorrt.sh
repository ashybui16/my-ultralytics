#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
    cat >&2 <<EOF
Usage: $0 <model.onnx> [model.engine] [options]

Options (required when ONNX has dynamic shapes):
  --min <batch>             Min batch size (positive integer, e.g. 1)
  --opt <batch>             Opt batch size (positive integer, e.g. 4)
  --max <batch>             Max batch size (positive integer, e.g. 8)
  --memPoolSize <MB>        TensorRT workspace size in MB (default: 4096)
  -h, --help                Show this help message
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 1
fi

ONNX=""
ENGINE=""
MIN_BATCH=""
OPT_BATCH=""
MAX_BATCH=""
MEM_POOL_SIZE="4096"

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --min)
            [[ $# -ge 2 ]] || { echo "Missing value for --min" >&2; exit 1; }
            MIN_BATCH="$2"
            shift 2
            ;;
        --min=*)
            MIN_BATCH="${1#*=}"
            shift
            ;;
        --opt)
            [[ $# -ge 2 ]] || { echo "Missing value for --opt" >&2; exit 1; }
            OPT_BATCH="$2"
            shift 2
            ;;
        --opt=*)
            OPT_BATCH="${1#*=}"
            shift
            ;;
        --max)
            [[ $# -ge 2 ]] || { echo "Missing value for --max" >&2; exit 1; }
            MAX_BATCH="$2"
            shift 2
            ;;
        --max=*)
            MAX_BATCH="${1#*=}"
            shift
            ;;
        --memPoolSize|--mem-pool-size)
            [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 1; }
            MEM_POOL_SIZE="$2"
            shift 2
            ;;
        --memPoolSize=*|--mem-pool-size=*)
            MEM_POOL_SIZE="${1#*=}"
            shift
            ;;
        -*)
            echo "Unknown option: $1" >&2
            usage
            exit 1
            ;;
        *)
            if [[ -z "$ONNX" ]]; then
                ONNX="$1"
            elif [[ -z "$ENGINE" ]]; then
                ENGINE="$1"
            else
                echo "Unexpected positional argument: $1" >&2
                usage
                exit 1
            fi
            shift
            ;;
    esac
done

[[ -n "$ONNX" ]] || { usage; exit 1; }
ENGINE="${ENGINE:-${ONNX%.*}.engine}"
ENGINE_DIR="$(dirname "$ENGINE")"
ENGINE_STEM="$(basename "${ENGINE%.*}")"
LOG_FILE="$ENGINE_DIR/${ENGINE_STEM}_build_log.txt"

validate_pos_int() {
    local name="$1"
    local val="$2"
    [[ "$val" =~ ^[1-9][0-9]*$ ]] || {
        echo "Invalid $name '$val': expected positive integer" >&2
        exit 1
    }
}

validate_pos_int "memPoolSize" "$MEM_POOL_SIZE"

[[ -f "$ONNX" ]] || {
    echo "ONNX not found: $ONNX" >&2
    exit 1
}

command -v trtexec >/dev/null || {
    echo "trtexec not found" >&2
    exit 1
}

command -v python3 >/dev/null || {
    echo "python3 not found" >&2
    exit 1
}

INSPECT_OUT="$(python3 - "$ONNX" <<'EOF'
import ast
import sys
try:
    import onnx
except ImportError:
    sys.stderr.write("python3 onnx package is required to inspect ONNX input shapes\n")
    sys.exit(1)

model = onnx.load(sys.argv[1], load_external_data=False)
init_names = {init.name for init in model.graph.initializer}
inputs = [inp for inp in model.graph.input if inp.name not in init_names]
if len(inputs) != 1:
    sys.stderr.write(f"Expected 1 ONNX input, found {len(inputs)}\n")
    sys.exit(1)

inp = inputs[0]
dims = inp.type.tensor_type.shape.dim
if not dims:
    sys.stderr.write(f"Input '{inp.name}' has no shape dimensions\n")
    sys.exit(1)

def fmt_dim(d):
    if d.dim_param:
        return "?"
    return str(d.dim_value) if d.dim_value > 0 else "?"

dim_strs = [fmt_dim(d) for d in dims]
is_dynamic = any(d == "?" for d in dim_strs)
batch = dim_strs[0]
rest_list = dim_strs[1:]

# If channel/imgsz are dynamic in the ONNX input shape, resolve them from ONNX metadata_props
if "?" in rest_list:
    meta = {p.key: p.value for p in model.metadata_props}
    if len(rest_list) == 3:
        if rest_list[0] == "?" and "channels" in meta:
            rest_list[0] = str(int(meta["channels"]))
        if (rest_list[1] == "?" or rest_list[2] == "?") and "imgsz" in meta:
            imgsz = ast.literal_eval(meta["imgsz"])
            if isinstance(imgsz, int):
                h = w = imgsz
            elif isinstance(imgsz, (list, tuple)) and len(imgsz) == 2:
                h, w = int(imgsz[0]), int(imgsz[1])
            elif isinstance(imgsz, (list, tuple)) and len(imgsz) == 1:
                h = w = int(imgsz[0])
            else:
                sys.stderr.write(f"Unsupported imgsz metadata: {meta['imgsz']}\n")
                sys.exit(1)
            if rest_list[1] == "?":
                rest_list[1] = str(h)
            if rest_list[2] == "?":
                rest_list[2] = str(w)

    if "?" in rest_list:
        sys.stderr.write(
            f"Cannot resolve dynamic channel/imgsz from ONNX shape ({'x'.join(dim_strs)}) or metadata_props\n"
        )
        sys.exit(1)

rest = "x".join(rest_list)
print(inp.name, "true" if is_dynamic else "false", batch, rest)
EOF
)"
read -r INPUT_NAME IS_DYNAMIC BATCH_DIM REST_DIMS <<<"$INSPECT_OUT"

MIN_SHAPE=""
OPT_SHAPE=""
MAX_SHAPE=""

if [[ "$IS_DYNAMIC" == "true" ]]; then
    if [[ -z "$MIN_BATCH" || -z "$OPT_BATCH" || -z "$MAX_BATCH" ]]; then
        echo "ONNX input \"$INPUT_NAME\" is dynamic. Missing required --min, --opt, and --max batch sizes." >&2
        exit 1
    fi
    validate_pos_int "--min" "$MIN_BATCH"
    validate_pos_int "--opt" "$OPT_BATCH"
    validate_pos_int "--max" "$MAX_BATCH"
    if (( MIN_BATCH > OPT_BATCH || OPT_BATCH > MAX_BATCH )); then
        echo "Expected min <= opt <= max batch size (got $MIN_BATCH, $OPT_BATCH, $MAX_BATCH)" >&2
        exit 1
    fi
    MIN_SHAPE="${MIN_BATCH}${REST_DIMS:+x$REST_DIMS}"
    OPT_SHAPE="${OPT_BATCH}${REST_DIMS:+x$REST_DIMS}"
    MAX_SHAPE="${MAX_BATCH}${REST_DIMS:+x$REST_DIMS}"
elif [[ "$BATCH_DIM" != "1" ]]; then
    echo "ONNX has static batch=$BATCH_DIM; expected static batch=1 when not dynamic." >&2
    exit 1
fi

mkdir -p "$ENGINE_DIR"

# Save all console output in the same directory as the engine file
exec > >(tee "$LOG_FILE") 2>&1

printf 'ONNX: %s\n' "$ONNX"
printf 'Engine: %s\n' "$ENGINE"
printf 'Log file: %s\n' "$LOG_FILE"
printf 'memPoolSize: workspace:%s\n' "$MEM_POOL_SIZE"
if [[ "$IS_DYNAMIC" == "true" ]]; then
    printf 'Input "%s" dynamic shapes: min=%s, opt=%s, max=%s\n' \
        "$INPUT_NAME" "$MIN_SHAPE" "$OPT_SHAPE" "$MAX_SHAPE"
else
    printf 'Input "%s" fixed batch=1 (%s)\n' "$INPUT_NAME" "${BATCH_DIM}${REST_DIMS:+x$REST_DIMS}"
fi

BUILD_ARGS=(
    "--onnx=$ONNX"
    "--saveEngine=$ENGINE"
    --fp16
    "--builderOptimizationLevel=${TRT_OPT_LEVEL:-5}"
    "--memPoolSize=workspace:$MEM_POOL_SIZE"
    --skipInference
)

if [[ "$IS_DYNAMIC" == "true" ]]; then
    BUILD_ARGS+=(
        "--minShapes=$INPUT_NAME:$MIN_SHAPE"
        "--optShapes=$INPUT_NAME:$OPT_SHAPE"
        "--maxShapes=$INPUT_NAME:$MAX_SHAPE"
    )
fi

# Build TensorRT engine
trtexec "${BUILD_ARGS[@]}"

printf '\nAll printed output has been saved to %s\n' "$LOG_FILE"
