#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -lt 1 || $# -gt 4 ]]; then
    echo "Usage: $0 <model.pt> [imgsz] [dynamic] [nms]" >&2
    exit 1
fi

MODEL="$1"
IMGSZ="${2:-640}"
DYNAMIC="${3:-false}"
NMS="${4:-false}"

[[ -f "$MODEL" ]] || { echo "Model not found: $MODEL" >&2; exit 1; }
command -v yolo >/dev/null || { echo "yolo command not found in PATH" >&2; exit 1; }

ARGS=(
    "model=$MODEL"
    "format=onnx"
    "opset=17"
    "imgsz=$IMGSZ"
    "dynamic=$DYNAMIC"
    "nms=$NMS"
)

if [[ "${DYNAMIC,,}" == "false" || "$DYNAMIC" == "0" ]]; then
    ARGS+=("batch=1")
fi

yolo export "${ARGS[@]}"
