#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: $0 <model.onnx> <model.engine> [output.engine]" >&2
    exit 1
fi

ONNX="$1"
ENGINE="$2"
OUT="${3:-$ENGINE}"

[[ -f "$ONNX" ]] || {
    echo "ONNX not found: $ONNX" >&2
    exit 1
}

[[ -f "$ENGINE" ]] || {
    echo "Engine not found: $ENGINE" >&2
    exit 1
}

command -v python3 >/dev/null || {
    echo "python3 not found" >&2
    exit 1
}

mkdir -p "$(dirname "$OUT")"

python3 - "$ONNX" "$ENGINE" "$OUT" <<'PY'
import ast
import contextlib
import json
import mmap
import os
import shutil
import sys
import tempfile
from pathlib import Path


def iter_proto_fields(buf):
    """Yield (field_number, wire_type, value) from a raw protobuf buffer."""
    i = 0

    def varint():
        nonlocal i
        v = shift = 0
        while buf[i] & 0x80:
            v, i, shift = v | (buf[i] & 0x7F) << shift, i + 1, shift + 7
        v, i = v | buf[i] << shift, i + 1
        return v

    while i < len(buf):
        tag = varint()
        wire_type = tag & 7
        num = tag >> 3
        if wire_type == 0:
            yield num, wire_type, varint()
        elif wire_type == 1:
            yield num, wire_type, buf[i : i + 8]
            i += 8
        elif wire_type == 2:
            n = varint()
            yield num, wire_type, buf[i : i + n]
            i += n
        elif wire_type == 5:
            yield num, wire_type, buf[i : i + 4]
            i += 4
        else:
            return


def read_onnx_metadata(onnx_path: Path) -> dict:
    """Read ONNX metadata_props (protobuf field 14) without requiring the onnx package."""
    if onnx_path.stat().st_size == 0:
        return {}
    with open(onnx_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            buf = memoryview(mm)
            entries = []
            try:
                for num, wt, payload in iter_proto_fields(buf):
                    if num == 14 and wt == 2:
                        entries.append(bytes(payload))
            finally:
                payload = None
                buf.release()
        finally:
            mm.close()

    raw = {}
    for entry in entries:
        kv = {num: bytes(val) for num, wt, val in iter_proto_fields(entry) if wt == 2}
        if 1 in kv:
            raw[kv[1].decode("utf-8")] = kv.get(2, b"").decode("utf-8")

    allowed_keys = ("imgsz", "channels", "names")
    metadata = {k: raw[k] for k in allowed_keys if k in raw}

    # Convert stringified ONNX metadata values back to native JSON types (matching BaseBackend.apply_metadata)
    for k, v in list(metadata.items()):
        if k == "channels":
            with contextlib.suppress(ValueError):
                metadata[k] = int(v)
        elif k in {"imgsz", "names"} and isinstance(v, str):
            with contextlib.suppress(ValueError, SyntaxError):
                metadata[k] = ast.literal_eval(v)

    if "args" in raw:
        with contextlib.suppress(ValueError, SyntaxError):
            args = ast.literal_eval(raw["args"])
            if isinstance(args, dict) and "nms" in args:
                metadata["args"] = {"nms": args["nms"]}

    return metadata


def read_engine_info(engine_path: Path, offset: int) -> tuple[dict, list[list[int]]]:
    """Inspect serialized TensorRT engine for dynamic flag and min/opt/max batch sizes."""
    try:
        import tensorrt as trt
    except ImportError as e:
        raise RuntimeError("tensorrt Python package is required to read dynamic info from engine") from e

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    with open(engine_path, "rb") as f:
        f.seek(offset)
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")

    use_tensor_api = hasattr(engine, "num_io_tensors")
    num = range(engine.num_io_tensors) if use_tensor_api else range(engine.num_bindings)

    any_dynamic = False
    min_batch = opt_batch = max_batch = None
    output_shapes = []

    for i in num:
        if use_tensor_api:
            name = engine.get_tensor_name(i)
            is_input = engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            shape = [int(d) for d in engine.get_tensor_shape(name)]
        else:
            is_input = engine.binding_is_input(i)
            shape = [int(d) for d in engine.get_binding_shape(i)]

        if not is_input:
            output_shapes.append(shape)
            continue

        is_dyn = -1 in shape
        if shape and min_batch is None:
            if shape[0] == -1 and getattr(engine, "num_optimization_profiles", 0) > 0:
                min_s, opt_s, max_s = (
                    engine.get_tensor_profile_shape(name, 0) if use_tensor_api else engine.get_profile_shape(0, i)
                )
                min_batch, opt_batch, max_batch = int(min_s[0]), int(opt_s[0]), int(max_s[0])
            elif shape[0] > 0:
                min_batch = opt_batch = max_batch = shape[0]
        any_dynamic = any_dynamic or is_dyn

    info = {"dynamic": any_dynamic}
    if min_batch is not None:
        info["min_batch"] = min_batch
        info["opt_batch"] = opt_batch
        info["max_batch"] = max_batch
    return info, output_shapes


def engine_header_offset(engine_path: Path) -> tuple[int, dict]:
    """Return (offset, existing_metadata) if engine_path already has an Ultralytics JSON header."""
    size = engine_path.stat().st_size
    if size < 4:
        return 0, {}
    with open(engine_path, "rb") as f:
        n = int.from_bytes(f.read(4), byteorder="little", signed=True)
        if 0 < n <= size - 4:
            with contextlib.suppress(ValueError, UnicodeDecodeError):
                return 4 + n, json.loads(f.read(n).decode("utf-8"))
    return 0, {}


onnx_path = Path(sys.argv[1])
engine_path = Path(sys.argv[2])
out_path = Path(sys.argv[3])

metadata = read_onnx_metadata(onnx_path)
if not metadata:
    print(f"Error: no metadata_props found in {onnx_path}", file=sys.stderr)
    sys.exit(1)

offset, existing = engine_header_offset(engine_path)
if existing:
    print(f"Replacing existing Ultralytics metadata header ({offset} bytes) in {engine_path}")

try:
    engine_info, output_shapes = read_engine_info(engine_path, offset)
    metadata.update(engine_info)
except RuntimeError as e:
    print(f"Error: {e}", file=sys.stderr)
    sys.exit(1)

if metadata.get("args", {}).get("nms") is False and output_shapes:
    if not any(len(s) == 3 and s[1] == 300 and s[2] == 6 for s in output_shapes):
        print(
            f"Warning: args.nms is False but output shape {output_shapes} is not Bx300x6 "
            "(likely a YOLOv8/YOLO11 model, which should use nms=None). Correcting nms to None."
        )
        metadata["args"]["nms"] = None

meta_bytes = json.dumps(metadata).encode("utf-8")
header_len = len(meta_bytes).to_bytes(4, byteorder="little", signed=True)

fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=f".{out_path.name}.", suffix=".tmp")
try:
    with os.fdopen(fd, "wb") as dst, open(engine_path, "rb") as src:
        dst.write(header_len)
        dst.write(meta_bytes)
        src.seek(offset)
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    os.replace(tmp_name, out_path)
except Exception:
    with contextlib.suppress(OSError):
        os.unlink(tmp_name)
    raise

print(f"Added {len(metadata)} metadata keys ({len(meta_bytes)} bytes) to {out_path}")
PY
