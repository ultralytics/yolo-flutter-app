# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Export official YOLO26 LiteRT (.tflite) assets for the Flutter Android release.

Uses the Ultralytics `format=litert` export (litert-torch + litert-quantizer) with `quantize=8` (static INT8:
int8 weights + int8 activations, FP32 head outputs), which requires `ultralytics>=8.4.250` and runs on Linux x86 or
macOS with Python>=3.10. Static INT8 matches w8a32 file size while compiling cleanly on Qualcomm Hexagon and MediaTek
Neuron NPUs as well as LiteRT GPU and XNNPACK CPU backends.

Usage from the repository root:

    uv venv --python 3.12 .venv
    uv pip install --torch-backend cpu "ultralytics-opencv-headless[export-litert]>=8.4.250"
    uv run python scripts/export-tflite-models.py --verify
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "exports" / "yolo26-tflite"
DEFAULT_REPO = "ultralytics/yolo-flutter-app"
DEFAULT_TAG = "v0.7.0"
QUANTIZE = 8
QUANT_TAG = "int8"
SIZES = ("n", "s", "m", "l", "x")


@dataclass(frozen=True)
class TaskSpec:
    """Export settings for one YOLO task family."""

    suffix: str
    imgsz: int
    data: str


TASKS: dict[str, TaskSpec] = {
    "detect": TaskSpec("", 640, "coco128.yaml"),
    "segment": TaskSpec("-seg", 640, "coco128-seg.yaml"),
    "semantic": TaskSpec("-sem", 640, "cityscapes8.yaml"),
    "depth": TaskSpec("-depth", 640, "depth8.yaml"),
    "classify": TaskSpec("-cls", 224, "imagenet10"),
    "pose": TaskSpec("-pose", 640, "coco8-pose.yaml"),
    "obb": TaskSpec("-obb", 640, "dota8.yaml"),
}

_TASK_NAMES_CACHE: dict[str, dict[int, str]] = {}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--tag", default=DEFAULT_TAG)
    parser.add_argument("--sizes", nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--tasks", nargs="+", choices=TASKS.keys(), default=list(TASKS))
    parser.add_argument("--verify", action="store_true", help="Run one zero-input TFLite inference per exported file.")
    parser.add_argument("--force", action="store_true", help="Re-export assets that already exist in release-assets/.")
    parser.add_argument("--worker-model-id", help=argparse.SUPPRESS)
    parser.add_argument("--worker-task", choices=TASKS.keys(), help=argparse.SUPPRESS)
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload generated .tflite files to the GitHub release with gh release upload --clobber.",
    )
    return parser.parse_args()


def verify_tflite(path: Path, imgsz: int) -> list[tuple[int, ...]]:
    """Verify the fixed input size, run one zero-input inference, and return output shapes."""
    # ai_edge_litert ships with ultralytics[export-litert]; TensorFlow is not installed in that environment
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    shape = input_detail["shape"]
    if list(shape).count(imgsz) != 2:
        raise ValueError(f"{path.name} input is {shape.tolist()}; expected two {imgsz}-pixel spatial dimensions")
    dtype = input_detail["dtype"]
    sample = np.zeros(shape, dtype=dtype)
    if not np.issubdtype(dtype, np.floating):
        sample.fill(input_detail.get("quantization", (0.0, 0))[1])
    interpreter.set_tensor(input_detail["index"], sample)
    interpreter.invoke()
    return [tuple(detail["shape"].tolist()) for detail in interpreter.get_output_details()]


def tflite_metadata(path: Path) -> dict | None:
    """Return embedded Ultralytics TFLite metadata when present."""
    try:
        with zipfile.ZipFile(path) as zf:
            infos = [
                info for info in zf.infolist() if info.filename in {"metadata.json", "TFLITE_ULTRALYTICS_METADATA.json"}
            ]
            if infos:
                return json.loads(zf.read(infos[-1]))
    except Exception:
        return None
    return None


def task_names(task_name: str, suffix: str) -> dict[int, str]:
    """Return class names for the representative model in a task family."""
    if task_name not in _TASK_NAMES_CACHE:
        from ultralytics import YOLO

        weights_name = f"yolo26m{suffix}.pt"
        weights = ROOT / weights_name
        model = YOLO(weights if weights.exists() else weights_name)
        _TASK_NAMES_CACHE[task_name] = {int(k): str(v) for k, v in model.names.items()}
    return _TASK_NAMES_CACHE[task_name]


def append_tflite_metadata(path: Path, model_id: str, task_name: str, task: TaskSpec) -> None:
    """Append Ultralytics metadata to a TFLite model archive."""
    from ultralytics import __version__ as ultralytics_version

    metadata = {
        "description": f"Ultralytics {model_id} {QUANT_TAG} LiteRT model",
        "author": "Ultralytics",
        "date": time.strftime("%Y-%m-%d"),
        "version": ultralytics_version,
        "task": task_name,
        "batch": 1,
        "imgsz": [task.imgsz, task.imgsz],
        "names": task_names(task_name, task.suffix),
        "channels": 3,
        "stride": 32,
        "format": "litert",
        "int8": True,
        "end2end": False,
    }
    with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metadata.json", json.dumps(metadata, separators=(",", ":")))


def ensure_tflite_metadata(path: Path, model_id: str, task_name: str, task: TaskSpec) -> None:
    """Add TFLite metadata when it is missing or incomplete."""
    metadata = tflite_metadata(path)
    names = (metadata or {}).get("names")
    # The ultralytics LiteRT export already embeds a metadata.json with the fields the app reads (task, imgsz, names,
    # end2end, ...); only re-append when one of those is missing/wrong, so a complete export is left single-entry.
    if (
        metadata is None
        or metadata.get("task") != task_name
        or metadata.get("end2end") is not False
        or metadata.get("imgsz") != [task.imgsz, task.imgsz]
        or not isinstance(names, dict)
        or not names
    ):
        append_tflite_metadata(path, model_id, task_name, task)


def upload_assets(repo: str, tag: str, assets: list[Path]) -> None:
    """Upload generated assets to a GitHub release."""
    if not assets:
        return
    command = ["gh", "release", "upload", tag, "--repo", repo, "--clobber", *(str(path) for path in assets)]
    subprocess.run(command, check=True)


def display_path(path: Path) -> str:
    """Return a repository-relative path when possible."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _install_npu_export_patches(task_name: str) -> None:
    """Install export-time patches so all seven YOLO26 tasks compile cleanly on Qualcomm and MediaTek NPUs."""
    import torch
    from litert_quantizer import qtyping, quantizer, recipe
    from litert_quantizer.algorithms.uniform_quantize import (
        uniform_quantize_tensor as uqt,
    )

    # Floor per-channel symmetric int8 weight scales so folded-BN dead channels with nonzero bias never overflow int32
    # bias quantization (which both degrades depth accuracy and triggers MediaTek MDLA invalid constant data errors).
    orig_scale = uqt.tensor_zp_scale_from_min_max

    def safe_zp_scale(min_value, max_value, num_bits, symmetric, *args, **kwargs):
        zp, scale = orig_scale(min_value, max_value, num_bits, symmetric, *args, **kwargs)
        if symmetric and num_bits == 8 and isinstance(scale, np.ndarray) and scale.size > 1:
            scale = np.maximum(scale, np.float32(1e-5))
        return zp, scale

    uqt.tensor_zp_scale_from_min_max = safe_zp_scale

    if task_name == "depth":
        # MediaTek Neuron lacks EXP; sigmoid(x) / sigmoid(-x) equals exp(x) to ~6e-7 on clamped log-depth [-4, 5].
        orig_exp = torch.exp

        def npu_exp(x, *args, **kwargs):
            if not args and not kwargs and isinstance(x, torch.Tensor):
                return torch.sigmoid(x) / torch.sigmoid(-x)
            return orig_exp(x, *args, **kwargs)

        torch.exp = npu_exp
    elif task_name == "obb":
        # MediaTek Neuron lacks SIN/COS/FLOOR/ROUND; Q/DQ rounding reduces unbounded OBB26 angles to [-pi, pi], then
        # half-angle Taylor + double-angle identities compute sin/cos to ~3e-6 across [-800, 800] rad.
        import litert_torch  # noqa: F401 - registers torch.ops.quantized_decomposed
        from ultralytics.nn.modules import OBB

        def decode_bboxes_taylor(self, bboxes, anchors, angle):
            q = torch.ops.quantized_decomposed
            turns = q.dequantize_per_tensor(
                q.quantize_per_tensor(angle / (2 * math.pi), 1.0, 0, -128, 127, torch.int8),
                1.0,
                0,
                -128,
                127,
                torch.int8,
            )
            h = (angle - (2 * math.pi) * turns) / 2
            h2 = h * h
            sin = h * (1 + h2 * (-1 / 6 + h2 * (1 / 120 + h2 * (-1 / 5040 + h2 / 362880))))
            cos = 1 + h2 * (-1 / 2 + h2 * (1 / 24 + h2 * (-1 / 720 + h2 * (1 / 40320 - h2 / 3628800))))
            sin, cos = 2 * sin * cos, cos * cos - sin * sin
            lt, rb = bboxes.split(2, dim=1)
            xf, yf = ((rb - lt) / 2).split(1, dim=1)
            xy = torch.cat([xf * cos - yf * sin, xf * sin + yf * cos], dim=1) + anchors
            return torch.cat([xy, lt + rb], dim=1)

        OBB.decode_bboxes = decode_bboxes_taylor
    elif task_name == "classify":
        # Dynamic w8a32 FULLY_CONNECTED fails MediaTek NPU partitioning; FP16 weights preserve FP32 logits on all NPUs.
        orig_dyn = quantizer.Quantizer.add_dynamic_config

        def fp16_cls_linear(self, regex, operation_name, *args, **kwargs):
            if operation_name == qtyping.TFLOperationName.FULLY_CONNECTED:
                self.update_quantization_recipe(
                    regex=regex,
                    operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
                    algorithm_key=recipe.AlgorithmName.FLOAT_CASTING,
                    op_config=qtyping.OpQuantizationConfig(
                        weight_tensor_config=qtyping.TensorQuantizationConfig(
                            num_bits=16, dtype=qtyping.TensorDataType.FLOAT
                        ),
                        compute_precision=qtyping.ComputePrecision.FLOAT,
                        explicit_dequantize=True,
                    ),
                )
                return None
            return orig_dyn(self, regex, operation_name, *args, **kwargs)

        quantizer.Quantizer.add_dynamic_config = fp16_cls_linear


def export_one(model_id: str, task_name: str, output_dir: Path) -> None:
    """Export one YOLO model to static int8 LiteRT with NPU-compatible ops."""
    from ultralytics import YOLO

    task = TASKS[task_name]
    _install_npu_export_patches(task_name)
    os.chdir(output_dir)
    YOLO(output_dir / f"{model_id}.pt").export(
        format="litert",
        quantize=QUANTIZE,
        data=task.data,
        nms=None,
        imgsz=task.imgsz,
        batch=1,
    )


def exported_tflite_path(output_dir: Path, model_id: str) -> Path | None:
    """Find the exported LiteRT .tflite for a model (single-file `<model_id>_int8.tflite`)."""
    candidates = (
        output_dir / f"{model_id}_{QUANT_TAG}.tflite",
        Path("/ultralytics/weights") / f"{model_id}_{QUANT_TAG}.tflite",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def run_export_worker(model_id: str, task_name: str, output_dir: Path) -> Path:
    """Run a child export process (for memory isolation) and return the generated LiteRT .tflite path."""
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--output-dir",
        str(output_dir),
        "--worker-model-id",
        model_id,
        "--worker-task",
        task_name,
    ]
    returncode = subprocess.run(command, check=False).returncode
    exported = exported_tflite_path(output_dir, model_id)
    if exported is None:
        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, command)
        raise FileNotFoundError(f"No LiteRT export found for {model_id}")
    if returncode != 0:
        print(f"worker for {model_id} exited {returncode}; using generated {exported.name}", flush=True)
    return exported


def main() -> None:
    """Export requested YOLO LiteRT release assets."""
    args = parse_args()
    from ultralytics import __version__
    from ultralytics.utils.checks import check_version

    check_version(__version__, ">=8.4.250", name="ultralytics", hard=True)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.worker_model_id:
        if not args.worker_task:
            raise ValueError("--worker-task is required with --worker-model-id")
        export_one(args.worker_model_id, args.worker_task, output_dir)
        return

    os.chdir(output_dir)
    release_dir = output_dir / "release-assets"
    release_dir.mkdir(parents=True, exist_ok=True)

    assets: list[Path] = []
    for task_name in args.tasks:
        task = TASKS[task_name]
        for size in args.sizes:
            model_id = f"yolo26{size}{task.suffix}"
            target = release_dir / f"{model_id}_{QUANT_TAG}.tflite"
            if target.exists() and not args.force:
                ensure_tflite_metadata(target, model_id, task_name, task)
                outputs = verify_tflite(target, task.imgsz) if args.verify else []
                suffix = f" outputs={outputs}" if outputs else ""
                print(f"\nSkipping {model_id}; asset exists at {display_path(target)}{suffix}")
                assets.append(target)
                continue
            print(f"\nExporting {model_id} ({task_name}, imgsz={task.imgsz}, quantize={QUANT_TAG}, data={task.data})")
            exported = exported_tflite_path(output_dir, model_id)
            if exported is not None and not args.force:
                print(f"using existing generated {display_path(exported)}")
            else:
                exported = run_export_worker(model_id, task_name, output_dir)
            shutil.copy2(exported, target)
            ensure_tflite_metadata(target, model_id, task_name, task)
            outputs = verify_tflite(target, task.imgsz) if args.verify else []
            suffix = f" outputs={outputs}" if outputs else ""
            print(f"asset {display_path(target)} size={target.stat().st_size / 1_000_000:.2f} MB{suffix}")
            assets.append(target)

    if args.upload:
        upload_assets(args.repo, args.tag, assets)

    print(f"\nPrepared {len(assets)} LiteRT release assets in {release_dir}")


if __name__ == "__main__":
    main()
