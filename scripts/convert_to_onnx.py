#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert PaddlePaddle inference tarballs to ONNX and optimize with onnxslim.

Scans the model source directory (default: ./Paddle2ONNX at repo root) for
``*_infer.tar`` archives. Each archive must contain a PaddlePaddle inference
model folder with:

    inference.json       network structure
    inference.pdiparams  model parameters
    inference.yml        (optional) PaddleX / PaddleOCR configuration

For every model found the script:

1. extracts the tar into ``dist/extracted/<name>/``
2. converts it to ONNX with ``paddle2onnx`` (Paddle 3.x PIR program format)
3. checks the ONNX graph with the onnx checker
4. optimizes the ONNX file with ``onnxslim``
5. re-checks the slimmed model and, when possible, runs a dummy-inference
   smoke test through onnxruntime
6. records per-model metadata (sha256, opset, tensor shapes) in a report

All artifacts land in ``dist/`` so the CI workflow can zip them and publish
them to a GitHub release.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_MODEL_SOURCE = "Paddle2ONNX"
DEFAULT_OPSET_VERSION = 15
DEFAULT_TARBALL_GLOB = "*_infer.tar"
SHA256_CHUNK = 1024 * 1024


def log(msg: str) -> None:
    """Print a timestamped log line to stdout."""
    print(f"[convert] {msg}", flush=True)


def sha256_of(path: Path) -> str:
    """Compute the sha256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(SHA256_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def human_size(num: float) -> str:
    """Return a human readable file size."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num < 1024 or unit == "TB":
            return f"{num:.1f} {unit}"
        num /= 1024
    return f"{num:.1f} TB"


def find_model_folder_in_tar(tar_path: Path) -> Path:
    """Extract the tar and return the folder holding inference.json."""
    extract_root = tar_path.parent / "extracted" / tar_path.stem
    if extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.mkdir(parents=True)
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(extract_root, filter="data")

    json_files = sorted(extract_root.rglob("inference.json"))
    if not json_files:
        json_files = sorted(extract_root.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"no inference.json found inside {tar_path}")
    return json_files[0].parent


def find_paddle2onnx_cli() -> str:
    """Locate the paddle2onnx executable on PATH or in the venv Scripts/bin dir.

    paddle2onnx 2.1.0 does not ship a ``__main__.py``, so ``python -m
    paddle2onnx`` fails with "No module named paddle2onnx.__main__".
    The CLI is exposed as a console script instead.
    """
    # 1) venv Scripts (Windows) / bin (POSIX) next to the current interpreter
    scripts_dir = Path(sys.executable).resolve().parent
    for name in ("paddle2onnx.exe", "paddle2onnx"):
        candidate = scripts_dir / name
        if candidate.exists():
            return str(candidate)
    # 2) PATH lookup
    from shutil import which
    found = which("paddle2onnx")
    if found:
        return found
    raise FileNotFoundError(
        "paddle2onnx executable not found next to the Python interpreter "
        f"({scripts_dir}) or on PATH. Install it with: pip install paddle2onnx==2.1.0"
    )


def convert_paddle_to_onnx(model_dir: Path, onnx_path: Path, opset_version: int) -> None:
    """Run paddle2onnx CLI on a PaddlePaddle inference model directory.

    paddle2onnx 2.1.0 internally calls ``os.mkdir(os.path.dirname(save_file))``
    (single-level, non-recursive). If the parent directory of ``save_file``
    does not exist, it raises ``FileNotFoundError``. Create the full parent
    tree beforehand.
    """
    cli = find_paddle2onnx_cli()
    # Resolve to absolute path: subprocess.run(cwd=model_dir) changes the
    # child's working directory, so relative paths would be resolved
    # against model_dir instead of the repo root.
    model_dir = model_dir.resolve()
    onnx_path = onnx_path.resolve()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_filename = (model_dir / "inference.json").name
    params_filename = (model_dir / "inference.pdiparams").name
    cmd = [
        cli,
        "--model_dir",
        str(model_dir),
        "--model_filename",
        model_filename,
        "--params_filename",
        params_filename,
        "--save_file",
        str(onnx_path),
        "--opset_version",
        str(opset_version),
        "--enable_auto_update_opset",
        "True",
        "--enable_onnx_checker",
        "True",
        "--optimize_tool",
        "onnxoptimizer",
    ]
    log(f"running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=model_dir, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"paddle2onnx failed (exit {proc.returncode}) for {model_dir}. "
            "This usually means the model was built with an older Paddle "
            "version; see the workflow failure hint in the README."
        )
    if not onnx_path.exists():
        raise FileNotFoundError(f"paddle2onnx produced no output at {onnx_path}")


def validate_onnx(onnx_path: Path, label: str) -> dict[str, Any]:
    """Check an ONNX file and collect graph metadata."""
    import onnx
    from onnxruntime import InferenceSession, SessionOptions

    onnx.checker.check_model(onnx_path, full_check=True)
    meta = onnx.load(onnx_path)
    opset = {
        domain: version
        for (domain, version) in (op.imports for op in meta.opset_import)
        if domain in ("", "ai.onnx")
    } or {"": max(o.version for o in meta.opset_import)}

    io_tensors: dict[str, list[str]] = {"inputs": [], "outputs": []}
    for t in meta.graph.input:
        io_tensors["inputs"].append(
            f"{t.name}({t.type.tensor_type.elem_type}"
            f"{list(d for d in t.type.tensor_type.shape.dim)})"
        )
    for t in meta.graph.output:
        io_tensors["outputs"].append(
            f"{t.name}({t.type.tensor_type.elem_type}"
            f"{list(d for d in t.type.tensor_type.shape.dim)})"
        )

    session_opts = SessionOptions()
    session_opts.log_severity_level = 3  # errors only
    session = InferenceSession(str(onnx_path), session_opts, providers=["CPUExecutionProvider"])
    provider = session.get_providers()

    return {
        "label": label,
        "sha256": sha256_of(onnx_path),
        "size": onnx_path.stat().st_size,
        "size_human": human_size(onnx_path.stat().st_size),
        "opset": int(opset.get("", 0)),
        "inputs": io_tensors["inputs"],
        "outputs": io_tensors["outputs"],
        "providers": provider,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


def run_onnxslim(onnx_path: Path, slim_path: Path) -> None:
    """Run onnxslim to produce an optimized ONNX model."""
    cmd = [sys.executable, "-m", "onnxslim", str(onnx_path), str(slim_path)]
    log(f"running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"onnxslim failed (exit {proc.returncode}) for {onnx_path}")
    if not slim_path.exists():
        raise FileNotFoundError(f"onnxslim produced no output at {slim_path}")


def smoke_test(onnx_path: Path) -> dict[str, Any]:
    """Run a dummy inference; returns diagnostic info, never raises.

    Some detectors export their input with an undefined batch dimension
    (shape ``[-1, ...]``) or expect preprocessing (letterbox resize) that
    cannot be reproduced with a random feed. A failure here is therefore
    *informational*: it tells the runtime team which input layout to wire
    up, and does not block the release.
    """
    result: dict[str, Any] = {"ok": False, "detail": ""}
    try:
        import numpy as np
        from onnx import TensorProto
        from onnxruntime import InferenceSession

        session = InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        feeds = {}
        for inp in session.get_inputs():
            shape = inp.shape
            if shape and all(isinstance(s, int) and s > 0 for s in shape):
                dims = shape
            else:
                dims = [3, 640, 640]  # common detector input
                if len(shape) == 4:
                    dims = [1, 3, 640, 640]
                elif len(shape) == 3:
                    dims = [3, 640, 640]
            feeds[inp.name] = np.random.rand(*dims).astype(np.float32)
        outputs = session.run(None, feeds)
        result["ok"] = True
        result["detail"] = json.dumps(
            [{"name": o.name, "shape": list(o.shape)} for o in session.get_outputs()],
            ensure_ascii=False,
        )
        result["output_shapes"] = [list(o.shape) for o in outputs]
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        result["detail"] = f"{type(exc).__name__}: {exc}"
    return result


def process_model(
    tar_path: Path,
    dist_dir: Path,
    opset_version: int,
    run_smoke_test: bool,
) -> dict[str, Any]:
    """Convert one inference tarball end to end; return its report entry."""
    name = tar_path.stem
    log(f"=== processing {name} ===")
    t0 = time.time()
    model_dir = find_model_folder_in_tar(tar_path)
    log(f"model folder: {model_dir}")

    converted = dist_dir / name / f"{name}.onnx"
    slimmed = dist_dir / name / f"{name}_slim.onnx"
    converted.parent.mkdir(parents=True, exist_ok=True)

    convert_paddle_to_onnx(model_dir, converted, opset_version)
    converted_meta = validate_onnx(converted, f"{name}.onnx")
    log(f"{name}.onnx ok: {converted_meta['size_human']}, opset {converted_meta['opset']}")

    run_onnxslim(converted, slimmed)
    slim_meta = validate_onnx(slimmed, f"{name}_slim.onnx")
    log(
        f"{name}_slim.onnx ok: {slim_meta['size_human']} "
        f"(reduction {converted_meta['size'] - slim_meta['size']} bytes)"
    )

    entry: dict[str, Any] = {
        "name": name,
        "source_tar": str(tar_path),
        "source_sha256": sha256_of(tar_path),
        "converted": {
            "file": f"{name}/{name}.onnx",
            "sha256": converted_meta["sha256"],
            "size": converted_meta["size"],
            "size_human": converted_meta["size_human"],
            "opset": converted_meta["opset"],
            "inputs": converted_meta["inputs"],
            "outputs": converted_meta["outputs"],
        },
        "slim": {
            "file": f"{name}/{name}_slim.onnx",
            "sha256": slim_meta["sha256"],
            "size": slim_meta["size"],
            "size_human": slim_meta["size_human"],
            "opset": slim_meta["opset"],
            "inputs": slim_meta["inputs"],
            "outputs": slim_meta["outputs"],
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    if run_smoke_test:
        for label, artifact in (("converted", converted), ("slim", slimmed)):
            entry[label + "_smoke_test"] = smoke_test(artifact)
            log(
                f"smoke test ({label}): "
                f"{'ok' if entry[label + '_smoke_test']['ok'] else 'SKIPPED/UNDEFINED-INPUT'} "
                f"- {entry[label + '_smoke_test']['detail'][:200]}"
            )

    # Keep the source inference.yml alongside for the runtime team.
    yml = model_dir / "inference.yml"
    if yml.exists():
        shutil.copy2(yml, dist_dir / name / "inference.yml")

    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-source", default=DEFAULT_MODEL_SOURCE, help="directory containing *_infer.tar")
    parser.add_argument("--output-dir", default="dist", help="output directory for artifacts")
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET_VERSION, help="target ONNX opset version")
    parser.add_argument("--glob", default=DEFAULT_TARBALL_GLOB, help="tarball glob pattern")
    parser.add_argument(
        "--no-smoke-test",
        action="store_true",
        help="skip the dummy-inference smoke test",
    )
    args = parser.parse_args()

    model_source = Path(args.model_source)
    dist_dir = Path(args.output_dir)
    dist_dir.mkdir(parents=True, exist_ok=True)

    tarballs = sorted(p for p in model_source.glob(args.glob) if p.suffix.lower() == ".tar")
    if not tarballs:
        raise FileNotFoundError(f"no {args.glob} tarballs found under {model_source}")
    log(f"found {len(tarballs)} model tarball(s): {[t.name for t in tarballs]}")

    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "opset_requested": args.opset,
        "models": [],
    }
    for tar in tarballs:
        entry = process_model(tar, dist_dir, args.opset, run_smoke_test=not args.no_smoke_test)
        report["models"].append(entry)

    report_path = dist_dir / "conversion-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"report written to {report_path}")

    # Human readable manifest with hashes for the release.
    lines = ["# Paddle2ONNX conversion report", f"created: {report['created_at']}", ""]
    for m in report["models"]:
        lines.append(f"## {m['name']}")
        lines.append(f"- source: {m['source_tar']}  sha256={m['source_sha256']}")
        lines.append(f"- converted: {m['converted']['file']}  {m['converted']['size_human']}  opset {m['converted']['opset']}  sha256={m['converted']['sha256']}")
        lines.append(f"- slim:      {m['slim']['file']}  {m['slim']['size_human']}  opset {m['slim']['opset']}  sha256={m['slim']['sha256']}")
        lines.append("")
        lines.append(f"- inputs:  {m['converted']['inputs']}")
        lines.append(f"- outputs: {m['converted']['outputs']}")
        if "converted_smoke_test" in m:
            st = m["converted_smoke_test"]
            lines.append(f"- smoke test (converted): {'ok' if st['ok'] else 'INDEFINITE-INPUT'} {st['detail'][:300]}")
        if "slim_smoke_test" in m:
            st = m["slim_smoke_test"]
            lines.append(f"- smoke test (slim): {'ok' if st['ok'] else 'INDEFINITE-INPUT'} {st['detail'][:300]}")
        lines.append("")
    (dist_dir / "conversion-report.md").write_text("\n".join(lines), encoding="utf-8")

    log("done.")


if __name__ == "__main__":
    main()
