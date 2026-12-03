"""Reconstruction and comparison with the workstation's own CUDA runtime."""

from __future__ import annotations

import json
import os
import platform
import secrets
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from infra.geometry import CHECKPOINT_SHA256, depth_for_scene, walls_for_scene
from infra.reconstruction import clean_placement, compare, register_and_place, used_prior_mode, view_sheets
from pipeline.colmap_io import REQUIRED_FILES
from pipeline.errors import UsageError
from pipeline.fsutil import atomic_write_bytes, atomic_write_json, reset_dir, sha256_file
from pipeline.paths import run_paths
from pipeline.settings import CameraSettings, TrainSettings, settings_dict
from pipeline.splat_view import view_copies
from pipeline.tools import ColmapCli, FfmpegDecoder, FfprobeTool

SETUP_ADVICE = "see docs/local.md and run `revenant doctor`"
CUDA_SETUP = "Local GPU mode requires x86-64 Linux with NVIDIA CUDA (WSL2 also supported by the setup)"
DIFF_SPLATS = ("older_shown.ply", "newer_aligned.ply", "diff.ply")


def check_cuda(*, smoke_test: bool = False) -> str:
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise UsageError(f"{CUDA_SETUP}; {SETUP_ADVICE}")
    try:
        import gsplat
        import torch
    except (ImportError, OSError) as exc:
        raise UsageError(f"Could not load the CUDA packages ({exc}); install with `uv sync --extra local`") from exc
    if not torch.cuda.is_available():
        raise UsageError(
            f"PyTorch cannot see a CUDA GPU; check the NVIDIA driver and CUDA_VISIBLE_DEVICES; {SETUP_ADVICE}"
        )
    if smoke_test:
        try:
            means = torch.tensor([[0.0, 0.0, 2.0]], device="cuda", requires_grad=True)
            rgb, _, _ = gsplat.rasterization(
                means,
                torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda"),
                torch.full((1, 3), 0.2, device="cuda"),
                torch.full((1,), 0.9, device="cuda"),
                torch.ones((1, 3), device="cuda"),
                torch.eye(4, device="cuda")[None],
                torch.tensor([[[8.0, 0.0, 4.0], [0.0, 8.0, 4.0], [0.0, 0.0, 1.0]]], device="cuda"),
                8,
                8,
                packed=True,
            )
            rgb.sum().backward()
            torch.cuda.synchronize()
        except Exception as exc:
            raise UsageError(
                f"gsplat CUDA smoke test failed: {exc}\nCheck nvcc, CUDA_HOME and the C++ compiler."
            ) from exc
    return (
        f"{torch.cuda.get_device_name()} · CUDA {torch.version.cuda} "
        f"· torch {torch.__version__} · gsplat {gsplat.__version__}"
    )


def check_colmap(colmap: ColmapCli) -> str:
    expected = CameraSettings().colmap_version
    version = colmap.version()
    if version != expected:
        raise UsageError(f"COLMAP {expected} is required (found {version or 'no COLMAP on PATH'}); {SETUP_ADVICE}")
    return version


def geometry_weights() -> Path:
    try:
        from moge.model.v2 import MoGeModel  # noqa: F401
    except (ImportError, OSError) as exc:
        raise UsageError(f"Install MoGe-2 for depth and wall priors ({exc}); {SETUP_ADVICE}") from exc
    configured = os.environ.get("REVENANT_MOGE_WEIGHTS")
    if not configured:
        raise UsageError(f"Set REVENANT_MOGE_WEIGHTS to the pinned MoGe-2 checkpoint; {SETUP_ADVICE}")
    weights = Path(configured).expanduser()
    if not weights.is_file() or sha256_file(weights) != CHECKPOINT_SHA256:
        raise UsageError(f"MoGe-2 checkpoint missing or SHA-256 mismatch: {weights}; {SETUP_ADVICE}")
    return weights


def doctor(priors: str) -> None:
    for name, tool in (("FFmpeg", FfmpegDecoder()), ("FFprobe", FfprobeTool())):
        if not (version := tool.version()):
            raise UsageError(f"{name} is required on PATH; {SETUP_ADVICE}")
        print(f"{name}: {version}")
    print(f"COLMAP: {check_colmap(ColmapCli())}")
    print("Checking gsplat on CUDA. The first run can compile CUDA kernels.", flush=True)
    print(check_cuda(smoke_test=True))
    if priors != "none":
        print(f"MoGe-2 checkpoint: {geometry_weights()}")


def train(scene_dir: Path, out_ply: Path, settings: dict) -> dict:
    from infra.modal.trainer import make_plan, train_scene
    from pipeline.scene import read_scene

    mode = settings["prior_mode"]
    prior_info = {"requested": mode, "used": "none"}
    if mode != "none":
        root = scene_dir.parent
        prior_info["depth"] = depth_for_scene(root, geometry_weights())
        if not prior_info["depth"]["fitted_frames"]:
            prior_info["warning"] = "Depth priors did not fit the camera solve."
        else:
            prior_info["used"] = "depth"
            if mode == "walls":
                prior_info["walls"] = walls_for_scene(root)
                if prior_info["walls"].get("changed_frames", prior_info["walls"]["refined_patches"]):
                    prior_info["used"] = "walls"
                else:
                    prior_info["warning"] = "No wall patches passed the multi-view agreement check."
    plan = make_plan(settings, read_scene(scene_dir))
    report = train_scene(scene_dir, out_ply, plan, lambda line: print(line, flush=True), prior_info=prior_info)
    return json.loads(json.dumps(report, default=str))


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def local_diff(
    older_root: Path,
    older_run: str,
    newer_root: Path,
    newer_run: str,
    out_dir: Path,
    redo_registration: bool = False,
    *,
    repeat_before: dict | None = None,
) -> dict:
    older = run_paths(older_root.parent, older_root.name)
    newer = run_paths(newer_root.parent, newer_root.name)
    repeat = None
    if repeat_before is not None:
        from pipeline.paths import diff_dir

        ref = diff_dir(older_root.parent, older_root.name, repeat_before["commit"]) / "_local"
        if _read_json(ref / "placed.json").get("reg_id") != repeat_before["reg_id"]:
            raise UsageError("The cached local repeat placement changed. Align the repeat capture again.")
        repeat = ref / "placed"
    check_cuda()
    cache = out_dir / "_local"
    placed = cache / "placed"
    reg_file, placed_file = cache / "registration.json", cache / "placed.json"
    reg = _read_json(reg_file)
    same_runs = reg.get("older_run") == older_run and reg.get("newer_run") == newer_run
    has_model = all((placed / "scene/sparse/0" / name).is_file() for name in REQUIRED_FILES)
    if redo_registration or not same_runs or not reg.get("reg_id") or (reg.get("ok") and not has_model):
        colmap = ColmapCli()
        check_colmap(colmap)
        for path in (older.match, older.solved, newer.match, newer.solved, newer.frames):
            if not path.is_dir() or not any(path.iterdir()):
                raise UsageError(f"Missing registration input {path}; reconstruct the capture locally from its video")
        reg_file.unlink(missing_ok=True)
        placed_file.unlink(missing_ok=True)
        reset_dir(out_dir, placed)
        reg = register_and_place(
            cache / "registration",
            older.match,
            older.solved,
            newer.match,
            newer.solved,
            newer.frames,
            placed / "scene",
            colmap=colmap,
        )
        reg.update(older_run=older_run, newer_run=newer_run, reg_id=secrets.token_hex(6))
        atomic_write_json(reg_file, reg)

    meta = {}
    with TemporaryDirectory(dir=out_dir) as temp:
        stage = Path(temp)
        if not reg.get("ok"):
            result = {"ok": False, "reason": reg.get("reason"), "counts": {}}
        else:
            settings = settings_dict(TrainSettings(prior_mode=used_prior_mode(older_root)))
            current = _read_json(placed_file)
            if (
                current.get("reg_id") == reg["reg_id"]
                and current.get("settings") == settings
                and (placed / "clean.ply").is_file()
            ):
                meta = current
            else:
                placed_file.unlink(missing_ok=True)
                report = train(placed / "scene", placed / "trained.ply", settings)
                if report["geometry"]["used"] == settings["prior_mode"]:
                    meta = {
                        "reg_id": reg["reg_id"],
                        "settings": settings,
                        "train": report,
                        "clean": clean_placement(placed),
                    }
                    atomic_write_json(placed_file, meta)
            if meta:
                options = {"repeat_before": repeat} if repeat is not None else {}
                result = compare(older_root, placed, stage, **options)
            else:
                reason = report["geometry"].get("warning", "")
                result = {"ok": False, "reason": f"Could not match the older commit's geometry. {reason}", "counts": {}}
        for name in DIFF_SPLATS:
            source, dest = stage / name, out_dir / name
            if source.is_file():
                os.replace(source, dest)
            else:
                dest.unlink(missing_ok=True)
        # SOG copies for the web viewer (T19) when splat-transform is installed; a PLY that is not
        # there loses its old copy.
        views = view_copies(out_dir, DIFF_SPLATS)
        if result.get("ok"):
            result["view_copies"] = views
        atomic_write_json(out_dir / "registration.json", reg)
        atomic_write_json(out_dir / "diff.json", result)
        if meta:
            atomic_write_json(out_dir / "placed.json", meta)
        else:
            (out_dir / "placed.json").unlink(missing_ok=True)
    return {"registration": reg, "diff": result}


def local_render_views(older_root: Path, out_dir: Path, count: int) -> list[Path]:
    saved = []
    for name, data in view_sheets(older_root / "scene", out_dir, count):
        path = out_dir / "views" / name
        atomic_write_bytes(path, data)
        saved.append(path)
    return saved
