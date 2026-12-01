"""Offline benchmark manifests and baseline/candidate comparisons (docs/benchmark.md).

Reads only what a finished run already wrote: `report.json`, `reports/{frames,cameras,train}.json`
and, when present, the scene model's `cameras.bin` and `images.bin` (`scene/sparse/0`). Nothing
here trains, renders, decodes video or talks to Modal; it copies recorded numbers and says which
evidence is missing. Whether a number is "measured" depends on the run that wrote the report
(AGENTS.md rule 4), not on this module.

Manifest (`revenant.benchmark_manifest`, version 1): one entry per run with its capture identity,
camera fingerprints, training settings, held-out policy and run ids. Every value that could not be
read is null and has a line in the entry's `missing` list.

Comparison (`revenant.benchmark_comparison`, version 1): a comparability verdict for a
baseline/candidate pair, the raw and colour-fitted held-out scores side by side, and the T12 PSNR
criterion only when the verdict is `comparable`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pipeline.errors import ColmapFormatError
from pipeline.fsutil import atomic_write_bytes

MANIFEST_SCHEMA = "revenant.benchmark_manifest"
MANIFEST_VERSION = 1
COMPARISON_SCHEMA = "revenant.benchmark_comparison"
COMPARISON_VERSION = 1

COMPARABLE = "comparable"
INCOMPARABLE = "incomparable"
INSUFFICIENT = "insufficient_evidence"
MATCH, MISMATCH, UNKNOWN = "match", "mismatch", "unknown"

# Held-out score keys in train.json `counts.holdout` (infra/modal/trainer.py `_score_holdout`).
SCORES = (
    ("psnr", "raw", "dB"),
    ("psnr_color_fit", "colour-fitted", "dB"),
    ("ssim", "raw", ""),
)


@dataclass(frozen=True)
class BenchmarkSettings:
    # docs/tasks.md T12: "held-out PSNR at least 2 dB over baseline". A plan target, not a measured
    # value. Which PSNR (raw or after the colour fit) decides T12 is left to the GPU-validation
    # work, so the criterion is reported for each one separately and never merged.
    t12_min_psnr_gain_db: float = 2.0


T12_NOT_ASSESSED = (
    "no colour blotches on walls (look at the splats)",
    "owner side-by-side check in SuperSplat against omnisplat's splat of the same clip",
)


# --- reading a run folder -------------------------------------------------------------------


def _read_json(path: Path, missing: list[dict], field: str) -> dict | None:
    if not path.is_file():
        missing.append({"field": field, "reason": f"{path.name} not found"})
        return None
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        missing.append({"field": field, "reason": f"{path.name} is not readable JSON ({exc.__class__.__name__})"})
        return None
    if not isinstance(data, dict):
        missing.append({"field": field, "reason": f"{path.name} is not a JSON object"})
        return None
    return data


def _get(d: dict | None, *keys: str):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _sha256_json(obj: object) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=True)
    return hashlib.sha256(text.encode()).hexdigest()


def holdout_indices(count: int, every: int) -> list[int]:
    """The trainer's held-out image indices: every n-th from n - 1, none when every <= 1. A copy of
    infra/modal/trainer.py `holdout_views` (pipeline/ never imports infra/); a test keeps them equal."""
    return list(range(every - 1, count, every)) if every > 1 else []


def _scene_fingerprints(scene_sparse: Path, missing: list[dict]) -> dict:
    """Intrinsics, image order and poses of the scene the trainer reads (exact float values)."""
    from pipeline.colmap_io import CAMERA_MODELS, read_cameras, read_images

    out: dict = {"intrinsics": None, "intrinsics_sha256": None, "image_names": None, "solve_sha256": None}
    if not scene_sparse.is_dir():
        for field in ("camera.intrinsics_sha256", "camera.solve_sha256", "holdout.names"):
            missing.append({"field": field, "reason": "scene/sparse/0 not found (camera files not kept or not copied)"})
        return out
    try:
        cams = read_cameras(scene_sparse)
        ims = read_images(scene_sparse)
    except ColmapFormatError as exc:
        for field in ("camera.intrinsics_sha256", "camera.solve_sha256", "holdout.names"):
            missing.append({"field": field, "reason": f"scene model unreadable: {exc}"})
        return out
    intrinsics = [
        {
            "camera_id": int(cid),
            "model": CAMERA_MODELS[int(mid)][0],
            "width": int(w),
            "height": int(h),
            "params": [float(p) for p in params],
        }
        for cid, mid, w, h, params in zip(cams.ids, cams.model_ids, cams.widths, cams.heights, cams.params, strict=True)
    ]
    poses = [
        [name, int(cid), [float(v) for v in q], [float(v) for v in t]]
        for name, cid, q, t in zip(ims.names, ims.camera_ids, ims.qvec, ims.tvec, strict=True)
    ]
    out["intrinsics"] = intrinsics
    out["intrinsics_sha256"] = _sha256_json(intrinsics)
    out["image_names"] = list(ims.names)
    out["solve_sha256"] = _sha256_json({"intrinsics": intrinsics, "images": poses})
    return out


def _probe(frames: dict | None) -> dict:
    return _get(frames, "counts", "probe") or {}


def build_entry(run_dir: Path, label: str | None = None) -> dict:
    """One manifest entry from a run folder (`outputs/<commit>/`). Never raises for missing files."""
    run_dir = Path(run_dir)
    missing: list[dict] = []
    report = _read_json(run_dir / "report.json", missing, "report")
    frames = _read_json(run_dir / "reports" / "frames.json", missing, "reports.frames")
    cameras = _read_json(run_dir / "reports" / "cameras.json", missing, "reports.cameras")
    train = _read_json(run_dir / "reports" / "train.json", missing, "reports.train")
    scene = _scene_fingerprints(run_dir / "scene" / "sparse" / "0", missing)

    probe = _probe(frames)
    capture = {
        "video_name": _get(report, "video_name"),
        "video_sha256": _get(report, "video_sha256") or _get(train, "video_sha256") or _get(frames, "video_sha256"),
        "duration_s": _get(report, "duration_s") or probe.get("duration_s"),
        "width": probe.get("width"),
        "height": probe.get("height"),
        "fps": probe.get("fps"),
        "rotation": probe.get("rotation"),
        "decoded_frames": _get(report, "decoded_frames"),
        "selected_frames": _get(report, "selected_frames"),
        "frame_settings": _get(frames, "settings"),
    }
    shas = {s for s in (_get(report, "video_sha256"), _get(train, "video_sha256")) if s}
    if len(shas) > 1:
        missing.append({"field": "capture.video_sha256", "reason": "report.json and train.json name different videos"})
        capture["video_sha256"] = None
    if not capture["video_sha256"]:
        missing.append({"field": "capture.video_sha256", "reason": "no video hash recorded"})

    train_images = _get(train, "counts", "images")
    names = scene["image_names"]
    if names is not None and isinstance(train_images, int) and train_images != len(names):
        missing.append(
            {
                "field": "camera.solve_sha256",
                "reason": f"scene/sparse/0 has {len(names)} images but training used {train_images}; "
                "the scene folder changed after training",
            }
        )
        scene.update(intrinsics_sha256=None, solve_sha256=None, image_names=None)
        names = None
    camera = {
        "camera_model": _get(cameras, "settings", "camera_model"),
        "colmap_version": _get(cameras, "settings", "colmap_version") or _get(cameras, "versions", "colmap"),
        "sequential_overlap": _get(cameras, "settings", "sequential_overlap"),
        "mapper_used": _get(cameras, "counts", "mapper_used"),
        "placed_images": _get(report, "placed_images"),
        "kept_images": _get(report, "kept_images"),
        "scene_images": _get(cameras, "counts", "scene_images"),
        "scene_intrinsics": scene["intrinsics"],
        "intrinsics_sha256": scene["intrinsics_sha256"],
        "solve_sha256": scene["solve_sha256"],
        # The train report records no scene hash, so the scene folder is read as it is on disk.
        "solve_source": "scene/sparse/0 on disk" if scene["solve_sha256"] else None,
    }

    settings = _get(train, "settings")
    counts = _get(train, "counts") or {}
    training = {
        "preset": _get(report, "preset"),
        "train_options": _get(report, "train_options"),
        "settings": settings,
        "settings_sha256": _sha256_json(settings) if isinstance(settings, dict) else None,
        "strategy": counts.get("strategy"),
        "steps": counts.get("steps"),
        "reached_steps": counts.get("reached_steps"),
        "stop_reason": counts.get("stop_reason"),
        "geometry_used": _get(counts, "geometry", "used"),
        "images": train_images,
        "gpu": counts.get("gpu"),
        "versions": _get(train, "versions"),
    }
    if train is not None and settings is None:
        missing.append({"field": "training.settings", "reason": "train.json has no settings"})

    holdout = _holdout(train, settings, counts, names, missing)

    run = {
        "run_id": _get(report, "run_id"),
        "run_ids": _get(report, "run_ids"),
        "train_run_id": counts.get("run_id"),
        "started_at": _get(report, "started_at"),
        "finished_at": _get(report, "finished_at"),
    }
    if run["run_id"] is None and run["train_run_id"] is None:
        missing.append({"field": "run.run_id", "reason": "no run id recorded"})

    artifact = _get(report, "artifact") or {}
    return {
        "label": label or run_dir.name,
        "path": str(run_dir),
        "commit_name": _get(report, "commit_name"),
        "status": _get(report, "status"),
        "train_status": _get(train, "status"),
        "simulated": bool(_get(report, "simulated") or _get(train, "simulated")),
        "run": run,
        "capture": capture,
        "camera": camera,
        "training": training,
        "holdout": holdout,
        "artifact": {"sha256": artifact.get("sha256"), "gaussians": artifact.get("gaussians")},
        "missing": missing,
    }


def _holdout(train: dict | None, settings: dict | None, counts: dict, names: list[str] | None, missing: list) -> dict:
    out: dict = {"state": UNKNOWN, "every": None, "views": None, "names": None, "names_sha256": None}
    out["scores"] = {key: None for key, _, _ in SCORES}
    if train is None:
        missing.append({"field": "holdout", "reason": "train.json not found"})
        return out
    every = _get(settings, "holdout_every")
    if "holdout" not in counts:
        out["state"] = "not_recorded"
        missing.append({"field": "holdout", "reason": "train.json predates held-out scoring (no counts.holdout)"})
        return out
    scored = counts.get("holdout")
    if scored is None:
        out["state"] = "off"
        out["every"] = every
        missing.append({"field": "holdout.scores", "reason": f"held-out scoring was off (holdout_every={every})"})
        return out
    out["state"] = "scored"
    out["every"] = scored.get("every", every)
    out["views"] = scored.get("views")
    for key, _, _ in SCORES:
        value = scored.get(key)
        if isinstance(value, int | float) and math.isfinite(value):
            out["scores"][key] = float(value)
        else:
            missing.append({"field": f"holdout.scores.{key}", "reason": "not recorded or not finite"})
    if names is not None and isinstance(out["every"], int):
        held = [names[i] for i in holdout_indices(len(names), out["every"])]
        if out["views"] is not None and len(held) != out["views"]:
            missing.append(
                {
                    "field": "holdout.names",
                    "reason": f"scene gives {len(held)} held-out views, train.json {out['views']}",
                }
            )
        else:
            out["names"] = held
            out["names_sha256"] = _sha256_json(held)
    elif names is None and not any(m["field"] == "holdout.names" for m in missing):
        missing.append({"field": "holdout.names", "reason": "scene image order unavailable"})
    return out


def build_manifest(runs: Sequence[tuple[str | None, Path]]) -> dict:
    entries = [build_entry(path, label) for label, path in runs]
    labels = [e["label"] for e in entries]
    dupes = sorted({x for x in labels if labels.count(x) > 1})
    if dupes:
        raise ValueError(f"duplicate labels {', '.join(dupes)}; name runs as LABEL=PATH")
    return {"schema": MANIFEST_SCHEMA, "version": MANIFEST_VERSION, "runs": entries}


def load_manifest(path: Path) -> dict:
    data = json.loads(Path(path).read_bytes())
    if not isinstance(data, dict) or data.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{path} is not a {MANIFEST_SCHEMA} file")
    if data.get("version") != MANIFEST_VERSION:
        raise ValueError(f"{path} has manifest version {data.get('version')}; this tool reads {MANIFEST_VERSION}")
    if not isinstance(data.get("runs"), list):
        raise ValueError(f"{path} has no runs list")
    return data


def find_entry(manifest: dict, label: str) -> dict:
    for e in manifest["runs"]:
        if e.get("label") == label:
            return e
    known = ", ".join(str(e.get("label")) for e in manifest["runs"])
    raise ValueError(f"no run labelled {label!r} in the manifest (labels: {known})")


# --- comparability --------------------------------------------------------------------------


def _check(name: str, a, b, detail: str, *, unknown_reason: str | None = None) -> dict:
    if a is None or b is None:
        state = UNKNOWN
        detail = unknown_reason or f"{detail}: not recorded for {'both runs' if a is None and b is None else 'one run'}"
    else:
        state = MATCH if a == b else MISMATCH
    return {"name": name, "state": state, "baseline": a, "candidate": b, "detail": detail}


def _missing_reason(entry: dict, prefix: str) -> str | None:
    reasons = [m["reason"] for m in entry.get("missing", []) if m["field"].startswith(prefix)]
    return "; ".join(dict.fromkeys(reasons)) or None


def check_comparability(baseline: dict, candidate: dict) -> dict:
    """Same capture, same camera solve and same held-out views, or why not."""
    checks = []

    def finished(e: dict) -> bool | None:
        status, train_status = e.get("status"), e.get("train_status")
        if status == "failed" or train_status == "failed":
            return False
        if status is None or train_status is None:
            return None  # a report is missing: unknown, not a failure
        return status == "completed" and train_status == "success"

    fa, fb = finished(baseline), finished(candidate)
    checks.append(
        {
            "name": "finished",
            "state": UNKNOWN if fa is None or fb is None else (MATCH if fa and fb else MISMATCH),
            "baseline": fa,
            "candidate": fb,
            "detail": "both runs completed with a successful training step",
        }
    )
    sa, sb = bool(baseline.get("simulated")), bool(candidate.get("simulated"))
    checks.append(
        {
            "name": "real_runs",
            "state": MISMATCH if sa or sb else MATCH,
            "baseline": not sa,
            "candidate": not sb,
            "detail": "neither report is marked simulated",
        }
    )

    def why(prefix: str) -> str | None:
        parts = [r for r in (_missing_reason(baseline, prefix), _missing_reason(candidate, prefix)) if r]
        return "; ".join(dict.fromkeys(parts)) or None

    checks.append(
        _check(
            "same_capture",
            _get(baseline, "capture", "video_sha256"),
            _get(candidate, "capture", "video_sha256"),
            "video SHA-256",
            unknown_reason=why("capture.video_sha256"),
        )
    )
    checks.append(
        _check(
            "same_intrinsics",
            _get(baseline, "camera", "intrinsics_sha256"),
            _get(candidate, "camera", "intrinsics_sha256"),
            "scene camera model, size and parameters (cameras.bin)",
            unknown_reason=why("camera.intrinsics_sha256"),
        )
    )
    checks.append(
        _check(
            "same_camera",
            _get(baseline, "camera", "solve_sha256"),
            _get(candidate, "camera", "solve_sha256"),
            "scene intrinsics, image order and poses (scene/sparse/0)",
            unknown_reason=why("camera.solve_sha256"),
        )
    )
    hb, hc = baseline.get("holdout") or {}, candidate.get("holdout") or {}
    if hb.get("state") != "scored" or hc.get("state") != "scored":
        reason = why("holdout") or "held-out scores missing"
        checks.append(
            {
                "name": "same_holdout",
                "state": UNKNOWN,
                "baseline": hb.get("state"),
                "candidate": hc.get("state"),
                "detail": reason,
            }
        )
    elif (hb.get("every"), hb.get("views")) != (hc.get("every"), hc.get("views")):
        checks.append(
            {
                "name": "same_holdout",
                "state": MISMATCH,
                "baseline": {"every": hb.get("every"), "views": hb.get("views")},
                "candidate": {"every": hc.get("every"), "views": hc.get("views")},
                "detail": "held-out policy (every, views) differs",
            }
        )
    else:
        checks.append(
            _check(
                "same_holdout",
                hb.get("names_sha256"),
                hc.get("names_sha256"),
                f"held-out image names (every {hb.get('every')}, {hb.get('views')} views)",
                unknown_reason=why("holdout.names"),
            )
        )

    holdout_check = checks[-1]
    na, nb = hb.get("names"), hc.get("names")
    if holdout_check["state"] == MISMATCH and isinstance(na, list) and isinstance(nb, list):
        holdout_check["detail"] += f"; {len(set(na) & set(nb))} of {len(na)} held-out images shared"
    states = [c["state"] for c in checks]
    verdict = INCOMPARABLE if MISMATCH in states else INSUFFICIENT if UNKNOWN in states else COMPARABLE
    warnings = []
    ra, rb = _get(baseline, "run", "train_run_id"), _get(candidate, "run", "train_run_id")
    if ra is not None and ra == rb:
        warnings.append(f"both entries name the same training run {ra}")
    sha_a, sha_b = _get(baseline, "artifact", "sha256"), _get(candidate, "artifact", "sha256")
    if sha_a is not None and sha_a == sha_b:
        warnings.append("both entries have the same cleaned splat")
    return {"verdict": verdict, "checks": checks, "warnings": warnings}


# --- comparison -----------------------------------------------------------------------------


def _setting_differences(a: dict | None, b: dict | None) -> list[dict]:
    if not isinstance(a, dict) or not isinstance(b, dict):
        return []
    keys = sorted(set(a) | set(b))
    return [{"key": k, "baseline": a.get(k), "candidate": b.get(k)} for k in keys if a.get(k) != b.get(k)]


def compare(baseline: dict, candidate: dict, settings: BenchmarkSettings | None = None) -> dict:
    """The machine-readable comparison of two manifest entries."""
    settings = settings or BenchmarkSettings()
    comp = check_comparability(baseline, candidate)
    comparable = comp["verdict"] == COMPARABLE
    scores = {}
    for key, kind, unit in SCORES:
        a = _get(baseline, "holdout", "scores", key)
        b = _get(candidate, "holdout", "scores", key)
        row = {"kind": kind, "unit": unit, "baseline": a, "candidate": b, "delta": None, "unavailable": None}
        if a is None or b is None:
            side = "baseline and candidate" if a is None and b is None else "baseline" if a is None else "candidate"
            row["unavailable"] = side
            row["delta_note"] = f"no {('held-out ' + key)} for the {row['unavailable']}"
        elif not comparable:
            row["delta_note"] = f"not computed: evidence is {comp['verdict']}"
        else:
            row["delta"] = round(b - a, 4)
            row["delta_note"] = None
        scores[key] = row

    t12 = {
        "criterion": f"held-out PSNR gain >= {settings.t12_min_psnr_gain_db:g} dB over the baseline "
        "(docs/tasks.md T12)",
        "min_gain_db": settings.t12_min_psnr_gain_db,
        "applied": comparable,
        "reason": None if comparable else f"not applied: evidence is {comp['verdict']}",
        "results": {},
        "not_assessed": list(T12_NOT_ASSESSED),
    }
    if comparable:
        for key in ("psnr", "psnr_color_fit"):
            delta = scores[key]["delta"]
            t12["results"][key] = {
                "kind": scores[key]["kind"],
                "gain_db": delta,
                "met": None if delta is None else delta >= settings.t12_min_psnr_gain_db,
            }

    return {
        "schema": COMPARISON_SCHEMA,
        "version": COMPARISON_VERSION,
        "baseline": _summary(baseline),
        "candidate": _summary(candidate),
        "comparability": comp,
        "scores": scores,
        "t12": t12,
        "setting_differences": _setting_differences(
            _get(baseline, "training", "settings"), _get(candidate, "training", "settings")
        ),
        "option_differences": _setting_differences(
            _options(baseline),
            _options(candidate),
        ),
        "missing": {"baseline": baseline.get("missing", []), "candidate": candidate.get("missing", [])},
        "note": "Scores are copied from each run's train.json; whether they are measured depends on those runs.",
    }


def _options(e: dict) -> dict:
    return {"preset": _get(e, "training", "preset"), "train_options": _get(e, "training", "train_options")}


def _summary(e: dict) -> dict:
    return {
        "label": e.get("label"),
        "commit_name": e.get("commit_name"),
        "run_id": _get(e, "run", "run_id"),
        "train_run_id": _get(e, "run", "train_run_id"),
        "path": e.get("path"),
    }


# --- human-readable output ------------------------------------------------------------------

NA = "unavailable"


def _fmt(value, unit: str = "", signed: bool = False) -> str:
    if value is None:
        return NA
    if isinstance(value, float):
        text = f"{value:+.3f}" if signed else f"{value:.3f}" if unit == "dB" else f"{value:.4f}"
        return f"{text} {unit}".strip()
    return str(value)


def _plain(value) -> str:
    """A setting value as recorded (no rounding), or `unavailable`."""
    return NA if value is None else json.dumps(value)


def render_markdown(c: dict) -> str:
    comp = c["comparability"]
    lines = [
        f"# Benchmark comparison: {c['baseline']['label']} -> {c['candidate']['label']}",
        "",
        f"Baseline run `{c['baseline']['run_id'] or NA}`, candidate run `{c['candidate']['run_id'] or NA}`.",
        "",
        f"**Evidence: {comp['verdict'].replace('_', ' ')}**",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for ch in comp["checks"]:
        lines.append(f"| {ch['name']} | {ch['state']} | {ch['detail']} |")
    for w in comp["warnings"]:
        lines.append(f"\nWarning: {w}")
    lines += [
        "",
        "## Held-out scores",
        "",
        "Raw and colour-fitted scores are separate numbers; neither stands in for the other.",
        "",
        "| Score | Kind | Baseline | Candidate | Candidate - baseline |",
        "|---|---|---|---|---|",
    ]
    for key, row in c["scores"].items():
        if row["delta"] is None:
            delta = f"{NA} ({row['delta_note']})"
        else:
            delta = _fmt(row["delta"], row["unit"], signed=True)
        lines.append(
            f"| {key} | {row['kind']} | {_fmt(row['baseline'], row['unit'])} | "
            f"{_fmt(row['candidate'], row['unit'])} | {delta} |"
        )
    t12 = c["t12"]
    lines += ["", "## T12 PSNR criterion", "", f"Criterion: {t12['criterion']}.", ""]
    if not t12["applied"]:
        lines.append(f"Not applied: {t12['reason'].removeprefix('not applied: ')}.")
    else:
        for key, r in t12["results"].items():
            verdict = NA if r["met"] is None else ("met" if r["met"] else "not met")
            lines.append(f"- {key} ({r['kind']}): gain {_fmt(r['gain_db'], 'dB', signed=True)}, {verdict}")
    lines.append("")
    lines.append("Not assessed by this tool (T12 also needs): " + "; ".join(t12["not_assessed"]) + ".")
    if c["option_differences"] or c["setting_differences"]:
        lines += ["", "## Training differences", "", "| Setting | Baseline | Candidate |", "|---|---|---|"]
        for d in c["option_differences"] + c["setting_differences"]:
            lines.append(f"| {d['key']} | {_plain(d['baseline'])} | {_plain(d['candidate'])} |")
    for side in ("baseline", "candidate"):
        miss = c["missing"][side]
        if miss:
            lines += ["", f"## Missing evidence: {side}", ""]
            lines += [f"- `{m['field']}`: {m['reason']}" for m in miss]
    lines += ["", c["note"], ""]
    return "\n".join(lines)


def render_entry(e: dict) -> str:
    h = e.get("holdout") or {}
    scores = h.get("scores") or {}
    cam = e.get("camera") or {}
    lines = [
        f"{e['label']}  ({e.get('path')})",
        f"  commit {e.get('commit_name') or NA}, status {e.get('status') or NA}, run {_get(e, 'run', 'run_id') or NA}"
        + (" [simulated]" if e.get("simulated") else ""),
        f"  video {(_get(e, 'capture', 'video_sha256') or NA)[:16]}",
        f"  camera {cam.get('camera_model') or NA}, solve {(cam.get('solve_sha256') or NA)[:16]}, "
        f"intrinsics {(cam.get('intrinsics_sha256') or NA)[:16]}",
        f"  training preset {_get(e, 'training', 'preset') or NA}, "
        f"options {_get(e, 'training', 'train_options') or []}, "
        f"settings {(_get(e, 'training', 'settings_sha256') or NA)[:16]}",
        f"  holdout {h.get('state')}, every {_fmt(h.get('every'))}, views {_fmt(h.get('views'))}; "
        f"psnr raw {_fmt(scores.get('psnr'), 'dB')}, colour-fitted {_fmt(scores.get('psnr_color_fit'), 'dB')}, "
        f"ssim {_fmt(scores.get('ssim'))}",
    ]
    for m in e.get("missing", []):
        lines.append(f"  missing {m['field']}: {m['reason']}")
    return "\n".join(lines)


# --- command line ---------------------------------------------------------------------------


def _parse_run(arg: str) -> tuple[str | None, Path]:
    label, sep, path = arg.partition("=")
    return (label, Path(path)) if sep and label and "/" not in label else (None, Path(arg))


def _write_json(path: Path, obj: object) -> None:
    atomic_write_bytes(Path(path), (json.dumps(obj, indent=2, sort_keys=False) + "\n").encode())


def _entries_from(args) -> tuple[dict, dict]:
    if args.manifest:
        m = load_manifest(args.manifest)
        return find_entry(m, args.baseline), find_entry(m, args.candidate)
    (la, pa), (lb, pb) = _parse_run(args.baseline), _parse_run(args.candidate)
    return build_entry(pa, la), build_entry(pb, lb)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="scripts/benchmark.py",
        description="Offline benchmark manifests and baseline/candidate comparisons (docs/benchmark.md).",
    )
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("manifest", help="build a manifest from run folders ([LABEL=]PATH)")
    m.add_argument("runs", nargs="+")
    m.add_argument("--out", type=Path, help="write the manifest here (default: print it)")
    i = sub.add_parser("inspect", help="summarise a manifest file or run folders, with missing evidence")
    i.add_argument("sources", nargs="+")
    c = sub.add_parser("compare", help="compare a baseline and a candidate (labels with --manifest, else run folders)")
    c.add_argument("baseline")
    c.add_argument("candidate")
    c.add_argument("--manifest", type=Path)
    c.add_argument("--json", type=Path, help="write the machine-readable comparison here")
    c.add_argument("--markdown", type=Path, help="write the human-readable comparison here (default: print it)")
    c.add_argument("--strict", action="store_true", help="exit 2 unless the evidence is comparable")
    args = p.parse_args(argv)

    try:
        if args.command == "manifest":
            manifest = build_manifest([_parse_run(r) for r in args.runs])
            if args.out:
                _write_json(args.out, manifest)
                for e in manifest["runs"]:
                    print(f"{e['label']}: {len(e['missing'])} missing", file=sys.stderr)
                print(f"wrote {args.out}", file=sys.stderr)
            else:
                print(json.dumps(manifest, indent=2))
            return 0
        if args.command == "inspect":
            entries = []
            for source in args.sources:
                label, path = _parse_run(source)
                if path.is_file():
                    entries += load_manifest(path)["runs"]
                else:
                    entries.append(build_entry(path, label))
            print("\n\n".join(render_entry(e) for e in entries))
            return 0
        base, cand = _entries_from(args)
        result = compare(base, cand)
        text = render_markdown(result)
        if args.json:
            _write_json(args.json, result)
        if args.markdown:
            atomic_write_bytes(args.markdown, text.encode())
        else:
            print(text)
        if args.strict and result["comparability"]["verdict"] != COMPARABLE:
            return 2
        return 0
    except (ValueError, OSError) as exc:
        print(f"benchmark: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
