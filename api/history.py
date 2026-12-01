"""Reading a place's history (spec `.kiro/specs/place-history`): `git log` and `git show` for a room.

`change_summary` turns one Diff_Report into a Change_Summary, `place_log` lists a place newest
first with the diff to each commit's predecessor, and `commit_card` condenses one commit's
report. The `format_*` functions print them git-style for the terminal; the MCP server
(`api.mcp`) sends the same text and dicts to an Agent, so both always say the same thing.

Read-only: every file is read through `api.store`, nothing is written, no job is queued and
neither `infra` nor `modal` is imported. Report fields are read defensively; a missing or
wrongly typed field becomes None (Requirement 1.6), never an exception.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from api import store
from api.common import ApiError, NotFound
from pipeline.paths import COMMIT_NAME, NAME_JOIN, STEPS

RANGE_SEP = ".."  # `revenant show older..newer`, as in `git diff a..b`
KINDS = ("removed", "added", "appearance")  # appearance: same shape, new colour (T16, 2026-12-01)
BAR_WIDTH = 30  # characters of the largest region's stat bar (git diff --stat uses up to ~50)
WEB_APP = "http://127.0.0.1:8780"  # `revenant serve` default (pipeline/cli.py)

# ANSI colours, git's: yellow commit names, red deletions, green insertions, dim notes.
_SGR = {"commit": "33", "removed": "31", "added": "32", "appearance": "33", "dim": "2", "bold": "1"}
_BAR = {"removed": "-", "added": "+", "appearance": "~"}  # stat bar character per region kind
_LABEL = {"appearance": "colour"}  # a short kind name keeps the stat columns at 7 characters

# What a repeat capture (`revenant diff --repeat-before`, pipeline/diff.py repeat_conflicts) can
# and cannot vouch for. Shown with every repeat-checked diff; reports without `repeat_before` get none.
REPEAT_LIMITS = (
    "The repeat only vetoes removed or added candidates it saw evidence against; points it never "
    "observed, or saw only behind something, keep the two-capture verdict.",
    "It cannot find a change the two-capture diff missed, and changed-appearance (amber) regions "
    "are not checked against it.",
    "The report does not record which remaining regions the repeat covered, so a kept region is not confirmed by it.",
)

Paint = Callable[[str, str], str]


def _paint(color: bool) -> Paint:
    if not color:
        return lambda _style, text: text
    return lambda style, text: f"\x1b[{_SGR[style]}m{text}\x1b[0m"


# --- defensive readers ---------------------------------------------------------------------------


def _num(v: object) -> float | int | None:
    """`v` when it is a finite int or float (not a bool), else None."""
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    return v if math.isfinite(v) else None


def _count(v: object) -> int | None:
    n = _num(v)
    return int(n) if n is not None else None


def _dict(v: object) -> dict:
    return v if isinstance(v, dict) else {}


def _str(v: object) -> str | None:
    return v if isinstance(v, str) else None


def _vector(v: object, digits: int = 2) -> list[float] | None:
    if not isinstance(v, list | tuple) or len(v) != 3:
        return None
    nums = [n for n in (_num(x) for x in v) if n is not None]
    return [round(float(x), digits) for x in nums] if len(nums) == 3 else None


def _box(lo: object, hi: object) -> tuple[list[float] | None, list[float] | None]:
    """(box_min, box_max) rounded to 3 decimals, or (None, None) unless both are 3-vectors with
    min <= max on every axis."""
    a, b = _vector(lo, 3), _vector(hi, 3)
    if a is None or b is None or any(x > y for x, y in zip(a, b, strict=True)):
        return None, None
    return a, b


def _regions(raw: object) -> list[dict]:
    """Regions of a known kind, largest first (ties keep report order), numbered from 1."""
    found = []
    for i, r in enumerate(raw if isinstance(raw, list) else []):
        if not isinstance(r, dict) or r.get("kind") not in KINDS:
            continue
        found.append((i, r))
    found.sort(key=lambda item: (-(_count(item[1].get("gaussians")) or 0), item[0]))
    out = []
    for n, (_, r) in enumerate(found, 1):
        box_min, box_max = _box(r.get("box_min"), r.get("box_max"))
        out.append(
            {
                "n": n,
                "kind": r["kind"],
                "gaussians": _count(r.get("gaussians")),
                "size": _vector(r.get("size")),
                "centre": _vector(r.get("centre")),
                "box_min": box_min,
                "box_max": box_max,
            }
        )
    return out


# --- Change_Summary ------------------------------------------------------------------------------


def change_summary(report: object) -> dict:
    """The Change_Summary of one Diff_Report (Requirement 1). Pure; never raises."""
    r = _dict(report)
    raw_counts = _dict(r.get("counts"))
    raw_rc = _dict(raw_counts.get("region_counts"))
    counts = {
        "added": _num(raw_counts.get("added")),
        "removed": _num(raw_counts.get("removed")),
        "appearance": _num(raw_counts.get("appearance")),
        "unfilmed": _num(raw_counts.get("unfilmed")),
        "same_share": _num(raw_counts.get("same_share")),
        "region_counts": {k: _num(raw_rc.get(k)) for k in KINDS},
    }
    reg = _dict(r.get("registration"))
    alignment = {
        "newer_frames_placed": _count(_dict(reg.get("placed")).get("kept")),
        "older_fit_error": _num(reg.get("rms_older_share")),
        "newer_fit_error": _num(reg.get("rms_newer_share")),
        "scale": _num(reg.get("scale")),
        "inlier_share": _num(reg.get("inlier_share")),
    }
    status = _str(r.get("status"))
    shown = status == "diff"
    views = r.get("views")
    box_min, box_max = _box(raw_counts.get("box_min"), raw_counts.get("box_max"))
    summary = {
        "older": _str(r.get("older")),
        "newer": _str(r.get("newer")),
        "status": status,
        "reason": None if shown else _str(r.get("reason")),
        "counts": counts,
        "alignment": alignment,
        "regions": _regions(raw_counts.get("regions")) if shown else [],
        "filmed_box": {"min": box_min, "max": box_max} if box_min is not None else None,
        "views": [v for v in views if isinstance(v, str)] if isinstance(views, list) else [],
        "seconds": _num(r.get("seconds")),
        "older_run": _str(r.get("older_run")),
        "repeat": repeat_provenance(r),
    }
    summary["headline"] = headline(summary)
    return attach_cautions(summary)


def repeat_provenance(report: object) -> dict | None:
    """The repeat capture a diff was checked against, or None for a two-capture diff (and for
    reports written before repeat checks): {"commit", "run_id", "reg_id", "rejected": {"removed",
    "added"} candidate Gaussians it contradicted (null when not recorded), "limitations"}. Pure."""
    r = _dict(report)
    if r.get("repeat_before") is None:
        return None
    rb = _dict(r.get("repeat_before"))
    raw = _dict(r.get("counts")).get("repeat_rejected")
    rejected = None
    if isinstance(raw, dict):
        rejected = {"removed": _count(raw.get("removed")), "added": _count(raw.get("added"))}
    return {
        "commit": _str(rb.get("commit")),
        "run_id": _str(rb.get("run_id")),
        "reg_id": _str(rb.get("reg_id")),
        "rejected": rejected,
        "limitations": list(REPEAT_LIMITS),
    }


def repeat_lines(s: dict) -> list[str]:
    """Text lines on a summary's repeat capture; [] for a two-capture diff."""
    rp = s.get("repeat")
    if not rp:
        return []
    line = f"Checked against repeat capture {rp['commit'] or '?'} (run {rp['run_id'] or '?'})"
    rej = rp["rejected"]
    if rej is not None:
        line += (
            f": it contradicted {_fmt(rej['removed'])} removed and {_fmt(rej['added'])} added candidate splats, "
            "which were dropped"
        )
    elif s["status"] == "diff":
        line += ": the report does not record how many candidates it contradicted"
    return ["", line + ".", "Repeat limits:", *(f"    {note}" for note in rp["limitations"])]


# --- caution hints -------------------------------------------------------------------------------


@dataclass(frozen=True)
class CautionHints:
    """When `attach_cautions` adds a hint. Every value is a heuristic proposed on 2026-11-29 and
    NOT measured against labelled changes: no run has checked how often a hinted region is really
    wrong. They decide only whether a hint is printed, never what the diff found."""

    few_gaussians: int = 2000  # 2x DiffSettings.min_cluster (1,000): such a region barely passed the cluster filter
    small_share: float = 0.5  # fewer Gaussians than this share of the largest other region
    overlap_share: float = 0.1  # an added and a removed box sharing this share of the smaller one's volume
    edge_share: float = 0.05  # of the filmed box's longest side; about half of DiffSettings.box_pad (0.1)
    low_same_share: float = 0.6  # steering/shift-handoff.md: unchanged share under 60 %
    high_fit_error: float = 0.03  # steering/shift-handoff.md: fit error over 3 %


CAUTION_HINTS = CautionHints()
CAUTION_HEADER = "Caution hints (rules of thumb from the numbers above, not measured against labelled changes):"
CAUTION_NONE = (
    "Caution hints: none fired (rules of thumb only; a region can still be a false positive, check the sheets)."
)
_AXES = "xyz"


def box_overlap(
    a_min: Sequence[float], a_max: Sequence[float], b_min: Sequence[float], b_max: Sequence[float]
) -> float:
    """The volume two axis-aligned boxes share, as a share (0..1) of the smaller box's volume.
    Symmetric in the two boxes; 0 when they are apart or either has no volume. Pure."""
    inter = vol_a = vol_b = 1.0
    for i in range(3):
        inter *= max(0.0, min(a_max[i], b_max[i]) - max(a_min[i], b_min[i]))
        vol_a *= max(0.0, a_max[i] - a_min[i])
        vol_b *= max(0.0, b_max[i] - b_min[i])
    smaller = min(vol_a, vol_b)
    if not (smaller > 0 and math.isfinite(smaller) and math.isfinite(inter)):
        return 0.0
    return min(1.0, inter / smaller)


def _edge_sides(g: dict, box: dict, share: float) -> list[str]:
    """The faces of the filmed box ("-x", "+z", ...) that region `g`'s box comes within `share`
    of the filmed box's longest side of, or crosses."""
    lo, hi = box["min"], box["max"]
    margin = share * max(b - a for a, b in zip(lo, hi, strict=True))
    sides = []
    for i, axis in enumerate(_AXES):
        if g["box_min"][i] - lo[i] < margin:
            sides.append(f"-{axis}")
        if hi[i] - g["box_max"][i] < margin:
            sides.append(f"+{axis}")
    return sides


def caution_notes(s: dict, hints: CautionHints = CAUTION_HINTS) -> tuple[list[str], dict[int, list[str]]]:
    """(overall notes, {region n: notes}) for a Change_Summary, from its own numbers only. Each
    note is a plain-language hint worded with "may": a reason to look twice, never a finding.
    Empty unless the status is `diff`. Pure and deterministic."""
    if s.get("status") != "diff":
        return [], {}
    regions = [g for g in s.get("regions") or [] if isinstance(g, dict) and isinstance(g.get("n"), int)]
    per: dict[int, list[str]] = {g["n"]: [] for g in regions}

    for g in regions:
        n = g.get("gaussians")
        if n is None:
            continue
        reasons = []
        if n < hints.few_gaussians:
            reasons.append(f"fewer than {hints.few_gaussians:,}")
        others = [o for o in regions if o is not g and o.get("gaussians") is not None]
        if others:
            top = max(others, key=lambda o: (o["gaussians"], -o["n"]))
            if n < hints.small_share * top["gaussians"]:
                reasons.append(f"under {hints.small_share:.0%} of region {top['n']}'s {top['gaussians']:,}")
        if reasons:
            per[g["n"]].append(
                f"Region {g['n']} may be noise or a fragment: it holds only {n:,} Gaussians ({', '.join(reasons)})."
            )

    boxed = [g for g in regions if g.get("box_min") is not None and g.get("box_max") is not None]
    for a in (g for g in boxed if g["kind"] == "added"):
        for r in (g for g in boxed if g["kind"] == "removed"):
            share = box_overlap(a["box_min"], a["box_max"], r["box_min"], r["box_max"])
            if share < hints.overlap_share:
                continue
            pct = f"{share:.0%} of the smaller box"
            per[a["n"]].append(
                f"Region {a['n']} (added) may be region {r['n']} moved rather than something new: "
                f"their boxes overlap by {pct}."
            )
            per[r["n"]].append(
                f"Region {r['n']} (removed) may have moved rather than gone: its box overlaps added "
                f"region {a['n']} by {pct}."
            )

    box = s.get("filmed_box")
    if isinstance(box, dict) and box.get("min") is not None and box.get("max") is not None:
        for g in boxed:
            sides = _edge_sides(g, box, hints.edge_share)
            if sides:
                per[g["n"]].append(
                    f"Region {g['n']} may be an edge effect: its box reaches the outer {hints.edge_share:.0%} of "
                    f"the filmed box ({', '.join(sides)} side), where few camera-solve points lie."
                )

    overall = []
    same = _dict(s.get("counts")).get("same_share")
    if same is not None and same < hints.low_same_share:
        overall.append(
            f"Only {100 * same:.1f} % of the judged surface is unchanged (under {hints.low_same_share:.0%}): "
            "the two videos may not line up well, so every region may be less certain; a re-film may help."
        )
    alignment = _dict(s.get("alignment"))
    for which in ("older", "newer"):
        err = alignment.get(f"{which}_fit_error")
        if err is not None and err > hints.high_fit_error:
            overall.append(
                f"The {which} fit error is {100 * err:.1f} % (over {hints.high_fit_error:.0%}): the alignment may "
                "be slightly off, which can show up as an added region next to a removed one."
            )
    return overall, {n: notes for n, notes in per.items() if notes}


def attach_cautions(s: dict, hints: CautionHints = CAUTION_HINTS) -> dict:
    """A copy of the Change_Summary `s` with `cautions` (the overall notes) and, on each Region,
    `cautions` (that Region's notes; [] when none). `s` itself is not changed. Pure."""
    overall, per = caution_notes(s, hints)
    out = dict(s)
    out["regions"] = [{**g, "cautions": per.get(g.get("n"), [])} for g in s.get("regions") or []]
    out["cautions"] = overall
    return out


def _caution_lines(s: dict) -> list[str]:
    notes = list(s.get("cautions") or [])
    for g in s.get("regions") or []:
        notes += g.get("cautions") or []
    if not notes:
        return ["", CAUTION_NONE]
    return ["", CAUTION_HEADER, *(f"    {note}" for note in notes)]


def region_views(root: Path, summary: dict) -> dict[str, list[dict]]:
    """Where each Region's centre falls in each check sheet: {sheet: [{"n", "kind", "x", "y"}]},
    x and y as fractions of one sheet tile (0 at the left / top). Sets each Region's `in_views`.

    The sheets are rendered from the older commit's own cameras (infra/modal/app.py
    `render_views`), in the frame the Regions are measured in, so a pinhole projection of the
    centre lands on the region. "In view" is not "visible": something nearer the camera can hide
    it. Empty, with `in_views` left out, when the older commit's camera solve is missing or comes
    from another run than the diff's (its cameras would not match the sheets)."""
    older, views, regions = summary.get("older"), summary.get("views") or [], summary.get("regions") or []
    if not older or not views or not regions:
        return {}
    try:
        run_id = store.commit_summary(root, older).get("run_id")
        if summary.get("older_run") and run_id != summary["older_run"]:
            return {}
        from pipeline.scene import read_scene  # numpy only; read here so plain summaries stay cheap

        scene = read_scene(Path(root) / older / "scene")
    except (OSError, ValueError, ApiError):
        return {}
    index = {name.rsplit(".", 1)[0]: i for i, name in enumerate(scene.names)}
    marks: dict[str, list[dict]] = {}
    for g in regions:
        g["in_views"] = []
    for view in views:
        i = index.get(view.rsplit(".", 1)[0])
        if i is None:
            continue
        w2c, k = scene.world_to_cam[i], scene.K[i]
        width, height = float(scene.sizes[i][0]), float(scene.sizes[i][1])
        for g in regions:
            if g["centre"] is None:
                continue
            x_cam = w2c[:3, :3] @ g["centre"] + w2c[:3, 3]
            if x_cam[2] <= 0:
                continue  # behind the camera
            u, v = (k @ x_cam)[:2] / x_cam[2]
            x, y = u / width, v / height
            if 0 <= x < 1 and 0 <= y < 1:
                marks.setdefault(view, []).append({"n": g["n"], "kind": g["kind"], "x": float(x), "y": float(y)})
                g["in_views"].append(view)
    return marks


def _region_total(s: dict, kind: str) -> int | None:
    if s["regions"]:
        return sum(1 for g in s["regions"] if g["kind"] == kind)
    n = s["counts"]["region_counts"].get(kind)
    return int(n) if n is not None else None


def _plural(n: int | None, word: str) -> str:
    if n is None:
        return f"? {word}s"
    return f"{n:,} {word}" if n == 1 else f"{n:,} {word}s"


def headline(s: dict, paint: Paint | None = None) -> str:
    """One sentence: removed and added region counts, unfilmed splats, unchanged share. "Removed"
    names only removed Regions; unfilmed splats are never called removed (Requirement 1.4)."""
    p = paint or _paint(False)
    if s["status"] != "diff":
        reason = s["reason"] or "the reason was not recorded"
        return f"No diff shown: {reason}. Both commits are kept."
    parts = [
        p("removed", _plural(_region_total(s, "removed"), "removed region"))
        + ", "
        + p("added", _plural(_region_total(s, "added"), "added region"))
    ]
    changed = _region_total(s, "appearance")
    if changed:  # reports from before the colour check have none; their headline is unchanged
        parts[0] += ", " + p("appearance", f"{_plural(changed, 'region')} of changed appearance")
    unfilmed, same = s["counts"]["unfilmed"], s["counts"]["same_share"]
    if unfilmed is not None:
        parts.append(p("dim", f"{int(unfilmed):,} older splats unfilmed by the newer video"))
    if same is not None:
        parts.append(f"{100 * same:.1f} % of the judged surface unchanged")
    return "; ".join(parts) + "."


# --- Place_Log, commit card, ranges --------------------------------------------------------------


def place_log(root: Path, place: str) -> dict:
    """The Place_Log of `place`, newest commit first (Requirement 2). Each commit after the base
    carries `diff`, the Change_Summary against the commit just before it, when that diff exists.

    BadRequest for a bad name; NotFound for a missing or damaged manifest (from `api.store`)."""
    detail = store.read_place(root, place)
    pairs = {(d["older"], d["newer"]) for d in detail["diffs"]}
    entries = []
    previous = None
    for i, c in enumerate(detail["commits"]):
        diff = None
        if previous is not None and (previous, c["name"]) in pairs:
            try:
                diff = change_summary(store.diff_report(root, previous, c["name"]))
                diff["older"], diff["newer"] = previous, c["name"]  # a report may omit its names
            except NotFound:  # removed between the two reads
                diff = None
        entries.append(
            {
                "name": c["name"],
                "status": c["status"],
                "gaussians": c.get("cleaned_gaussians"),
                "started_at": c.get("started_at"),
                "video_name": c.get("video_name"),
                "base": i == 0,
                "diff": diff,
            }
        )
        previous = c["name"]
    entries.reverse()
    return {"place": detail["place"], "base": detail["base"], "created_at": detail["created_at"], "commits": entries}


def latest_pair(root: Path, place: str) -> tuple[str, str] | None:
    """(older, newer) of the newest consecutive pair of `place` that has a Diff_Report, or None."""
    for entry in place_log(root, place)["commits"]:
        if entry["diff"] is not None:
            return entry["diff"]["older"], entry["name"]
    return None


def commit_card(root: Path, commit: str) -> dict:
    """One commit's report condensed: status, video, frames, cameras, splat and step seconds.

    BadRequest for a bad name; NotFound when the commit has no report."""
    r = store.commit_report(root, commit)
    steps = _dict(r.get("steps"))
    failure = _dict(r.get("failure"))
    return {
        "name": commit,
        "place": store.place_of(root, commit),
        "status": _str(r.get("status")) or "pending",
        "simulated": r.get("simulated") if isinstance(r.get("simulated"), bool) else None,
        "failure": {"stage": _str(failure.get("stage")), "description": _str(failure.get("description"))}
        if failure
        else None,
        "run_id": _str(r.get("run_id")),
        "started_at": _str(r.get("started_at")),
        "finished_at": _str(r.get("finished_at")),
        "video_name": _str(r.get("video_name")),
        "duration_s": _num(r.get("duration_s")),
        "decoded_frames": _count(r.get("decoded_frames")),
        "selected_frames": _count(r.get("selected_frames")),
        "placed_images": _count(r.get("placed_images")),
        "kept_images": _count(r.get("kept_images")),
        "trained_gaussians": _count(r.get("trained_gaussians")),
        "cleaned_gaussians": _count(r.get("cleaned_gaussians")),
        "has_splat": bool(r.get("has_splat")),
        "steps": {
            step: {
                "seconds": _num(_dict(steps.get(step)).get("seconds")),
                "earlier_run": bool(_dict(steps.get(step)).get("from_earlier_run")),
            }
            for step in STEPS
        },
    }


def parse_range(text: object) -> tuple[str, str]:
    """`older..newer` as (older, newer); ValueError unless both are different Commit_Names
    without `__` (diff folders join two names with it)."""
    if not isinstance(text, str) or RANGE_SEP not in text:
        raise ValueError(f"expected <older>{RANGE_SEP}<newer>, got {text!r}")
    older, _, newer = text.partition(RANGE_SEP)
    for name in (older, newer):
        if COMMIT_NAME.fullmatch(name) is None or NAME_JOIN in name:
            raise ValueError(f"commit names must match {COMMIT_NAME.pattern} without {NAME_JOIN!r}, got {name!r}")
    if older == newer:
        raise ValueError(f"a range needs two different commits, got {text!r}")
    return older, newer


# --- text ----------------------------------------------------------------------------------------


def _when(stamp: object) -> str:
    text = _str(stamp)
    if not text:
        return "unknown"
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return text


def _fmt(v: object, spec: str = ",", suffix: str = "") -> str:
    n = _num(v)
    return "?" if n is None else f"{n:{spec}}{suffix}"


def _pct(v: object) -> str:
    n = _num(v)
    return "?" if n is None else f"{100 * n:.1f} %"


def format_summary(
    s: dict, *, color: bool = False, views: Sequence[Path | str] = (), web_url: str | None = None
) -> str:
    """A Change_Summary as `git diff --stat` would print it: a header, the alignment, one line per
    Region with a bar of `-` (removed) or `+` (added) scaled to the largest, and a total line."""
    p = _paint(color)
    pair = f"{s['older'] or '?'}{RANGE_SEP}{s['newer'] or '?'}"
    lines = [p("commit", f"diff {pair}")]
    if s["status"] != "diff":
        lines += [headline(s, p), "Open each commit on its own to see it in 3D."]
        lines += repeat_lines(s)
        return "\n".join(lines) + "\n"
    a = s["alignment"]
    lines.append(
        f"Aligned: {_fmt(a['newer_frames_placed'])} newer frames placed in the older frame, "
        f"fit error {_pct(a['older_fit_error'])} / {_pct(a['newer_fit_error'])}, "
        f"scale {_fmt(a['scale'], '.3f')}, {_pct(a['inlier_share'])} inliers"
    )
    lines += ["", "    " + headline(s, p), ""]
    regions = s["regions"]
    if regions:
        top = max(g["gaussians"] or 0 for g in regions) or 1
        width = max(len(f"{g['gaussians'] or 0:,}") for g in regions)
        for g in regions:
            n = g["gaussians"] or 0
            bar = _BAR.get(g["kind"], "+") * max(1, round(BAR_WIDTH * n / top))
            size = " × ".join(f"{x:.2f}" for x in g["size"]) if g["size"] else "?"
            note = f"size {size}"
            if g.get("in_views"):
                note += " · in sheets " + ", ".join(v.rsplit(".", 1)[0] for v in g["in_views"])
            pad = " " * (BAR_WIDTH - len(bar))
            label = _LABEL.get(g["kind"], g["kind"])
            lines.append(f" region {g['n']:<2} {label:<7} | {n:>{width},} {p(g['kind'], bar)}{pad}  {p('dim', note)}")
    else:
        lines.append(" no changed region passed the cluster filter")
    c = s["counts"]
    lines.append(
        f" {_plural(len(regions), 'region')} changed, "
        + p("added", f"{_fmt(c['added'])} splats added(+)")
        + ", "
        + p("removed", f"{_fmt(c['removed'])} splats removed(-)")
        + ", "
        + (p("appearance", f"{_fmt(c['appearance'])} changed appearance(~), ") if c.get("appearance") else "")
        + p("dim", f"{_fmt(c['unfilmed'])} unfilmed")
    )
    lines += repeat_lines(s)
    lines += _caution_lines(s)
    if views:
        lines += ["", f"Check sheets ({len(views)}):"] + [f"    {v}" for v in views]
    if web_url:
        lines += ["", f"3D: {web_url}  (start `revenant serve` first)"]
    return "\n".join(lines) + "\n"


def format_log(log: dict, *, color: bool = False) -> str:
    """A Place_Log as `git log` prints a branch: newest first, the diff to the predecessor indented."""
    p = _paint(color)
    commits = log["commits"]
    lines = [p("bold", f"place {log['place']}") + f" · {_plural(len(commits), 'commit')} · base {log['base'] or '-'}"]
    for c in commits:
        tag = " (base)" if c["base"] else ""
        lines += [
            "",
            p("commit", f"commit {c['name']}") + tag,
            f"Status: {c['status']} · {_fmt(c['gaussians'])} splats",
            f"Built:  {_when(c['started_at'])}",
            f"Video:  {c['video_name'] or '?'}",
        ]
        d = c["diff"]
        if d is not None:
            lines += ["", f"    {d['older']}{RANGE_SEP}{c['name']}: " + headline(d, p)]
            if d.get("repeat"):
                lines.append(
                    f"    checked against repeat capture {d['repeat']['commit'] or '?'}; "
                    "regions it did not observe keep the two-capture verdict"
                )
    return "\n".join(lines) + "\n"


def format_commit(card: dict, *, color: bool = False) -> str:
    """One commit card as `git show --stat` prints a commit header."""
    p = _paint(color)
    status = card["status"]
    if card["simulated"] is True:
        status += " (simulated: fakes stood in for real tools)"
    elif card["simulated"] is False:
        status += " (real run)"
    steps = " · ".join(
        f"{step} {_fmt(rec['seconds'], '.1f', ' s')}" + (" (earlier run)" if rec["earlier_run"] else "")
        for step, rec in card["steps"].items()
    )
    lines = [
        p("commit", f"commit {card['name']}") + (f" (place {card['place']})" if card["place"] else ""),
        f"Status: {status}",
        f"Built:  {_when(card['started_at'])} to {_when(card['finished_at'])}",
        f"Video:  {card['video_name'] or '?'} · {_fmt(card['duration_s'], '.1f', ' s')} · "
        f"{_fmt(card['decoded_frames'])} frames decoded",
        f"Frames: {_fmt(card['selected_frames'])} selected · {_fmt(card['placed_images'])} placed · "
        f"{_fmt(card['kept_images'])} kept",
        f"Splat:  {_fmt(card['trained_gaussians'])} trained · {_fmt(card['cleaned_gaussians'])} after cleanup",
        f"Steps:  {steps}",
        f"Run:    {card['run_id'] or '?'}",
    ]
    if card["failure"]:
        f = card["failure"]
        lines.append(p("removed", f"Failed: {f['stage'] or '?'}: {f['description'] or '?'}"))
    return "\n".join(lines) + "\n"


def diff_web_url(older: str, newer: str) -> str:
    """The web app's page for the diff (docs/web.md: /d/<older>/<newer>)."""
    return f"{WEB_APP}/d/{older}/{newer}"
