"""Tests for api/history.py (spec place-history, Properties 1-3 and 7). CPU only, synthetic files.

DESK is the diff report of the real desk run test2-a -> test2-b (2026-11-21), trimmed and copied
here as a fixture: the numbers are the run's, nothing is re-measured by these tests.
"""

from __future__ import annotations

import re
import string
import tempfile
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from api import history, store
from api.common import BadRequest, NotFound
from tests.test_api_store import make_commit, make_diff

DESK = {
    "older": "test2-a",
    "newer": "test2-b",
    "status": "diff",
    "reason": None,
    "seconds": 127.65,
    "registration": {
        "ok": True,
        "scale": 1.0020701795267009,
        "rms_older_share": 0.004404095749867225,
        "rms_newer_share": 0.014149318888260582,
        "inlier_share": 0.8372093023255814,
        "placed": {"kept": 114, "dropped": ["000669.jpg"]},
    },
    "counts": {
        "added": 3453,
        "removed": 12957,
        "unfilmed": 5835,
        "same_share": 0.7262815323872929,
        "region_counts": {"added": 1, "removed": 3},
        "regions": [
            {"kind": "removed", "gaussians": 4717, "centre": [1.82, 1.74, 2.0], "size": [0.994, 1.597, 1.427]},
            {"kind": "removed", "gaussians": 4329, "centre": [1.9, 0.23, 3.2], "size": [0.858, 1.624, 1.151]},
            {"kind": "added", "gaussians": 3453, "centre": [0.1, 0.2, 0.3], "size": [1.36, 1.18, 0.93]},
            {"kind": "removed", "gaussians": 3911, "centre": [0.5, 0.5, 0.5], "size": [0.92, 1.41, 0.91]},
        ],
    },
    "views": ["000087.png", "000295.png"],
}

# --- Property 1 ----------------------------------------------------------------------------------

junk = st.one_of(st.none(), st.booleans(), st.text(max_size=3), st.lists(st.integers(), max_size=2))
numbers = st.one_of(st.integers(0, 10**7), st.floats(0, 1e7, allow_nan=False))
maybe_number = st.one_of(numbers, junk, st.just(float("nan")), st.just(float("inf")))
region = st.fixed_dictionaries(
    {"kind": st.sampled_from(["removed", "added", "unfilmed", "moved"]) | junk},
    optional={
        "gaussians": maybe_number,
        "size": st.lists(numbers, min_size=3, max_size=3) | junk,
        "centre": st.lists(numbers, min_size=3, max_size=3) | junk,
    },
)
reports = st.fixed_dictionaries(
    {"status": st.just("diff")},
    optional={
        "counts": st.fixed_dictionaries(
            {},
            optional={
                "added": maybe_number,
                "removed": maybe_number,
                "unfilmed": maybe_number,
                "same_share": maybe_number,
                "region_counts": st.dictionaries(st.sampled_from(["added", "removed"]), maybe_number) | junk,
                "regions": st.lists(region | junk, max_size=8) | junk,
            },
        )
        | junk,
        "registration": st.dictionaries(st.sampled_from(["scale", "inlier_share", "placed"]), maybe_number) | junk,
        "views": st.lists(st.text(max_size=8) | junk, max_size=3) | junk,
    },
)


def _finite_number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


@given(reports)
def test_property_1_summary_repeats_counts_and_never_invents_removals(report: dict) -> None:
    s = history.change_summary(report)
    raw = report.get("counts") if isinstance(report.get("counts"), dict) else {}
    for key in ("added", "removed", "unfilmed", "same_share"):
        want = raw.get(key) if _finite_number(raw.get(key)) else None
        assert s["counts"][key] == want
    raw_regions = raw.get("regions") if isinstance(raw.get("regions"), list) else []
    valid = [r for r in raw_regions if isinstance(r, dict) and r.get("kind") in ("removed", "added")]
    assert [g["n"] for g in s["regions"]] == list(range(1, len(valid) + 1))
    sizes = [g["gaussians"] or 0 for g in s["regions"]]
    assert sizes == sorted(sizes, reverse=True)
    assert sorted(g["kind"] for g in s["regions"]) == sorted(r["kind"] for r in valid)
    removed = sum(1 for r in valid if r["kind"] == "removed")
    if valid:
        assert f"{removed:,} removed region" in s["headline"]
    text = history.format_summary(s)
    assert sum(1 for line in text.splitlines() if line.startswith(" region") and " removed |" in line) == removed
    assert "unfilmed" not in " ".join(line for line in text.splitlines() if "removed |" in line)


json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=5),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=8), inner, max_size=4),
    max_leaves=12,
)


@given(json_values)
def test_property_1_any_json_never_raises(value: object) -> None:
    s = history.change_summary(value)
    assert isinstance(s["headline"], str)
    history.format_summary(s, color=True)


def test_desk_summary_and_stat() -> None:
    s = history.change_summary(DESK)
    assert s["headline"] == (
        "3 removed regions, 1 added region; 5,835 older splats unfilmed by the newer video; "
        "72.6 % of the judged surface unchanged."
    )
    assert [(g["n"], g["kind"], g["gaussians"]) for g in s["regions"]] == [
        (1, "removed", 4717),
        (2, "removed", 4329),
        (3, "removed", 3911),
        (4, "added", 3453),
    ]
    assert s["regions"][0]["size"] == [0.99, 1.6, 1.43]
    assert s["alignment"]["newer_frames_placed"] == 114
    text = history.format_summary(s, views=["a.png"], web_url=history.diff_web_url("test2-a", "test2-b"))
    assert "\x1b" not in text
    assert " region 1  removed | 4,717 " + "-" * history.BAR_WIDTH in text
    assert " region 4  added   | 3,453 +" in text
    assert "4 regions changed, 3,453 splats added(+), 12,957 splats removed(-), 5,835 unfilmed" in text
    assert "fit error 0.4 % / 1.4 %, scale 1.002, 83.7 % inliers" in text
    assert "http://127.0.0.1:8780/d/test2-a/test2-b" in text
    coloured = history.format_summary(s, color=True)
    assert "\x1b[31m" in coloured and "\x1b[32m" in coloured


def test_changed_appearance_regions_are_summarised() -> None:
    report = {**DESK, "counts": {**DESK["counts"], "appearance": 2100}}
    report["counts"]["region_counts"] = {"added": 1, "removed": 3, "appearance": 1}
    report["counts"]["regions"] = [
        *DESK["counts"]["regions"],
        {"kind": "appearance", "gaussians": 2100, "centre": [0, 0, 0], "size": [0.5, 0.5, 0.1]},
    ]
    s = history.change_summary(report)
    assert s["counts"]["appearance"] == 2100 and s["counts"]["region_counts"]["appearance"] == 1
    assert s["headline"].startswith("3 removed regions, 1 added region, 1 region of changed appearance;")
    assert [g["kind"] for g in s["regions"]][-1] == "appearance"
    text = history.format_summary(s)
    assert " region 5  colour  | 2,100 ~" in text
    assert "2,100 changed appearance(~)" in text
    # a report from before the colour check reads as before
    old = history.change_summary(DESK)
    assert old["counts"]["appearance"] is None and "appearance" not in old["headline"]
    assert "appearance" not in history.format_summary(old)


def test_no_diff_keeps_both_commits_and_lists_no_region() -> None:
    s = history.change_summary({**DESK, "status": "no_diff", "reason": "too few shared points (12)"})
    assert s["regions"] == []
    assert s["headline"] == "No diff shown: too few shared points (12). Both commits are kept."
    assert "region 1" not in history.format_summary(s)
    assert history.change_summary({"status": "no_diff"})["headline"].startswith("No diff shown: the reason")


# --- Property 2 ----------------------------------------------------------------------------------

names = st.lists(st.text(string.ascii_lowercase, min_size=1, max_size=4), min_size=1, max_size=6, unique=True)


@given(names, st.data())
def test_property_2_log_is_newest_first_with_neighbour_diffs(commits: list[str], data: st.DataObject) -> None:
    neighbours = list(zip(commits, commits[1:], strict=False))
    diffed = data.draw(st.lists(st.sampled_from(neighbours), unique=True) if neighbours else st.just([]))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for c in commits:
            make_commit(root, c)
        store.create_place(root, "desk", commits)
        for older, newer in diffed:
            make_diff(root, older, newer)
        if len(commits) >= 3:  # a diff that skips a commit must not show up in the log
            make_diff(root, commits[0], commits[2])
        log = history.place_log(root, "desk")
    assert [c["name"] for c in log["commits"]] == commits[::-1]
    assert [c["base"] for c in log["commits"]] == [c == commits[0] for c in commits[::-1]]
    for i, c in enumerate(commits):
        entry = log["commits"][len(commits) - 1 - i]
        if i > 0 and (commits[i - 1], c) in diffed:
            assert (entry["diff"]["older"], entry["diff"]["newer"]) == (commits[i - 1], c)
        else:
            assert entry["diff"] is None
    text = history.format_log(log)
    assert text.index(f"commit {commits[-1]}") <= text.index(f"commit {commits[0]}")


def test_log_errors_and_latest_pair(tmp_path: Path) -> None:
    with pytest.raises(NotFound):
        history.place_log(tmp_path, "nowhere")
    with pytest.raises(BadRequest):
        history.place_log(tmp_path, "../etc")
    for c in ("a", "b", "c"):
        make_commit(tmp_path, c)
    store.create_place(tmp_path, "desk", ["a", "b", "c"])
    assert history.latest_pair(tmp_path, "desk") is None
    make_diff(tmp_path, "a", "b")
    assert history.latest_pair(tmp_path, "desk") == ("a", "b")
    make_diff(tmp_path, "b", "c", status="no_diff", reason="weak alignment")
    assert history.latest_pair(tmp_path, "desk") == ("b", "c")
    log = history.place_log(tmp_path, "desk")
    assert log["commits"][0]["diff"]["headline"].startswith("No diff shown: weak alignment")


# --- Property 3 ----------------------------------------------------------------------------------

any_name = st.one_of(
    st.from_regex(r"[a-z0-9][a-z0-9_-]{0,10}", fullmatch=True),
    st.text(max_size=6),
)


@given(any_name, any_name)
def test_property_3_ranges_parse_exactly(a: str, b: str) -> None:
    ok = all(store.COMMIT_NAME.fullmatch(n) and "__" not in n for n in (a, b)) and a != b
    if ok:
        assert history.parse_range(f"{a}..{b}") == (a, b)
    else:
        with pytest.raises(ValueError):
            history.parse_range(f"{a}..{b}")


@pytest.mark.parametrize("text", ["test2-a", "", "..", "a..", "..b", "a...b", "a..b..c", None, 3])
def test_bad_ranges(text: object) -> None:
    with pytest.raises(ValueError):
        history.parse_range(text)


# --- commit card ---------------------------------------------------------------------------------


def test_commit_card_and_text(tmp_path: Path) -> None:
    steps = {"frames": {"seconds": 14.3}, "train": {"seconds": 316.2}, "clean": "junk"}
    make_commit(tmp_path, "test2-a", simulated=False, kept_images=133, trained_gaussians=10**6, steps=steps)
    card = history.commit_card(tmp_path, "test2-a")
    assert card["status"] == "completed" and card["simulated"] is False
    assert card["steps"]["train"] == {"seconds": 316.2, "earlier_run": False}
    assert card["steps"]["clean"]["seconds"] is None
    text = history.format_commit(card)
    assert "Status: completed (real run)" in text
    assert "Splat:  1,000,000 trained · 864 after cleanup" in text
    assert "train 316.2 s" in text
    make_commit(tmp_path, "fake", simulated=True, status="failed", failure={"stage": "cameras", "description": "x"})
    text = history.format_commit(history.commit_card(tmp_path, "fake"))
    assert "simulated: fakes stood in" in text and "Failed: cameras: x" in text
    with pytest.raises(NotFound):
        history.commit_card(tmp_path, "missing")


# --- regions in the check sheets -----------------------------------------------------------------


def test_region_views_project_centres_into_the_sheets(tmp_path: Path) -> None:
    from pipeline.colmap_io import write_model
    from tests.fakes import synthetic_model

    make_commit(tmp_path, "a")
    make_commit(tmp_path, "b")
    # PINHOLE, f = 0.8 * 400 = 320, centre (200, 100); camera 1 at the origin, camera 2 moved by tvec x -0.05
    write_model(
        tmp_path / "a" / "scene" / "sparse" / "0", synthetic_model(["000001.jpg", "000002.jpg"], 400, 200, model_id=1)
    )
    report = {
        "older": "a",
        "newer": "b",
        "status": "diff",
        "older_run": "20261121-083315-a0a434",
        "counts": {
            "regions": [
                {"kind": "removed", "gaussians": 9, "centre": [0, 0, 5]},
                {"kind": "added", "gaussians": 5, "centre": [0, 0, -5]},  # behind every camera
                {"kind": "removed", "gaussians": 1, "centre": [100, 0, 1]},  # far outside the frame
            ]
        },
        "views": ["000001.png", "000002.png", "000009.png"],  # 000009 has no camera
    }
    s = history.change_summary(report)
    marks = history.region_views(tmp_path, s)
    assert marks["000001.png"] == [{"n": 1, "kind": "removed", "x": 0.5, "y": 0.5}]
    assert marks["000002.png"][0]["x"] == pytest.approx(0.5 + 320 * -0.05 / 5 / 400)
    assert set(marks) == {"000001.png", "000002.png"}
    assert [g["in_views"] for g in s["regions"]] == [["000001.png", "000002.png"], [], []]
    assert "in sheets 000001, 000002" in history.format_summary(s)

    other_run = history.change_summary({**report, "older_run": "20200101-000000-000000"})
    assert history.region_views(tmp_path, other_run) == {}
    assert "in_views" not in other_run["regions"][0]
    no_solve = history.change_summary({**report, "older": "b"})
    assert history.region_views(tmp_path, no_solve) == {}


# --- caution hints (Property 7) ------------------------------------------------------------------
# Synthetic boxes and counts: these tests check that the rules fire as written, not that a hinted
# region is really wrong (the thresholds are unmeasured heuristics).


def _region(kind: str, n: int, lo: list[float], hi: list[float]) -> dict:
    return {"kind": kind, "gaussians": n, "box_min": lo, "box_max": hi}


HINTED = {
    "older": "a",
    "newer": "b",
    "status": "diff",
    "registration": {"rms_older_share": 0.01, "rms_newer_share": 0.045},
    "counts": {
        "same_share": 0.55,
        "box_min": [0, 0, 0],
        "box_max": [10, 10, 10],
        "regions": [
            _region("removed", 9000, [4, 4, 4], [6, 6, 6]),
            _region("added", 8000, [5, 5, 5], [7, 7, 7]),  # shares 1/8 of either box with the removed one
            _region("removed", 1500, [0.2, 3, 3], [1, 4, 4]),  # small, and at the -x face
        ],
    },
}


def test_caution_notes_fire_as_written() -> None:
    s = history.change_summary(HINTED)
    big, added, small = s["regions"]
    assert big["cautions"] == [
        "Region 1 (removed) may have moved rather than gone: its box overlaps added region 2 by 12% of the smaller box."
    ]
    assert added["cautions"] == [
        "Region 2 (added) may be region 1 moved rather than something new: their boxes overlap by 12% of the "
        "smaller box."
    ]
    assert small["cautions"][0] == (
        "Region 3 may be noise or a fragment: it holds only 1,500 Gaussians (fewer than 2,000, under 50% of "
        "region 1's 9,000)."
    )
    assert small["cautions"][1].startswith("Region 3 may be an edge effect") and "(-x side)" in small["cautions"][1]
    assert len(small["cautions"]) == 2
    assert s["cautions"][0].startswith("Only 55.0 % of the judged surface is unchanged (under 60%)")
    assert s["cautions"][1].startswith("The newer fit error is 4.5 % (over 3%)")
    assert len(s["cautions"]) == 2  # the older fit error (1 %) is under the threshold
    text = history.format_summary(s)
    assert history.CAUTION_HEADER in text
    assert text.index(" 3 regions changed") < text.index(history.CAUTION_HEADER)
    assert "\n    Region 2 (added) may be region 1 moved" in text


def test_desk_numbers_fire_no_hint() -> None:
    """The desk run's region boxes and filmed box, copied from its diff.json (2026-11-21; not
    re-measured), trip no rule. Region 4, the moved face-wash box, is not caught by these
    heuristics, and the text says a region can still be wrong."""
    boxes = [
        ([1.322, 0.942, 1.285], [2.316, 2.539, 2.712]),
        ([1.474, -0.579, 2.626], [2.332, 1.045, 3.778]),
        ([-0.87, -0.21, 2.165], [0.49, 0.973, 3.096]),  # region 4 (added), listed third in the report
        ([-2.522, -0.709, 2.076], [-1.605, 0.696, 2.983]),
    ]
    pairs = zip(DESK["counts"]["regions"], boxes, strict=True)
    regions = [{**r, "box_min": lo, "box_max": hi} for r, (lo, hi) in pairs]
    filmed = {"box_min": [-3.049, -1.579, 0.934], "box_max": [3.237, 4.039, 5.362]}
    counts = {**DESK["counts"], "regions": regions, **filmed}
    s = history.change_summary({**DESK, "counts": counts})
    assert s["filmed_box"] == {"min": [-3.049, -1.579, 0.934], "max": [3.237, 4.039, 5.362]}
    assert s["regions"][3]["box_min"] == [-0.87, -0.21, 2.165]
    assert s["cautions"] == [] and all(g["cautions"] == [] for g in s["regions"])
    assert history.CAUTION_NONE in history.format_summary(s)
    assert "false positive" in history.CAUTION_NONE


def test_no_diff_and_custom_thresholds() -> None:
    s = history.change_summary({**HINTED, "status": "no_diff", "reason": "weak"})
    assert s["cautions"] == [] and s["regions"] == []
    assert "Caution" not in history.format_summary(s)
    quiet = history.CautionHints(
        few_gaussians=0, small_share=0, overlap_share=1.01, edge_share=0, low_same_share=0, high_fit_error=1
    )
    plain = history.change_summary(HINTED)
    again = history.attach_cautions(plain, quiet)
    assert again["cautions"] == [] and all(g["cautions"] == [] for g in again["regions"])
    assert plain["regions"][0]["cautions"]  # the input summary is untouched
    with pytest.raises(AttributeError):
        history.CAUTION_HINTS.few_gaussians = 1  # type: ignore[misc]


def test_boxes_are_read_defensively() -> None:
    report = {
        "status": "diff",
        "counts": {
            "box_min": [0, 0],
            "box_max": [1, 1, 1],
            "regions": [
                {"kind": "added", "gaussians": 5000, "box_min": [2, 0, 0], "box_max": [1, 1, 1]},  # min > max
                {"kind": "removed", "gaussians": 5000, "box_min": [0, 0, "x"], "box_max": [1, 1, 1]},
            ],
        },
    }
    s = history.change_summary(report)
    assert s["filmed_box"] is None
    assert [(g["box_min"], g["box_max"]) for g in s["regions"]] == [(None, None), (None, None)]
    assert all(g["cautions"] == [] for g in s["regions"])


def _hi(lo: list[float], size: list[float]) -> list[float]:
    return [a + b for a, b in zip(lo, size, strict=True)]


corner = st.lists(st.floats(-100, 100, allow_nan=False), min_size=3, max_size=3)
extent = st.lists(st.floats(0, 50, allow_nan=False), min_size=3, max_size=3)


@given(corner, extent, corner, extent)
def test_property_7_box_overlap_is_symmetric_and_bounded(a: list, sa: list, b: list, sb: list) -> None:
    ab = history.box_overlap(a, _hi(a, sa), b, _hi(b, sb))
    assert ab == history.box_overlap(b, _hi(b, sb), a, _hi(a, sa))
    assert 0.0 <= ab <= 1.0
    if all(x > 1e-3 for x in sa):
        assert history.box_overlap(a, _hi(a, sa), a, _hi(a, sa)) == pytest.approx(1.0)


hint_regions = st.lists(
    st.builds(
        lambda kind, n, lo, size: _region(kind, n, lo, _hi(lo, size)),
        st.sampled_from(["removed", "added", "unfilmed"]),
        st.integers(0, 20_000),
        st.lists(st.floats(-5, 5, allow_nan=False), min_size=3, max_size=3),
        st.lists(st.floats(0, 4, allow_nan=False), min_size=3, max_size=3),
    ),
    max_size=7,
)
_PAIR = re.compile(r"overlaps added region (\d+)|may be region (\d+) moved")


@given(
    hint_regions,
    st.floats(0, 1, allow_nan=False) | st.none(),
    st.floats(0, 0.1, allow_nan=False) | st.none(),
    st.booleans(),
)
def test_property_7_cautions_are_deterministic_hints_about_real_regions(
    regions: list[dict], same: float | None, fit: float | None, with_box: bool
) -> None:
    counts: dict = {"regions": regions, "same_share": same}
    if with_box:
        counts |= {"box_min": [-6, -6, -6], "box_max": [6, 6, 6]}
    report = {"status": "diff", "counts": counts, "registration": {"rms_newer_share": fit}}
    s = history.change_summary(report)
    assert s == history.change_summary(report)  # deterministic
    before = {**s, "regions": [dict(g) for g in s["regions"]]}
    assert history.attach_cautions(s) == history.attach_cautions(s) == s
    assert s == before  # attach_cautions changes nothing in place
    numbers = {g["n"] for g in s["regions"]}
    notes = list(s["cautions"]) + [c for g in s["regions"] for c in g["cautions"]]
    for note in notes:
        assert " may " in note  # worded as a hint, never as a finding
        assert "measured" not in note
        assert {int(m) for m in re.findall(r"[Rr]egion (\d+)", note)} <= numbers
    for g in s["regions"]:
        assert all(c.startswith(f"Region {g['n']} ") for c in g["cautions"])
    pairs = {(g["n"], int(a or b)) for g in s["regions"] for c in g["cautions"] for a, b in _PAIR.findall(c)}
    assert pairs == {(b, a) for a, b in pairs}  # an overlap hint on a names r exactly when r's names a


# --- repeat provenance ---------------------------------------------------------------------------

REPEAT = {"commit": "test2-c", "run_id": "run-c", "reg_id": "align-1", "matrix": [], "joint_to_older": []}


def test_a_repeat_checked_diff_names_its_repeat_and_its_limits() -> None:
    counts = {**DESK["counts"], "repeat_rejected": {"removed": 1200, "added": 34}}
    s = history.change_summary({**DESK, "counts": counts, "repeat_before": REPEAT})
    assert s["repeat"] == {
        "commit": "test2-c",
        "run_id": "run-c",
        "reg_id": "align-1",
        "rejected": {"removed": 1200, "added": 34},
        "limitations": list(history.REPEAT_LIMITS),
    }
    assert s["headline"] == history.change_summary(DESK)["headline"]  # the finding is unchanged
    text = history.format_summary(s)
    assert "Checked against repeat capture test2-c (run run-c)" in text
    assert "1,200 removed and 34 added candidate splats" in text
    assert "never observed" in text and "not confirmed by it" in text and "amber" in text


def test_reports_without_repeat_metadata_read_as_before() -> None:
    s = history.change_summary(DESK)
    assert s["repeat"] is None
    assert "repeat" not in history.format_summary(s).lower()


@pytest.mark.parametrize("value", [{}, "test2-c", 7, {"commit": 3, "run_id": None}])
def test_damaged_repeat_metadata_is_read_defensively(value: object) -> None:
    s = history.change_summary({**DESK, "repeat_before": value})
    assert s["repeat"] is not None and s["repeat"]["commit"] is None and s["repeat"]["rejected"] is None
    text = history.format_summary(s)
    assert "Checked against repeat capture ? (run ?)" in text and "does not record how many" in text


def test_a_repeat_checked_no_diff_still_shows_its_provenance() -> None:
    s = history.change_summary({**DESK, "status": "no_diff", "reason": "weak", "repeat_before": REPEAT})
    text = history.format_summary(s)
    assert "No diff shown: weak" in text and "repeat capture test2-c" in text


def test_place_log_marks_a_repeat_checked_diff(tmp_path: Path) -> None:
    for c in ("a", "b", "r"):
        make_commit(tmp_path, c)
    store.create_place(tmp_path, "desk", ["a", "b"])
    make_diff(tmp_path, "a", "b", repeat_before={**REPEAT, "commit": "r"})
    log = history.place_log(tmp_path, "desk")
    assert log["commits"][0]["diff"]["repeat"]["commit"] == "r"
    assert "checked against repeat capture r; regions it did not observe" in history.format_log(log)
