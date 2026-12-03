"""Unit tests for pipeline/settings.py (task 2.4): defaults equal the requirements' table."""

from __future__ import annotations

import dataclasses

import pytest

from pipeline import settings as s


def test_defaults_match_the_requirements_table() -> None:
    d = s.Settings()
    assert d.probe.max_duration_s == 60.0
    assert d.frames.frame_cap == 150
    assert d.frames.windows_per_second == 15
    assert d.frames.scoring_width == 320
    assert d.frames.max_saved_edge == 1600
    assert d.frames.min_selected == 20
    assert d.cameras.sequential_overlap == 1
    assert d.cameras.sequential_far_overlap == 10
    for timeout in (d.probe.tool_timeout_s, d.frames.tool_timeout_s, d.cameras.tool_timeout_s):
        assert timeout == 1200.0
    assert d.cameras.tie_points == 30
    assert d.cameras.min_kept == 20
    assert d.cameras.min_kept_share == 0.5
    assert d.cameras.min_up_agreement == 0.8
    assert d.cameras.min_upward_degrees == 40.0
    assert d.train.steps == 15_000
    assert d.train.gpu == "H100"
    assert d.train.time_budget_s == 3300.0
    assert d.train.function_timeout_s == 3600
    assert d.train.reset_every == 3000
    assert d.train.reset_opacity == 0.01
    assert d.clean.opacity_cut == 0.005
    assert d.clean.neighbours == 8
    assert d.clean.isolation_factor == 8.0
    assert d.clean.guard_min_count == 8
    assert d.clean.guard_share == 0.10
    assert d.clean.cell_edge_factor == 2.0
    assert d.clean.max_removed_share == 0.70
    assert d.clean.min_camera_views == 2
    assert d.check.min_gaussians == 50_000
    assert d.check.rot_zero_norm == 1e-8
    assert s.GAUSSIAN_CAP == 3_000_000
    for cap in (d.train.gaussian_cap, d.clean.gaussian_cap, d.check.gaussian_cap):
        assert cap == 3_000_000
    for chunk in (d.clean.chunk, d.check.chunk):
        assert chunk == 262_144
    for budget in (d.clean.memory_budget_bytes, d.check.memory_budget_bytes):
        assert budget == 1_500_000_000


@pytest.mark.parametrize(
    "cls",
    [
        s.ProbeSettings,
        s.FrameSettings,
        s.CameraSettings,
        s.TrainSettings,
        s.CleanSettings,
        s.CheckSettings,
        s.Settings,
    ],
)
def test_settings_are_frozen(cls: type) -> None:
    obj = cls()
    name = dataclasses.fields(obj)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(obj, name, None)


def test_settings_dict() -> None:
    d = s.settings_dict(s.CleanSettings())
    assert d["opacity_cut"] == 0.005 and isinstance(d, dict)
    with pytest.raises(TypeError):
        s.settings_dict(s.CleanSettings)
    with pytest.raises(TypeError):
        s.settings_dict({"a": 1})


# --- presets (T11) --------------------------------------------------------------------------------


def test_presets_map_frames_steps_and_splat_cap() -> None:
    from pipeline.settings import PRESETS, Settings, preset_settings

    assert preset_settings("default") == Settings()  # the default preset is the dataclass defaults
    got = {
        name: (s.frames.frame_cap, s.train.steps, s.train.mcmc_cap)
        for name, s in ((n, preset_settings(n)) for n in PRESETS)
    }
    assert got == {
        "fast": (120, 7_000, 1_000_000),
        "default": (150, 15_000, 1_000_000),
        "quality": (200, 30_000, 2_000_000),
    }


def test_train_options_win_over_the_preset() -> None:
    import pytest

    from pipeline.settings import parse_train_options, preset_settings

    s = preset_settings("quality", prior_mode="depth", train_options=parse_train_options(["steps=12000"]))
    assert s.train.steps == 12_000 and s.train.mcmc_cap == 2_000_000 and s.train.prior_mode == "depth"
    assert s.frames.frame_cap == 200
    with pytest.raises(ValueError, match="unknown preset"):
        preset_settings("huge")
