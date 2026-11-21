# Implementation Plan: commit-pipeline

## Overview

The plan builds the commit pipeline bottom-up in Python 3.11, in the order the design's
modules depend on each other: packaging, foundations, the two file formats, the local steps
(frames and cameras), the Mac-side splat steps (clean and check), orchestration and the CLI,
and last the Modal side. `scripts/check.sh` (ruff + pytest) passes after every task, because
no test is added before the code it tests.

Rules for every task:

- Read `.kiro/steering/`, `AGENTS.md`, `requirements.md` and `design.md` first. The design's
  signatures, layouts and messages are the contract.
- Never run `modal run`, `modal deploy` or `modal serve`, never build a Modal image and never
  touch the Run_Volume. Never set `REVENANT_APPROVED_SPEND` or `MODAL_IS_REMOTE` in a shell, in
  a subprocess environment, or in any test that uses a real tool. A test that needs a passed
  gate gives it to `run_commit` with Fake_Tools only, as the design says. Modal is exercised
  only through the Fake_Tool.
- Keep tests light for the 8 GB M1: small arrays, small synthetic clips, `tmp_path` folders.
- Settings come from `docs/reconstruction-notes.md` as the design records them. Copy no code
  from, and import nothing from, any earlier work.
- End every task by running `scripts/check.sh` (it must pass) and adding one line to
  `docs/devlog.md`: `YYYY-MM-DD: what changed (tested on CPU | not run | measured)`.

## Tasks

- [x] 1. Packaging and the test harness
  - [x] 1.1 Switch `pyproject.toml` to a packaged project and sync
    - Add `[build-system]` with `requires = ["hatchling==1.33.0"]`, `build-backend = "hatchling.build"`
    - Set `dependencies` to `numpy==2.2.6`, `scipy==1.15.3`, `pillow==12.3.0`, `modal==1.6.4`
    - Add `[project.scripts] revenant = "pipeline.cli:main"` and `[tool.hatch.build.targets.wheel] packages = ["pipeline", "infra"]`
    - Add the four pytest markers from the design (`needs_ffmpeg`, `needs_colmap`, `slow`, `desk_video`) under `[tool.pytest.ini_options]`
    - Delete the `[tool.uv]` table; keep name, version, description, requires-python, license, ruff config and the dev group as they are
    - Create empty `pipeline/__init__.py`, `infra/__init__.py`, `infra/modal/__init__.py`; delete `pipeline/.gitkeep` and `infra/modal/.gitkeep`
    - Run `uv sync` and keep the regenerated `uv.lock` (it is committed)
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 1.1, 16.6_

  - [x] 1.2 Write `tests/conftest.py` with the guards, the Hypothesis profile and the marker skips
    - Register and load a Hypothesis profile `ci` with `max_examples=100`, `deadline=None`, `print_blob=True`
    - Autouse fixtures: remove `REVENANT_APPROVED_SPEND` from the environment with `monkeypatch.delenv(..., raising=False)`; patch `socket.socket.connect` to raise
    - Put the skip decision in a pure helper (for example `skip_reason(marker, which, env, colmap_version)`) and apply it in `pytest_collection_modifyitems` with the exact skip reasons from the design's Markers table
    - Delete `tests/.gitkeep`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 16.2, 16.4, 16.8_

  - [x] 1.3 Write `tests/test_imports.py` and `tests/test_conftest.py`
    - `test_imports.py`: in a subprocess, import every `pipeline.*` module found with `pkgutil.walk_packages`, then assert that none of `torch`, `gsplat`, `modal`, `scipy` or `infra` is in `sys.modules` (the test grows automatically as modules are added)
    - `test_conftest.py`: the skip helper returns the reason naming the missing binary for `needs_ffmpeg` and `needs_colmap`, a wrong-version reason for colmap, and the variable reasons for `slow` and `desk_video`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 16.2, 16.4, 16.6, 16.7, 16.8_

- [x] 2. Foundations: paths, settings and errors
  - [x] 2.1 Write `pipeline/paths.py`
    - `COMMIT_NAME`, `RUN_ID`, `STEPS`, the frozen `RunPaths` dataclass with every folder of the design's Run_Folder layout, `step_report()`, `run_paths()` (ValueError on a bad name), `volume_run_dir()` and `outputs_root()`
    - Every path is built from the Commit_Name and fixed folder names only
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 1.7, 2.1, 10.1_

  - [x] 2.2 Write `pipeline/settings.py`
    - `GAUSSIAN_CAP` and the frozen dataclasses `ProbeSettings`, `FrameSettings`, `CameraSettings`, `TrainSettings`, `CleanSettings`, `CheckSettings`, `Settings`, exactly as in the design's Data Models, each field with its source comment ("reported by earlier work", "proposed, unmeasured", a requirement or the user)
    - `settings_dict(obj) -> dict`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 4.10, 5.2, 11.1, 13.8_

  - [x] 2.3 Write `pipeline/errors.py`
    - `Stage`, `StageError(stage, description, advice)`, `UsageError`, `ColmapFormatError(path, ...)`, `PlyFormatError(path, ...)`, `ToolFailure(kind, command, exit_code, seconds)`, `SpendNotApproved`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 1.5, 6.5, 9.7, 12.4_

  - [x]* 2.4 Write unit tests in `tests/test_paths.py` and `tests/test_settings.py`
    - Every `RunPaths` field sits under `outputs/<commit>/`; `run_paths` rejects bad names; `volume_run_dir` gives `runs/<commit>/<run_id>`
    - Every default equals the requirements' Default values table; the dataclasses are frozen
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 1.7, 2.1, 10.1_

- [x] 3. Foundations: atomic files and the spend gate
  - [x] 3.1 Write `pipeline/fsutil.py`
    - `atomic_open` (temp name `.<name>.tmp-<pid>-<6 hex>` in the same folder, flush, fsync, `os.replace`; unlink the temp on any exception), `atomic_write_bytes`, `atomic_write_json` (`allow_nan=False`, `indent=2`), `sha256_file`, `inside`, `reset_dir`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 2.1, 2.2, 2.3, 2.4_

  - [x]* 3.2 Write property test for atomic writes in `tests/test_fsutil.py`
    - **Property 3: Atomic writes leave old content or nothing**
    - Inject a failure after k written bytes; assert old content or no file, and no temp file left
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 2.2, 2.3**

  - [x]* 3.3 Write unit tests for `inside`, `reset_dir` and `sha256_file` in `tests/test_fsutil.py`
    - `inside` and `reset_dir` refuse paths outside the root, including `..` and symlinks that leave it
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 2.1, 2.4_

  - [x] 3.4 Write `pipeline/spend_gate.py`
    - `ENV_VAR`, `approved(env)` (true only for `env.get(ENV_VAR) == "1"`), `require_approved(env)` raising `SpendNotApproved` that names the variable and says it must be `1`
    - The module reads the mapping it is given and never writes to it
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 9.2, 9.5, 9.7_

  - [x] 3.5 Write property test for the spend gate in `tests/test_spend_gate.py`
    - **Property 19: The Spend_Gate passes only for the string "1"**
    - Include the listed values: unset, empty, `0`, `true`, `yes`, ` 1`, `1 `; check that the mapping is unchanged afterwards
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 9.2**

- [x] 4. Foundations: reports
  - [x] 4.1 Write `pipeline/reports.py`
    - The `StepReport` dataclass and the Report structure from the design's Data Models
    - `new_step_report`, `finish_step_report`, `write_step_report`, `read_step_report` (None when missing or invalid JSON), `write_report`, `read_report`, `recorded_video_shas`
    - Build reports from explicit fields only; never pass `os.environ` or a tool's environment into them
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 2.4, 2.8, 15.1, 15.2, 15.3, 15.8_

  - [x]* 4.2 Write unit tests in `tests/test_reports.py`
    - Write then read gives the same dict; NaN is refused; invalid JSON reads as None; `recorded_video_shas` collects from `report.json` and every `reports/*.json`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 15.1, 15.2, 2.7_

- [x] 5. Foundations: tool protocols, real tools and fakes
  - [x] 5.1 Write the protocols and the `Tools` bundle in `pipeline/tools.py`
    - `CommandResult`, `ProbeTool`, `DecodeTool`, `ColmapTool`, `TrainCallResult`, `ModalTool`, `KDTree`, `KDTreeFactory`, `scipy_kdtree` (scipy imported inside), `ChildRunner`, `Tools`, `UsageTracker`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 15.5, 15.6, 16.1_

  - [x] 5.2 Add the real tools to `pipeline/tools.py`
    - `FfprobeTool`, `FfmpegDecoder` (`-noautorotate`, `-fps_mode passthrough`, `readinto` exactly `W·H·c` bytes per frame, watchdog timer), `ColmapCli` (version from the first line of `colmap -h`), `SubprocessChildRunner`
    - `subprocess.Popen(..., start_new_session=True)`, `os.killpg(SIGKILL)` on timeout, stdout and stderr to a log file
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 3.4, 4.1, 4.11, 5.6, 5.9, 16.1_

  - [x] 5.3 Write `tests/fakes.py` with the first Fake_Tools
    - `FakeProbe`, `FakeDecoder` (honours `select`, can fail with exit, timeout or zero frames after k frames), `FakeColmap(script)` with scripted exit codes, timeouts, callbacks and a configurable `version()`, and `RecordingKDTree`
    - Every fake has `simulated = True` and a `calls` list; later tasks extend this file
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 16.1_

  - [x]* 5.4 Write unit tests for `UsageTracker` and version parsing in `tests/test_tools.py`
    - `simulated` is true once any wrapped fake is called; `ColmapCli` parses `COLMAP 4.2.1 (Commit Unknown ...)` and returns None when the binary is missing
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 5.9, 15.5_

  - [x] 5.5 Write the real-ffmpeg test in `tests/test_tools.py` (marked `needs_ffmpeg`)
    - Make a 2 s `testsrc2` clip in `tmp_path` with ffmpeg, tagged `-display_rotation 90`, at a small size such as 160×120
    - Check: `FfprobeTool` reports rotation 90; pass 1 yields exactly the clip's frame count; a `select` of 2 indices yields exactly 2 frames; a timeout of a fraction of a second on a long decode raises `ToolFailure(kind="timeout")`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 3.1, 4.1, 16.4_

- [x] 6. COLMAP model reader and writer
  - [x] 6.1 Write `pipeline/colmap_io.py`
    - Before coding, confirm the `SensorType` value of `CAMERA` in COLMAP's `src/colmap/sensor/rig.h` at commit `bd1fcf654d2dd8fefa1466999c190a246f83f4b9` (public GitHub) and record it in a comment with the URL
    - Dataclasses `Cameras`, `Images`, `Points3D`, `Rig`, `Frames`, `ColmapModel`, `ModelCounts`; `CAMERA_MODELS`, `INVALID_POINT3D`
    - `decode_model`, `encode_model` (pure), `read_model`, `write_model` (validate and encode in memory, then `atomic_write_bytes` each file), `validate_links`, `read_counts`; `rigs.bin` and `frames.bin` read when present and written only when the model holds them
    - Bounds-checked reading with the exact error texts of the design
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 6.1, 6.2, 6.5, 6.6, 6.7_

  - [x] 6.2 Add the `colmap_models()` strategy to `tests/strategies.py`
    - As in the design's strategy table for Properties 11 and 12, plus a bit-exact model equality helper that compares floats through `.view(np.uint64)`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 6.3_

  - [x] 6.3 Write property test for the Model_IO round trip in `tests/test_colmap_io.py`
    - **Property 11: Model_IO round trip preserves every value**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 6.1, 6.3**

  - [x] 6.4 Write property test for byte-identical rewrites in `tests/test_colmap_io.py`
    - **Property 12: Rewriting a written model gives the same bytes**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 6.4**

  - [x]* 6.5 Write property test for corrupt files in `tests/test_colmap_io.py`
    - **Property 13: Corrupt COLMAP files are refused, naming the file**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 6.5, 6.6**

  - [x]* 6.6 Write property test for bad references in `tests/test_colmap_io.py`
    - **Property 14: Bad references are refused and leave the folder untouched**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 6.7**

  - [x] 6.7 Write the real-COLMAP format test in `tests/test_colmap_io.py` (marked `needs_colmap`)
    - Write a small model (3 images, 20 points, one OPENCV camera, with `rigs.bin` and `frames.bin`) with Model_IO; run `colmap model_converter --output_type TXT`; check the camera, image and point counts in the text files
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 6.2, 16.4_

- [x] 7. Splat_PLY reader and writer
  - [x] 7.1 Write `pipeline/splat_ply.py`
    - `PlyHeader`, `SplatLayout`, `GaussianArrays`, `standard_names`, `parse_header` (at most 64 KiB, refuses elements other than `vertex`), `layout_problems`, `read_layout`, `iter_rows` (`readinto` a reused buffer, no mmap), `read_splat`, `write_splat`, `write_rows` (streamed through `atomic_open`, checks the row total)
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 12.1, 12.2, 12.4, 12.5, 12.6, 12.7_

  - [x] 7.2 Add the `gaussian_sets()` strategy to `tests/strategies.py`
    - As in the design's table for Property 26: values drawn as `uint32` bit patterns viewed as float32
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 12.3_

  - [x] 7.3 Write property test for the Splat_PLY round trip in `tests/test_splat_ply.py`
    - **Property 26: Splat_PLY round trip is bit-exact**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 12.1, 12.2, 12.3**

  - [x]* 7.4 Write property test for layout faults in `tests/test_splat_ply.py`
    - **Property 27: Layout faults name the first wrong property**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 12.5**

  - [x]* 7.5 Write property test for short bodies in `tests/test_splat_ply.py`
    - **Property 28: Short bodies are refused with byte counts**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 12.6**

  - [x]* 7.6 Write property test for refused writes in `tests/test_splat_ply.py`
    - **Property 29: A refused write changes nothing**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 12.7**

- [x] 8. Probe the video
  - [x] 8.1 Write `pipeline/probe.py`
    - `VideoInfo`, `parse_probe` (pure, the four rules of the design), `probe_video` (checks the file exists and opens before calling ffprobe; turns `ToolFailure` into the 3.4 Stage_Error)
    - Messages and advice exactly as in the design's Error Handling table
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5_

  - [x]* 8.2 Write property test for probe parsing in `tests/test_probe.py`
    - **Property 4: Probe parsing normalises what ffprobe reports**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 3.1**

  - [x]* 8.3 Write property test for probe validation in `tests/test_probe.py`
    - **Property 5: Probe validation refuses exactly the bad values**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 3.3, 3.5**

  - [x]* 8.4 Write unit tests for probe failures in `tests/test_probe.py`
    - No video stream (3.2); missing file, ffprobe exit ≠ 0 and timeout (3.4), each with `FakeProbe`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 3.2, 3.4_

- [x] 9. Select frames
  - [x] 9.1 Write the pure functions of `pipeline/frame_select.py`
    - `upright_size`, `scoring_request`, `saved_size`, `upright`, `laplacian_variance`, `window_count`, `window_bounds`, `select_frames`, `to_grey`, `equalize`, `frame_name`, following the design's Key Algorithms (integer window bounds, valid-region Laplacian, BT.601 grey, global equalisation)
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8_

  - [x] 9.2 Write property test for frame selection in `tests/test_frame_select.py`
    - **Property 6: Frame selection is one argmax per non-empty Window**
    - Compare with a brute-force reference loop of about 20 lines next to the test
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 4.1, 4.3, 4.4, 4.5, 4.6**

  - [x]* 9.3 Write property test for the Blur_Score in `tests/test_frame_select.py`
    - **Property 7: Blur_Score ignores quarter turns and is zero for flat frames**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 4.2**

  - [x]* 9.4 Write property test for saved sizes in `tests/test_frame_select.py`
    - **Property 8: Saved frames are upright, capped at 1600 px and never enlarged**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 4.7**

  - [x]* 9.5 Write property test for equalisation in `tests/test_frame_select.py`
    - **Property 9: Equalisation keeps size and pixel order**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 4.8**

  - [x] 9.6 Write `select_and_save` and `FrameSelection` in `pipeline/frame_select.py`
    - Pass 1 scores every frame; `select_frames`; the 20-frame minimum (4.9); pass 2 with `select`, saved size and Lanczos; upright in numpy; JPEG quality 95 with Pillow (imported inside) through `atomic_open` into `frames/` and `match/`
    - Turn `ToolFailure` and zero frames into the 4.11 Stage_Error; a pass-2 count mismatch raises the design's added `frames` error; on any failure `frames/` and `match/` hold no partial file
    - A helper returns the frames Step_Report counts of 3.1 and 4.10
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 3.1, 3.6, 4.7, 4.8, 4.9, 4.10, 4.11_

  - [x]* 9.7 Write unit tests for `select_and_save` in `tests/test_frame_select.py`
    - With `FakeDecoder`: 19 and 20 selected frames; each decode failure; names zero-padded to six digits; `match/` copies have the same names and sizes; rotation 90 swaps width and height
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 4.7, 4.8, 4.9, 4.10, 4.11_

- [x] 10. Camera solve: COLMAP commands and mappers
  - [x] 10.1 Write the COLMAP-running part of `pipeline/colmap_run.py`
    - `colmap_commands` (pure, the exact command lines of the design), `pick_model` (5.5 tie rules), and a function that runs the version check, `feature_extractor`, `sequential_matcher`, `view_graph_calibrator`, `global_mapper` and the `mapper` fallback, and returns the chosen model folder, the mapper used and the per-model Placed_Image counts
    - Each mapper gets an empty output folder; each call has its own log file under `colmap/logs/`; every command is recorded in the cameras Step_Report's `commands`, also on failure
    - Timeouts stop all further COLMAP commands, fallback included (5.6)
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 5.10_

  - [x] 10.2 Extend `FakeColmap` in `tests/fakes.py` so mappers write given models
    - `global_mapper` and `mapper` write their scripted models to `<output_path>/<k>/` with `colmap_io.write_model`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 16.1_

  - [x]* 10.3 Write property test for model choice in `tests/test_colmap_run.py`
    - **Property 10: The kept COLMAP_Model follows the tie rules**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 5.5**

  - [x]* 10.4 Write unit tests for the COLMAP sequence in `tests/test_colmap_run.py`
    - With `FakeColmap`: exact command lists; calibrator failure and mapper failure trigger the fallback once; an empty global model triggers it; a timeout for each command stops everything; wrong and missing version; extractor and matcher failures; `frames/` and `match/` unchanged on failure
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.6, 5.7, 5.8, 5.9, 5.10_

- [x] 11. Solve check
  - [x] 11.1 Write `pipeline/solve_check.py`
    - `shared_point_counts`, `find_groups` (union-find with path halving and union by size), `largest_group`, `drop_images` (the five rewrite steps, frames included), `solve_check`, `SolveCheckResult`, `apply_solve_check` (writes `colmap/solved/`, deletes dropped images' files from `frames/` and `match/` through `inside`, raises 7.7, leaves the mapper output unchanged)
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8_

  - [x] 11.2 Add the `tied_models()` strategy to `tests/strategies.py`
    - Clusters, bridge points and single-observation points as in the design's table for Properties 15 to 17
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 7.1_

  - [x] 11.3 Write property test for the Largest_Group in `tests/test_solve_check.py`
    - **Property 15: The Solve_Check keeps exactly the Largest_Group**
    - Compare with a brute-force reference (Python sets and breadth-first search) next to the test
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 7.1, 7.2, 7.3**

  - [x] 11.4 Write property test for the rewritten model in `tests/test_solve_check.py`
    - **Property 16: The rewritten model stays consistent**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 7.4, 7.5**

  - [x] 11.5 Write property test for one-Group models in `tests/test_solve_check.py`
    - **Property 17: A model with one Group passes through unchanged**
    - Include `apply_solve_check` on a `tmp_path` run folder and assert no file was deleted from `frames/` or `match/`
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 7.6**

  - [x]* 11.6 Write unit tests for the kept-count boundaries in `tests/test_solve_check.py`
    - Kept 20 of 40 passes; 19 of 38, 20 of 41 and 0 placed fail; the cameras Step_Report holds the Group fields on pass and fail; dropped names are ascending
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 7.7, 7.8_

- [x] 12. Camera solve: undistortion and the Scene_Folder
  - [x] 12.1 Finish `pipeline/colmap_run.py`
    - `image_undistorter` into `colmap/undistorted/`, `move_sparse`, `scene_problems` (PINHOLE cameras, equal name sets, poses within 1e-6, image sizes read from headers with Pillow), `SceneSummary` and `solve_cameras`, which wires the mappers, `apply_solve_check` and the scene step together
    - Write the cameras Step_Report on every exit path; write `status: "success"` with `completed: true`, the SHA-256, the scene image count and the 3D point count only after `scene_problems` returns nothing
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 5.8, 8.1, 8.2, 8.3, 8.4, 8.5_

  - [x] 12.2 Extend `FakeColmap` in `tests/fakes.py` with `image_undistorter`
    - Write PINHOLE copies of the input model and copies of the named frames in the 4.x flat layout (`<out>/images/`, `<out>/sparse/*.bin`)
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 16.1_

  - [x]* 12.3 Write property test for the scene check in `tests/test_colmap_run.py`
    - **Property 18: The scene check flags exactly the mismatches**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 8.1, 8.2, 8.4**

  - [x]* 12.4 Write unit tests for undistortion failures in `tests/test_colmap_run.py`
    - Undistorter exit ≠ 0, timeout, and a scene that fails 8.1, 8.2 or 8.4: each raises a `cameras` Stage_Error and leaves `completed` false
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 5.8, 8.3, 8.5_

  - [x] 12.5 Write the real-undistorter test in `tests/test_colmap_run.py` (marked `needs_colmap`)
    - Build a tiny synthetic scene (3 small generated images, an OPENCV camera, a handful of points) with Model_IO; run the real `colmap image_undistorter`; run `move_sparse`; check the flat layout and that `scene_problems` returns nothing
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 8.1, 8.2, 16.4_

  - [x] 12.6 Write the local-steps end-to-end test in `tests/test_local_steps.py`
    - With `FakeProbe`, `FakeDecoder` and `FakeColmap` only: `probe_video`, `select_and_save` and `solve_cameras` produce a Scene_Folder that passes `scene_problems`, and a cameras Step_Report with `completed: true` and `simulated: true`
    - Assert that no Modal fake or factory exists in the call path and that `REVENANT_APPROVED_SPEND` stays unset
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 5.11, 8.3_

- [x] 13. Scene reading for training
  - [x] 13.1 Write `pipeline/scene.py`
    - `TrainingScene`, `read_scene` (refuses non-PINHOLE cameras), `quat_to_rotation`, `camera_centres`, `scene_extent`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 10.4, 11.2_

  - [x]* 13.2 Write unit tests in `tests/test_scene.py`
    - `quat_to_rotation` gives orthonormal matrices with determinant 1; `camera_centres` equals `-Rᵀt`; `read_scene` on a Model_IO-written PINHOLE scene gives the expected K, poses and points; an OPENCV camera is refused; `scene_extent` ignores cameras beyond 5× the median distance and adds the 10 % margin
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 10.4, 11.2_

- [x] 14. Checkpoint: the local steps work end to end with fakes
  - Run `scripts/check.sh` and ensure all tests pass, including `tests/test_local_steps.py`. Ask the Owner if questions arise.

- [x] 15. Clean the splat
  - [x] 15.1 Write `pipeline/cleanup.py`
    - `CleanCounts`, `CleanMasks`, `mean_neighbour_distance`, `cell_guard`, `clean_masks`, `clean_splat`, following the design: the cap check before any vertex data (13.17), pass A in chunks keeping only positions, alpha and flags, chunked k=9 queries, the guard, rule-ordered counting, the 70 % limit, pass B copying kept rows in chunks through `write_rows`
    - Turn `PlyFormatError` and a missing file into the 13.9 Stage_Error
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 13.1, 13.2, 13.3, 13.4, 13.5, 13.6, 13.7, 13.8, 13.9, 13.10, 13.12, 13.13, 13.14, 13.17_

  - [x] 15.2 Add the `messy_splats()` strategy to `tests/strategies.py`
    - 9 to 400 Gaussians at degree 0 or 1, clusters, outliers, duplicates, the exact float32 `logit(0.005)`, NaN and inf in random properties
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 13.15_

  - [x]* 15.3 Write property test for the cleanup rules in `tests/test_cleanup.py`
    - **Property 30: Cleanup matches the brute-force rules**
    - Compare with an O(n²) reference with a dict of Cells next to the test
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 13.1, 13.2, 13.3, 13.4, 13.7, 13.8**

  - [x]* 15.4 Write property test for translation invariance in `tests/test_cleanup.py`
    - **Property 31: Cleanup does not depend on where the scene sits**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 13.5**

  - [x] 15.5 Write property test for chunk invariance in `tests/test_cleanup.py`
    - **Property 32: Cleanup output does not depend on the chunk size**
    - Use `RecordingKDTree` and a reading wrapper to assert every read, query and written chunk holds at most `chunk` rows; hash `trained.ply` before and after
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 13.12, 13.13, 13.14, 13.15, 16.10**

  - [x]* 15.6 Write unit tests for the cleanup boundaries in `tests/test_cleanup.py`
    - Removal share exactly 70 % passes and just above fails; 8 and 9 finite Gaussians; a small cap passed in the settings with cap and cap + 1 (empty body gets the cap error); a missing `trained.ply`; `trained.ply` unchanged on every failure
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 13.6, 13.9, 13.10, 13.12, 13.17_

- [x] 16. Check the result
  - [x] 16.1 Write `pipeline/splat_check.py`
    - `CheckResult`, `missing_properties` (the design's rule), `check_splat`: one pass hashing exactly the bytes read, collecting file, layout, value, count and untrained-point-cloud reasons; chunked reads and chunked `query_ball_point` with the per-axis tolerance
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 14.1, 14.3, 14.4, 14.5, 14.7, 14.8, 14.9, 14.11_

  - [x] 16.2 Write property test for missing properties in `tests/test_splat_check.py`
    - **Property 33: A missing required property is named exactly**
    - Use a raw test writer that omits the drawn property
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 14.2**

  - [x]* 16.3 Write property test for bad values in `tests/test_splat_check.py`
    - **Property 34: Bad values are counted and located**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 14.3**

  - [x]* 16.4 Write property test for untrained point clouds in `tests/test_splat_check.py`
    - **Property 35: Untrained point clouds are recognised**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 14.5**

  - [x]* 16.5 Write unit tests for the check failures in `tests/test_splat_check.py`
    - 49,999 and 50,000 Gaussians (with `min_gaussians` set small for speed); the four 14.8 file faults; an unreadable `scene/sparse/0` (14.9); SHA-256 and size equal those of the file bytes
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 14.4, 14.7, 14.8, 14.9_

- [x] 17. Child processes for clean and check
  - [x] 17.1 Write `pipeline/child.py`
    - `peak_rss_bytes` (bytes on darwin, KiB × 1024 elsewhere) and `main(argv)` for `python -m pipeline.child {clean|check} <run_root> [--simulated]`
    - The child writes its own Step_Report with `peak_rss_bytes`, `memory_budget_bytes` and `over_budget`; exit 0 on success, 1 for a recorded Stage_Error, 70 for any other error; it imports nothing from `infra/`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 13.11, 13.16, 14.10, 14.11, 15.1_

  - [x] 17.2 Add `InProcessChildRunner` to `tests/fakes.py`
    - Calls `pipeline.child.main` in-process and returns its exit code
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 16.1_

  - [x]* 17.3 Write unit tests in `tests/test_child.py`
    - Exit codes 0, 1 and 70 with the matching Step_Reports; one real `SubprocessChildRunner` run per step on a tiny splat and scene
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 13.11, 13.16, 14.10, 14.11_

  - [x] 17.4 Write the slow memory test in `tests/test_memory_slow.py` (marked `slow`)
    - Runs only with `REVENANT_SLOW_TESTS=1`; the default suite skips it with the design's reason. Do not run it as part of this task
    - Write a `GAUSSIAN_CAP` SH-3 synthetic splat in chunks with `write_rows` (about 744 MB with normals) plus a matching small scene in `tmp_path`; run both steps through the real `SubprocessChildRunner`; assert each recorded peak ≤ 1,500,000,000 bytes; delete the files afterwards
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 13.16, 14.11, 16.9_

- [x] 18. Orchestration: the local half of `pipeline/run.py`
  - [x] 18.1 Write `pipeline/run.py` up to the Spend_Gate
    - `RunRequest`, `RunOutcome`, `FolderState`, `folder_state` (raises `UsageError` for 2.7 before anything is written), `cameras_complete` (the three conditions of 2.5), `new_run_id`
    - `run_commit`: SHA-256 and the first Report (status null) before the frames step; reuse, redo or refuse; frames and cameras steps with Step_Reports; `--until cameras` gives `cameras_done` and exit 0; the gate check once via `approved(env)` before `tools.modal_factory` is called; a failed gate gives `ready_to_train`, the exact message of 9.3 and exit 3, with no train, clean or check Step_Report
    - Stage_Errors and other errors give status `failed`, the Stage and description, and exit 1; `simulated` from `UsageTracker` and reused reports; exit 2 writes no Report
    - Raise `NotImplementedError` after a passed gate for now; task 19 replaces it
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 1.2, 1.5, 1.7, 1.9, 2.1, 2.4, 2.5, 2.6, 2.7, 2.8, 3.6, 9.1, 9.3, 9.4, 9.5, 15.2, 15.3, 15.4, 15.5, 15.6, 15.7, 15.9, 15.10_

  - [x] 18.2 Write the spend-gate run tests in `tests/test_run.py`
    - With the variable unset: `modal_factory` is called zero times; exit 3; the printed message holds the absolute Scene_Folder path and the continue command with the given video and name; the Scene_Folder and the frames and cameras Step_Reports are byte-for-byte unchanged (snapshot of relative path to SHA-256); no train, clean or check Step_Report
    - The same for a reused cameras step; `--until cameras` makes zero Modal calls
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 1.2, 9.1, 9.3, 9.4_

  - [x] 18.3 Write property test for the spend variable in `tests/test_run.py`
    - **Property 20: The run leaves the spend variable as it found it**
    - Put the drawn starting state in `os.environ` with `monkeypatch` (restored after each example) and call `run_commit(env=os.environ)` with Fake_Tools only and a counting stub as `modal_factory` (a passed gate reaches the task-18 placeholder and ends as `failed`, which the property allows); compare the variable's state before and after
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 9.5**

  - [x]* 18.4 Write property test for the Run_Folder boundary in `tests/test_run.py`
    - **Property 2: Every write stays in the Run_Folder and ignores the video's name**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 1.7, 2.1**

  - [x]* 18.5 Write property test for run ids in `tests/test_run.py`
    - **Property 21: Run ids are well formed and new**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 10.6**

  - [x]* 18.6 Write unit tests for reruns and statuses in `tests/test_run.py`
    - Reuse (2.5), redo with old files gone (2.6), refusal with every file unchanged (2.7), finished steps untouched on failure (2.8), probe failure writes no frame (3.6), null counts for steps that did not run (15.3), each status (15.4), non-Stage errors (15.9), no Report on exit 2 (15.10)
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 2.5, 2.6, 2.7, 2.8, 3.6, 15.3, 15.4, 15.9, 15.10_

- [x] 19. Orchestration: train, clean and check in `pipeline/run.py`
  - [x] 19.1 Replace the placeholder after the gate in `pipeline/run.py`
    - New run id recorded in the Report before the upload; delete stale `splat/trained.ply` and `splat/clean.ply`; `upload_scene`; `train` once with `settings_dict(train)`; stream `download_splat` into `atomic_open(splat/trained.ply)` while hashing and abort on a mismatch (11.9); any train error becomes the 11.8 Stage_Error with the run id
    - Run clean and then check through `tools.child_runner`; read their Step_Reports; a child exit of 70 or a kill gives a failed Step_Report naming the exit code
    - On acceptance, write the `gaussian_ply` artifact record and status `completed`; return the clean.ply path and Gaussian count lines
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 1.1, 1.6, 10.6, 11.1, 11.6, 11.8, 11.9, 13.11, 14.6, 14.7, 14.10, 15.2, 15.4_

  - [x] 19.2 Add `FakeModal` to `tests/fakes.py`
    - Records `upload_scene`, `train` and `download_splat`; `train` builds a synthetic splat with `splat_fn` and `write_splat` and returns its SHA-256, or a wrong one when `wrong_sha=True`; can fail; the test's `modal_factory` counts its calls
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 16.1_

  - [x] 19.3 Write the secret-leak test in `tests/test_run.py`
    - Set `MODAL_TOKEN_SECRET=sk-test-<random>` with `monkeypatch`; run a full `completed` run with fakes (approval passed only as `env={"REVENANT_APPROVED_SPEND": "1"}` to `run_commit`, never in `os.environ`); assert the secret appears in the bytes of no report
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 15.8_

  - [x]* 19.4 Write property test for the `simulated` flag in `tests/test_run.py`
    - **Property 36: `simulated` is true exactly when a fake or a simulated report took part**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 15.5, 15.6**

  - [x]* 19.5 Write unit tests for the remote half in `tests/test_run.py`
    - Upload then one train call with the listed settings (11.1); download and hash compare (11.6); train failure leaves no `trained.ply` and the scene unchanged (11.8); wrong hash deletes the download (11.9); zero Modal calls during clean and check (13.11, 14.10); a rejected result writes no artifact (14.6); the artifact record (14.7); the five steps in order (1.1)
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 1.1, 11.1, 11.6, 11.8, 11.9, 13.11, 14.6, 14.7, 14.10_

- [x] 20. The command line
  - [x] 20.1 Write `pipeline/cli.py`
    - `build_parser` (prog `revenant`, subcommand `commit`, `--name`, `--until {cameras}`), `real_tools()` whose `modal_factory` imports `infra.modal.client` inside the factory only, and `main(argv)`: validate the name (1.3) and the video path (1.4) before creating any folder, call `run_commit(env=os.environ)`, print the outcome's lines and return its exit code
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 1.9_

  - [x]* 20.2 Write property test for Commit_Names in `tests/test_cli.py`
    - **Property 1: Commit names are accepted exactly by the pattern**
    - Monkeypatch `pipeline.cli.real_tools` to return fakes
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 1.3**

  - [x]* 20.3 Write unit tests for the CLI in `tests/test_cli.py`
    - Missing arguments and a bad `--until` give the usage line and exit 2; missing, non-regular and unreadable video paths give exit 2 with nothing under `outputs/`; Stage_Error output lines; `real_tools()` does not import `infra` or `modal` until the factory is called
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 1.3, 1.4, 1.5, 1.8, 1.9_

  - [x] 20.4 Write the desk-video test in `tests/test_desk_video.py` (marked `desk_video`)
    - Skipped with the design's reason when `REVENANT_DESK_VIDEO` is unset or not a regular file. Do not run it with a video as part of this task
    - Calls `run_commit` with `real_tools()`, `until="cameras"`, a `tmp_path` outputs root and an env without the spend variable; passes when the exit code is 0, the Report status is `cameras_done`, `simulated` is false and `scene/images/` holds at least 20 images
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 16.5, 16.8_

- [x] 21. Update `.kiro/steering/structure.md`
  - Replace the data layout block with the `outputs/<commit>/` layout from the design (no place level and no masks yet)
  - State the one exception to "never anything under `infra/`": `pipeline/cli.py` imports the `infra/modal` client lazily, inside the Modal factory, after the Spend_Gate passes
  - Update the planned module list to the modules that now exist
  - Keep the file under 50 lines (it is 47 now); change no other steering file
  - Run `scripts/check.sh`; add the devlog line
  - _Requirements: 1.7, 9.1_

- [x] 22. Modal pins
  - [x] 22.1 Write `infra/modal/pins.py`
    - Plain data importing nothing but `typing`, with the names and values of the design's Pins section
    - Fill and verify from public sources, recording each source and lookup date in a comment: the base image digest (Docker Hub API), `APT_SNAPSHOT` as a `snapshot.ubuntu.com` timestamp whose `dists/jammy/Release` exists and whose jammy main holds `build-essential=12.9ubuntu3`, the `build-essential` version (packages.ubuntu.com), and the gsplat sdist SHA-256 (PyPI JSON)
    - Any value that cannot be verified without Modal stays `"TODO-verify"` with a comment saying what the first approved build must confirm
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 10.2, 10.3, 10.7, 10.8_

  - [x] 22.2 Write `infra/modal/requirements-train.in` and generate `requirements-train.txt`
    - The `.in` lists `torch==2.6.0+cu124`, `numpy==2.2.6`, `pillow==12.3.0`, `ninja==1.13.2`, and exact pins for `setuptools`, `wheel`, `jaxtyping` and `rich`; confirm gsplat 1.5.3's runtime dependencies in its `setup.py` at tag `v1.5.3` and pin any missing one; leave gsplat itself out
    - Run the design's `uv pip compile ... --python-version 3.11 --python-platform x86_64-manylinux_2_28 --generate-hashes ...` command on the Mac (no Modal, no cost) and keep the output file
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 10.2, 10.8_

  - [x] 22.3 Write `tests/test_pins.py`
    - Import `infra.modal.pins` in a subprocess and assert `modal` is not loaded
    - Check the design's list: apt entries `name=version`, every requirements line `name==version` with `--hash=sha256:<64 hex>`, the digest pattern, `CUDA_ARCHS`, `TORCH_CUDA_ARCH_LIST`, the 64-hex gsplat hash, and a snapshot timestamp of the form `YYYYMMDDTHHMMSSZ`
    - A value still equal to `"TODO-verify"` makes its test call `pytest.skip` with a reason naming the value; the TODO-marker scan reports such values as skips, never as failures
    - An AST scan confirms no file under `infra/modal/` defines `write_splat`, `read_splat` or `read_scene`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 10.2, 10.3, 10.4, 10.8_

- [x] 23. Modal client
  - [x] 23.1 Write `infra/modal/client.py`
    - `ModalClient` with `simulated = False`; the constructor imports `infra.modal.app` (which re-checks the gate); `upload_scene` with `batch_upload` and `put_directory` for `scene/images` and `scene/sparse/0`; `train` through `modal.enable_output()` and `app.run()` calling `train.remote`; `download_splat` streaming `read_file` chunks; every remote path from `volume_run_dir` after validating both ids
    - Read no credential and log none
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 10.1, 10.5, 11.1, 11.6_

  - [x]* 23.2 Write unit tests in `tests/test_modal_client.py`
    - Install stub `modal` and `infra.modal.app` modules in `sys.modules` with `monkeypatch`, so no real Modal code runs; assert the remote paths, the upload calls, one `train.remote` call, the downloaded bytes, and that bad ids are refused before any call
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 10.1, 11.1, 11.6_

- [x] 24. Modal app
  - [x] 24.1 Write `infra/modal/app.py`
    - The gate lines first, before `import modal`, exactly as in the design; then `train_image` built from the pins as in the design's Image layers, `app = modal.App(APP_NAME)`, `runs_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)`, and the `train` function (`gpu="H100"`, `timeout=3600`, `retries=0`, `max_containers=1`, `cpu=4.0`, `memory=32768`)
    - `train` validates both ids, reloads the volume, imports `infra.modal.trainer` inside its body, trains, writes `splat/trained.ply` and `train.json`, hashes, commits and returns `{"sha256", "report", "volume_path"}`
    - Do not import, run or deploy this module outside the gate test below
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 9.6, 9.7, 10.1, 10.2, 10.3, 10.4, 10.5, 10.7, 11.2_

  - [x] 24.2 Write the Modal gate tests in `tests/test_modal_app.py`
    - In a subprocess with `REVENANT_APPROVED_SPEND` and `MODAL_IS_REMOTE` removed from the environment: `import infra.modal.app` raises `SpendNotApproved` naming the variable, and `"modal" not in sys.modules` afterwards; constructing `infra.modal.client.ModalClient()` fails the same way
    - A static AST test of `app.py`: the gate statements come before `import modal`; the app name comes from `APP_NAME`; the decorator values are those listed above; the gsplat install line has `--require-hashes` and `--no-binary gsplat`
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 9.6, 9.7, 10.2, 10.3, 10.7_

- [x] 25. Trainer
  - [x] 25.1 Write the pure parts of `infra/modal/trainer.py`
    - `TrainPlan`, `densification_end`, `reset_schedule`, `sh_degree_at`, `position_lr`, `should_stop`, a pure loop driver (for example `drive_steps(steps, budget_s, clock, step_fn) -> (reached, reason)`) that `train_scene` uses, `limit_growth`, `finalize_gaussians`, `make_plan`
    - numpy only at module level; it imports `pipeline.scene` and `pipeline.splat_ply` and copies neither
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 11.2, 11.3, 11.4, 11.5, 11.10, 11.11_

  - [x] 25.2 Write the CUDA path of `infra/modal/trainer.py` (code only, never run here)
    - `train_scene` and the `CappedDefaultStrategy` factory, with torch and gsplat imported inside the functions; assert `gsplat.__version__ == "1.5.3"`; SfM init (seeded subset when over the cap); loss 0.8 × L1 + 0.2 × (1 − SSIM); the own opacity reset at `reset_steps`; growth limited at the cap with `cap_reached_step`; the time budget through the loop driver; the train report fields of 11.7; Apache-2.0 attribution for the adapted `_grow_gs` code
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 11.2, 11.3, 11.4, 11.5, 11.7, 11.10, 11.11_

  - [x] 25.3 Write property test for the reset schedule in `tests/test_trainer.py`
    - **Property 22: Opacity resets happen exactly at the planned steps**
    - Include the example L = 15,000 → (3000, 6000, 9000, 12000)
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 11.3**

  - [x] 25.4 Write property test for the time budget in `tests/test_trainer.py`
    - **Property 23: Training stops on the time budget**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 11.4**

  - [x] 25.5 Write property test for the Gaussian cap in `tests/test_trainer.py`
    - **Property 25: Growth never passes the Gaussian cap**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 11.11**

  - [x]* 25.6 Write property test for finalised Gaussians in `tests/test_trainer.py`
    - **Property 24: Written Gaussians are finite and have unit rotations**
    - Run `scripts/check.sh`; add the devlog line
    - **Validates: Requirements 11.5, 11.10**

  - [x]* 25.7 Write unit tests for `make_plan` in `tests/test_trainer.py`
    - On a tiny synthetic `TrainingScene`: loss weights, densification end, reset steps, cap and the extent
    - Run `scripts/check.sh`; add the devlog line
    - _Requirements: 11.2, 11.7_

- [x] 26. Final checkpoint: ensure all tests pass
  - Run `scripts/check.sh` and ensure it passes, with only the `slow`, `desk_video` and `TODO-verify` pin tests skipped, each with its reason. Ask the Owner if questions arise.

- [x] 27. Real runs on the desk video
  - [x] 27.1 Run the cameras steps on the desk video on the Mac
    - Needs the Owner to supply the video path in `REVENANT_DESK_VIDEO`; if it is unset or not a regular file, stop and ask the Owner for it
    - Run `uv run revenant commit "$REVENANT_DESK_VIDEO" --name desk-01 --until cameras` with `REVENANT_APPROVED_SPEND` unset; no Modal call happens with `--until cameras`
    - Then run `uv run pytest -m desk_video` with the same variable
    - Record the result in `docs/devlog.md` as measured, naming the run `outputs/desk-01` and giving the exit code, Report status, `simulated`, selected, placed and kept image counts, and the frames and cameras seconds from `outputs/desk-01/report.json`. A failed run is recorded as measured too, with its Stage and description; do not tune settings in this task
    - Run `scripts/check.sh`
    - _Requirements: 1.2, 16.5_

  - [x]* 27.2 First approved training run (Owner only; an agent must not do this)
    - Needs `REVENANT_APPROVED_SPEND=1` set by the Owner, in the Owner's own terminal, for this run only. An agent must not set the variable, run this command or start any Modal run
    - The Owner runs `REVENANT_APPROVED_SPEND=1 uv run revenant commit "$REVENANT_DESK_VIDEO" --name desk-01`, which reuses the finished cameras step, builds the image on first use, trains, cleans and checks
    - Afterwards, record in `docs/devlog.md` as measured, naming the run id: the Report status, train, clean and check seconds, trained and cleaned Gaussian counts, the clean and check peak memory, and the image-build items from the design's Risks section that the run confirmed; replace any `TODO-verify` pin the build confirmed
    - _Requirements: 9.1, 11.1, 11.6, 13.11, 14.7_

## Notes

- Tasks marked `*` are optional and are skipped by the batch run. Required test tasks are the
  properties the Owner named (Properties 6, 11, 12, 15, 16, 17, 26, 32, 33), the tests that
  Requirement 16 and 15.8 demand (guards, skips, imports, real-binary tests, the slow and
  desk-video tests, the secret leak), the spend-gate tests (Property 19, Property 20, the run
  and Modal-module gate tests), the pin tests, and the three trainer config properties
  (22, 23, 25), which are the only CPU checks of code that runs on paid GPU time.
- Deviation from the design, at the Owner's request: a pin left as `TODO-verify` makes its
  test skip with a reason instead of fail, so `scripts/check.sh` stays green before the first
  approved build.
- The `needs_ffmpeg` and `needs_colmap` tests use clips and models of a few frames made in
  `tmp_path`, so they take seconds.
- The dependency graph is one task per wave. Every task appends to `docs/devlog.md` and runs
  the whole of `scripts/check.sh`, and the Mac has 8 GB of RAM, so tasks are not run in
  parallel.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["1.2"] },
    { "id": 2, "tasks": ["1.3"] },
    { "id": 3, "tasks": ["2.1"] },
    { "id": 4, "tasks": ["2.2"] },
    { "id": 5, "tasks": ["2.3"] },
    { "id": 6, "tasks": ["2.4"] },
    { "id": 7, "tasks": ["3.1"] },
    { "id": 8, "tasks": ["3.2"] },
    { "id": 9, "tasks": ["3.3"] },
    { "id": 10, "tasks": ["3.4"] },
    { "id": 11, "tasks": ["3.5"] },
    { "id": 12, "tasks": ["4.1"] },
    { "id": 13, "tasks": ["4.2"] },
    { "id": 14, "tasks": ["5.1"] },
    { "id": 15, "tasks": ["5.2"] },
    { "id": 16, "tasks": ["5.3"] },
    { "id": 17, "tasks": ["5.4"] },
    { "id": 18, "tasks": ["5.5"] },
    { "id": 19, "tasks": ["6.1"] },
    { "id": 20, "tasks": ["6.2"] },
    { "id": 21, "tasks": ["6.3"] },
    { "id": 22, "tasks": ["6.4"] },
    { "id": 23, "tasks": ["6.5"] },
    { "id": 24, "tasks": ["6.6"] },
    { "id": 25, "tasks": ["6.7"] },
    { "id": 26, "tasks": ["7.1"] },
    { "id": 27, "tasks": ["7.2"] },
    { "id": 28, "tasks": ["7.3"] },
    { "id": 29, "tasks": ["7.4"] },
    { "id": 30, "tasks": ["7.5"] },
    { "id": 31, "tasks": ["7.6"] },
    { "id": 32, "tasks": ["8.1"] },
    { "id": 33, "tasks": ["8.2"] },
    { "id": 34, "tasks": ["8.3"] },
    { "id": 35, "tasks": ["8.4"] },
    { "id": 36, "tasks": ["9.1"] },
    { "id": 37, "tasks": ["9.2"] },
    { "id": 38, "tasks": ["9.3"] },
    { "id": 39, "tasks": ["9.4"] },
    { "id": 40, "tasks": ["9.5"] },
    { "id": 41, "tasks": ["9.6"] },
    { "id": 42, "tasks": ["9.7"] },
    { "id": 43, "tasks": ["10.1"] },
    { "id": 44, "tasks": ["10.2"] },
    { "id": 45, "tasks": ["10.3"] },
    { "id": 46, "tasks": ["10.4"] },
    { "id": 47, "tasks": ["11.1"] },
    { "id": 48, "tasks": ["11.2"] },
    { "id": 49, "tasks": ["11.3"] },
    { "id": 50, "tasks": ["11.4"] },
    { "id": 51, "tasks": ["11.5"] },
    { "id": 52, "tasks": ["11.6"] },
    { "id": 53, "tasks": ["12.1"] },
    { "id": 54, "tasks": ["12.2"] },
    { "id": 55, "tasks": ["12.3"] },
    { "id": 56, "tasks": ["12.4"] },
    { "id": 57, "tasks": ["12.5"] },
    { "id": 58, "tasks": ["12.6"] },
    { "id": 59, "tasks": ["13.1"] },
    { "id": 60, "tasks": ["13.2"] },
    { "id": 61, "tasks": ["14"] },
    { "id": 62, "tasks": ["15.1"] },
    { "id": 63, "tasks": ["15.2"] },
    { "id": 64, "tasks": ["15.3"] },
    { "id": 65, "tasks": ["15.4"] },
    { "id": 66, "tasks": ["15.5"] },
    { "id": 67, "tasks": ["15.6"] },
    { "id": 68, "tasks": ["16.1"] },
    { "id": 69, "tasks": ["16.2"] },
    { "id": 70, "tasks": ["16.3"] },
    { "id": 71, "tasks": ["16.4"] },
    { "id": 72, "tasks": ["16.5"] },
    { "id": 73, "tasks": ["17.1"] },
    { "id": 74, "tasks": ["17.2"] },
    { "id": 75, "tasks": ["17.3"] },
    { "id": 76, "tasks": ["17.4"] },
    { "id": 77, "tasks": ["18.1"] },
    { "id": 78, "tasks": ["18.2"] },
    { "id": 79, "tasks": ["18.3"] },
    { "id": 80, "tasks": ["18.4"] },
    { "id": 81, "tasks": ["18.5"] },
    { "id": 82, "tasks": ["18.6"] },
    { "id": 83, "tasks": ["19.1"] },
    { "id": 84, "tasks": ["19.2"] },
    { "id": 85, "tasks": ["19.3"] },
    { "id": 86, "tasks": ["19.4"] },
    { "id": 87, "tasks": ["19.5"] },
    { "id": 88, "tasks": ["20.1"] },
    { "id": 89, "tasks": ["20.2"] },
    { "id": 90, "tasks": ["20.3"] },
    { "id": 91, "tasks": ["20.4"] },
    { "id": 92, "tasks": ["21"] },
    { "id": 93, "tasks": ["22.1"] },
    { "id": 94, "tasks": ["22.2"] },
    { "id": 95, "tasks": ["22.3"] },
    { "id": 96, "tasks": ["23.1"] },
    { "id": 97, "tasks": ["23.2"] },
    { "id": 98, "tasks": ["24.1"] },
    { "id": 99, "tasks": ["24.2"] },
    { "id": 100, "tasks": ["25.1"] },
    { "id": 101, "tasks": ["25.2"] },
    { "id": 102, "tasks": ["25.3"] },
    { "id": 103, "tasks": ["25.4"] },
    { "id": 104, "tasks": ["25.5"] },
    { "id": 105, "tasks": ["25.6"] },
    { "id": 106, "tasks": ["25.7"] },
    { "id": 107, "tasks": ["26"] },
    { "id": 108, "tasks": ["27.1"] },
    { "id": 109, "tasks": ["27.2"] }
  ]
}
```
