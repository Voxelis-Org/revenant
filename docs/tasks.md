# Revenant quality plan (2026-12-01 → 2026-12-04)

Goal: within 3-4 days, Revenant turns a real phone walk-through into a splat that looks as good as
omnisplat's, and its diff marks the documented changes in at least two real before/after pairs.
Progress: [x] = code done and tested on CPU; each task's acceptance still needs its Modal run. Every result below that is called "measured" comes from the
2026-12-01 `kiosync` batch (`outputs/footage-kiosync-20261201/`, devlog lines of that day).

## 1. What went wrong: footage or pipeline?

Both. The test clips were a poor choice, and the pipeline has real gaps that omnisplat and Voxelis
have already solved.

### Footage (wrong clips for a showcase)

| Pair | Length | Resolution | Frames kept | Verdict |
|---|---|---|---|---|
| Furnished room (SceneDiff) | 9 s / 11 s | 1080p | 21 / 45 | too short; one-directional |
| Kitchen (SceneDiff) | 12 s / 25 s | **720p** | 31 / 99 | too short, low resolution |
| Corridor Right | 50 s / 50 s | phone | 76 / 70 of 150 | good clip; the camera solve split it (pipeline) |
| Tabletop, retail shelf | 5-8 s | — | 14/21, 11/28 | too short |

- `START HERE.txt` describes the SceneDiff pairs as *"shorter or more one-directional captures
  ... useful for testing how the pipeline handles limited overlap"*. They are stress tests, not
  demo footage. In the furnished room only 34% of the before splat was seen again by the after
  cameras (`seen_again_share` 0.34).
- Several SceneDiff changes are small objects (wallet, hairbrush, pen, candy) or changes in
  appearance only (curtains). Revenant's diff only tests geometry and ignores groups under 1,000
  Gaussians, so it cannot see these by design.
- Better clips are already on disk and were never run: **ReScan lounge** (59 s each, every
  frame kept, about 10 m room, chairs and tables moved), **Bedroom A** (56 s / 55 s, four
  documented changes, plus a B route for a no-change test) and **Corridor Right** (50 s each).

### Pipeline (real defects, measured on the same runs)

1. **Too few frames from short clips.** `FrameSettings.windows_per_second = 4` yields 37 frames
   from a 9 s clip. Omnisplat spreads `max_frames` (150-200) across the clip
   (`pipeline.plan_fps`), so the same clip would give about 150 frames. This is the biggest single
   cause of the blurry splats.
2. **Thin training recipe.** Revenant trains with MCMC only, starting from a sparse SfM point
   cloud of 3-5k points (furnished-room-before: 3,288 points from 21 images). Both reference
   projects add more, as listed below.

   | | Revenant default | omnisplat site jobs (`SITE_TRAIN_OPTIONS`) | Voxelis `config.toml [train]` |
   |---|---|---|---|
   | Depth priors (MoGe-2) | off (`--priors` opt-in) | on, plus plain-wall refinement | on |
   | Per-image exposure | off | `exposure_lr` 0.001 | 0.001 |
   | erank regularizer | off | 0.01 | 0.01 |
   | Normal / depth-normal loss | off | `normal_every` 4 | 0.05 / 0.05, every 4 |
   | Dense starting points | SfM only | `dense_init` option | backproject up to 500k |
   | Fused SSIM | no | yes | — |
   | Splat cap (default preset) | 1M | by run length | 2M |
   | Held-out quality score | none | `holdout_every` (PSNR) | — |

   Without exposure correction, auto-exposure changes on a phone turn into floaters and colour
   blotches. Without depth priors, plain walls and floors come out fuzzy. The diff code already
   notes this (`DiffSettings` comment: *"our splats have no depth priors"*).
3. **The camera solve fragments walk-throughs.** kitchen-before was split into groups of 31 and 17
   images, and corridor-after kept only 70 of 150 (47%, under the 50% floor), so the whole pair
   failed. Revenant uses `sequential_overlap` 15. Omnisplat's quality preset uses 25, and Revenant
   has no loop closure or retry when the solve splits.
4. **The diff only works under narrow conditions.** It was tuned on one desk pair with 69% overlap
   (devlog 2026-11-20/21). In the furnished room the fine alignment still had to move the after
   scene by 0.4-0.57 units (about 10% of a 6-unit scene) after registration. It ignores groups
   under 1,000 Gaussians, does not compare colour, and its box spanned about 42 units because of
   floaters, so its grouping grid was coarse.
5. **The camera image is not portable.** The conda-forge COLMAP 4.2.1 build failed its version check
   on some Modal CPU workers ("COLMAP 4.2.1 is required; found none") and worked on others. A
   source-built image from Voxelis's recipe worked on every camera job
   (`outputs/footage-kiosync-20261201/_runner/`).
6. **There is no quality number.** "Looks bad" is the only signal. Without a held-out PSNR/SSIM per
   commit, settings cannot be compared.

## 2. Plan by day

Rules for every task: one devlog line (`measured | tested on CPU | not run`), `scripts/check.sh`
green before merging, Modal runs only with `REVENANT_APPROVED_SPEND=1` inline, paid runs named in
the devlog. Port code from omnisplat and Voxelis (both written by us) rather than inventing it.
Note where each piece came from.

### Day 1 — unblock and measure (cheap)

- [x] **T1 Portable camera image.** Replace the conda-forge COLMAP in `infra/modal/app.py`
      `cameras_image` with a source build of 4.2.1 that is portable (no `-march=native`; same recipe as
      `outputs/footage-kiosync-20261201/_runner/voxelis_modal.py`). Keep ffmpeg. Acceptance: `colmap -h`
      reports 4.2.1 on 5 separate cold containers; existing tests pass. *(about 1 h; one CPU image
      build)*
- [x] **T2 Spread frames over short clips.** In `pipeline/frame_select.py`, choose the window count as
      `min(frame_cap, duration × fps_cap)` with an fps cap of 15 (the sharpest frame per window still
      wins), so a 9 s clip gives about 135 windows instead of 37. Long clips are unchanged (capped at
      150). Add a `quality` frame preset of 200. Tests: window counts for 5 s, 9 s, 60 s and
      300 s clips. *(about 1 h)*
- [x] **T3 Wider overlap and a retry when the solve splits.** `sequential_overlap` 15 → 25 (omnisplat's
      quality value). When `solve_check` finds more than one group, or keeps under 60% of frames,
      rerun once with the incremental `mapper` before failing, and keep the better result. Report
      both attempts in `cameras.json`. Acceptance: corridor-after keeps ≥ 75% of frames, and
      kitchen-before forms one group (measured). *(Corridor after_Right missed the target with
      71/150 in the default preset and 95/200 in the quality preset. Both runs stayed below the
      50% camera gate.)*
- [x] **T4 Held-out score.** Port omnisplat's `holdout_every` (every 8th image is left out of training
      and scored at the end) into `infra/modal/trainer.py`. Record PSNR, SSIM and the held-out count
      in `train.json` and in the commit page. Turn it off for the final production run, or retrain on
      all images after scoring. *(about 2 h)*
- [ ] **T5 Baseline on good footage.** Run `commit` for **Bedroom A before/after** and **ReScan lounge
      before/after** with T1-T4 only (old training recipe). Save the PSNR, the view sheets and a
      SuperSplat screenshot as the baseline. *(Four Modal baselines and twelve held-out sheets
      saved. SuperSplat screenshots are still open.)* [Measured scores](reconstruction-notes.md#december-1-held-out-measurements)

### Day 2 — training quality (the "dogwater splats" fix)

Port in this order and measure each against the T5 baseline on one scene (Bedroom A before), so a
setting that hurts can be dropped:

- [x] **T6 Per-image exposure** (`exposure_lr` 0.001), from omnisplat `gsplat_trainer.py`.
- [x] **T7 erank regularizer** (0.01, starting at about 23% of the run), from omnisplat / Voxelis.
- [ ] **T8 Depth priors on by default** (`--priors depth` becomes the default; `--priors none`
      remains). The MoGe-2 code already exists (`infra/modal/geometry.py`); it was only opt-in.
- [x] **T9 Dense starting points.** Backproject the calibrated depth into up to 500k starting
      Gaussians (Voxelis `train/backproject.py`, share 1/3). Biggest effect when the SfM cloud is under
      10k points.
- [x] **T10 Normal and depth-normal loss** (0.05, every 4 steps, from step 3000), plus fused SSIM.
      *(Modal smoke on Bedroom A before completed both loss paths, with 15 and 47 updates in 80
      steps. Both losses remain opt-in pending a quality comparison. Fused SSIM fell back to
      conv2d because the image lacks the extension, rahul-goel/fused-ssim at 1272e21.)*
- [x] **T11 Presets.** `default` = 15k steps, 2M cap. `quality` = 30k steps, 3M cap (Voxelis
      values). Expose the preset as `revenant commit --preset`. *(Built 2026-12-01 as fast / default /
      quality = frames 120/150/200, steps 7k/15k/30k, MCMC cap 1M/1M/2M; `--train-option` wins.)*
- [ ] **T12 Acceptance.** Bedroom A before: held-out PSNR at least 2 dB over baseline, no colour
      blotches on walls, and an owner side-by-side check in SuperSplat against omnisplat's splat of
      the same clip (run it once through omnisplat for the reference). *(The four matched Revenant
      variants missed the 2 dB target. The held-out sheets show blotches with exposure and erank.)*

### Day 3 — diff that finds real changes

- [ ] **T13 Matched geometry on both sides.** Both commits of a diff must use the same prior mode
      (already supported; make it the default with T8). Retrain the bedroom and lounge pairs.
      *(The December 1 bedroom and lounge runs used matching SfM geometry. The integrated branch
      made depth opt-in after the quality comparison.)*
- [x] **T14 Tighter box.** Build the diff box from the cleaned splats' 2-98% extent of
      *multi-view* Gaussians, not from SfM points plus padding. This makes the 400-cell grid about 5×
      finer.
- [x] **T15 Cluster size relative to the scene.** Replace the fixed `min_cluster` 1000 with a
      physical minimum size (for example ≥ 0.5% of the box diagonal and ≥ 150 Gaussians), so a
      backpack or a bag counts and a sliver does not. *(Built as `min_cluster_floor` / `min_region_share`,
      off by default until tuned from `candidates` on the bedroom pair.)*
- [x] **T16 Colour evidence.** For Gaussians the depth test calls "same", also compare the newer
      render's colour against the older render from the older cameras (a robust Lab difference over
      ≥ 3 views). Mark the result as "changed appearance" (a third tint). This covers curtains and
      posters.
- [x] **T17 Registration guard.** If the fine alignment needs to move the scene more than 3% of the
      box or turn it more than 2°, report "registration uncertain" instead of a confident empty
      diff, and say so in the UI.
- [ ] **T18 Acceptance on real pairs.** Bedroom A: the duffel bag (added), the jug (removed) and the
      backpack (moved) each appear as regions. Corridor Right: the suitcase and chair (removed). ReScan
      lounge: at least one moved chair. No-change controls: Bedroom before_A vs before_B, and corridor
      before_Left vs before_Right, give 0 regions. Check against the documented changes in
      `START HERE.txt`. *(about 3 placed trainings + CPU diffs)*

### Day 4 — buffer, viewer, write-up

- [x] **T19 `.sog` viewing copy.** Port omnisplat `splat_view.py` (splat-transform) so each commit
      also gets `clean.sog` for the web viewer, so the browser doesn't have to load a 200 MB PLY.
      *(Modal clean image built after fixing the converter's version check. The Bedroom A smoke
      produced a 3.7 MB SOG from its 78.2 MB PLY, and the saved room diffs also produced SOGs.
      Spark 2.4.0 browser review is still open.)*
- [ ] **T20 Run the SceneDiff set again as a stress test only** *(code part done 2026-12-01: advice
      under 15 s and under 60 solved frames; the re-run is a paid batch)*, and report a pass/fail table. Short
      clips should now fail early with clear capture advice rather than produce bad splats: add a
      minimum length or coverage warning (for example under 15 s, or under 60 kept frames).
      *(2026-12-01 stress runs, measured: every clip under 15 s gets the short-clip advice.
      Solved: furnished 80/140 and 150/150, hallway 98/98 and 148/148, kitchen 150/150 and 150/150,
      storage-before 150/150, tabletop 96/96 and 64/80. Failed early with advice: shelf-before
      (2/106). Furnished diff: 1 added region on bare floor, likely false; the bag and ladder were
      not found. Storage-after and shelf-after not run: clips missing.)*
- [ ] **T21 Docs.** *(Defaults and README capture advice done 2026-12-01; the measured numbers wait
      for T5, T12 and T18.)* `docs/reconstruction-notes.md` and `docs/registration-and-diff.md` (new defaults,
      measured numbers), README capture advice, devlog. Refresh the public demo only if the owner asks.

### Day 5 — white walls from Voxelis-Kiroween (added 2026-12-01)

Voxelis merged its full walls step on 2026-12-01 (PR #22, `splatpipe/walls/`). Revenant's
`--priors walls` was ported from its 29 Nov branch (`fd1cd07`) and had none of the cross-frame
stages that came after.

- [x] **T22 Cross-frame wall stages.** Port the Voxelis stages after the patch search
      (`pipeline/walls_crossframe.py`), with Voxelis's numbers in `WallSettings`:
      - fuse each trusted frame with its trusted neighbours (median ln z, within 10 %);
      - build robust world planes from 3 or more frames;
      - correct every frame from its trusted neighbours' agreeing depth and fill holes;
      - flatten planar regions onto a world plane (within 10° and 3 %, for 90 % of the region);
      - despeckle (5 × 5);
      - keep the plain depth prior when a frame sits more than 3 % off its own camera-solve
        points, or, for an untrusted frame, has a median error above 10 %.

      Trusted means the patch search accepted at least one patch there. *(tested on CPU)*
- [ ] **T23 Measure walls on real footage.** Train Bedroom A before with `--priors depth` and
      `--priors walls` from the same solve. Compare held-out PSNR and the plain walls in SuperSplat,
      and record changed frames, world planes and depth-prior fallbacks from `train.json`.
      *(2 H100 runs + 1 CPU walls pass)*
- [ ] **T24 Per-frame bas-relief solve.** Port Voxelis's four-number (a, b, c, d) change per frame,
      scored by cross-correlation tables over 32 sources, with its halves and tile self-check.
      Also port its facet refits and its projection and plane-registration fallbacks for failed
      frames. This would replace the patch search as the trust signal. Large: about 5,000 lines
      in Voxelis. Do it only if T23 shows the patch search trusts too few frames.
- [ ] **T25 Reuse depth priors across jobs.** Like Voxelis's "start a job from an earlier job's
      frames, cameras and depth": reuse `geometry/depth.npz` when a retrain or a placement uses the
      same scene, so only the walls pass and training run again.

## 3. Order if time runs short

Must have: T1, T2, T3, T5, T6, T8, T9, T13, T15, T18 (bedroom only).
Cut first: T10, T16, T19, T20. T11 can be a constant change without the CLI flag.

## 4. Risks

- **Short clips stay weak.** Even with T2, a 9 s one-directional clip has little parallax. This is
  expected; T20 makes it a clear failure.
- **Depth priors can bend geometry** when MoGe-2 misreads glass or mirrors. Fall back to `--priors
  none` for those scenes and note it in the report.
- **Modal capacity.** H100 and H200 workers were preempted once in this batch. Four orphaned
  trainings were stopped by hand on 2026-12-01. The CLI handles SIGTERM and SIGHUP like Ctrl-C,
  giving the Modal SDK time to disconnect. A retry can reuse finished training with matching
  settings, including after repeated download failures. It keeps a local download if its hash
  still matches the Modal report. Cleanup and validation then run again. A retry can also download
  a complete camera solve for the same video and frame cap. Interruption and retries were tested
  on CPU with fakes. Live Modal shutdown is unverified.
- **Diff threshold overfitting.** Tune on Bedroom A only, then check without retuning on Corridor
  and the lounge, and keep the no-change controls in every run.

## 5. Spend estimate (not measured)

About 20 H100 trainings of 5-15 min each plus CPU solves and diffs. Each run is recorded in the
devlog with its app id.
