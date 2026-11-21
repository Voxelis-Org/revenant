# Registration and diff (build order steps 2 and 3)

`revenant diff <older> <newer>` runs on Modal and writes `outputs/_diffs/<older>__<newer>/`:
`registration.json`, `placed.json`, `diff.json`, `report.json`, and when the commits line up
`diff.ply`, `newer_aligned.ply` and `older_shown.ply`, all in the older commit's frame.
`scripts/view.py` shows it at `/d/<older>__<newer>` with Diff / Older / Newer tabs
(W A S D to move, Q / E down and up, Shift faster).

The method is the earlier work's (omnisplat `visit_register.py` and `view_changes.py`,
2026-11-18), which found test2's three removed objects with no floaters around them.

## Registration (`pipeline/register.py`, Modal `register_step`)

1. The older commit's kept grey frames and **all** of the newer commit's grey frames go into
   one COLMAP database, one camera per commit.
2. Pairs: sequential inside each commit (overlap 10) plus a 50 x 50 grid across the two.
3. Joint solve with the incremental `mapper` first. `global_mapper` is the fallback: on
   test2 it bent the joint solve (112 % camera-path error).
4. Two robust similarity fits of the camera centres: joint -> older and joint -> newer.
   Trimming drops misplaced runs of cameras. test2-b's own solve put 15 of its 88 cameras
   about 12 units off.
5. The gate: at least 20 images of each commit in the joint solve, 30 % of the newer
   commit's images, 60 % of the cameras agreeing, and an RMS fit error of at most 2 % of the
   scene size. The reasons are written out in plain words.

## Placing the newer commit (`pipeline/place.py`)

The newer commit is trained again in the older frame, on the joint solve's poses: its images
are cut out of the joint model, checked (largest group tied by 30 shared points), undistorted
from the colour frames and moved with the joint -> older similarity (Modal `train_placed` on
an H100, then the usual cleanup in `clean_placed`). Its own solve's misplaced cameras never
reach this splat. The joint solve and this training are reused while both commits' run ids
(and the train settings) stay the same; `--redo-registration` redoes both.

## Diff (`pipeline/diff.py`, Modal `diff_step` on an A10)

1. Fine alignment: trimmed ICP of the solid (opacity > 0.7) Gaussian centres inside the
   filmed box, radius from 1.5 % to 0.1 % of the box; kept only when it lowers the distance.
2. Every Gaussian is projected into up to 150 views per commit, against gsplat depth renders
   at 640 px (pixels covered under 60 % give no evidence).
   - **Real**: within 2 % depth of its own render in 2 of its own views; else a floater.
   - **Gone**: the other commit's floater-free render lies 3 % beyond it in 3 views and 70 %
     of the views that judged it (views where it was hidden do not judge).
   - **Unfilmed**: fewer than 2 views of the other commit judged it.
3. Gone Gaussians are grouped (400 cells along the box, joined within 2 cells); a group needs
   1,000 of them, then its loosely gone neighbours join so the whole object is marked; slivers
   are dropped.
4. **Floaters** (not real, and 8 % in front of their own floater-free render in 3 views and
   70 % of them) are left out of all three splats shown.
5. Shown: the newer commit as filmed; **added** parts tinted green (70 %); **removed** parts of
   the older commit solid red (70 % tint, opacity raised as if drawn twice); **unfilmed** older
   parts grey.
6. **No diff** when under 50 % of the older surface the newer video judged looks the same.

## Measured on test2

See `docs/devlog.md` for the runs. The 2026-11-20 method (CPU z-buffer of centres, distance
and colour votes, pale ghosts) gave 5,739 added, 27,321 removed and 79,963 unfilmed splats
with streaky splats around them; it was replaced on 2026-11-21.
