# Registration and diff (build order steps 2 and 3)

With two completed commits, run the comparison and request matched-camera check sheets.

```sh
REVENANT_APPROVED_SPEND=1 uv run revenant diff shift-before shift-after --views 3   # Modal
revenant diff shift-before shift-after --views 3                                    # in a local project
```

The job runs on Modal, or on the workstation's GPU in a local project or with `--local`. It writes
`registration.json`, `diff.json`, and `report.json` under `outputs/_diffs/<older>__<newer>/`
(`.revenant/outputs/_diffs/` in a local project). [Local GPU mode](local.md) A successful comparison adds `placed.json`, `diff.ply`,
`newer_aligned.ply`, and `older_shown.ply` in the older commit's coordinate frame. `--views N`
requests PNG check sheets in `views/` after the comparison succeeds. The report lists the sheets
made available by the current run.

Open `/d/<older>/<newer>` in the local app to switch between **Diff**, **Older**, and **Newer**.
Choose **Review and export evidence** when sheets are available. `revenant show <older>..<newer>`
reads the summary and region list from disk. The legacy `scripts/view.py` uses
`/d/<older>__<newer>`. [Web app](web.md) · [History and MCP](mcp.md)

When you filmed the older state twice, you can use the second recording to check geometric changes.
Commit that recording as its own capture and align it with the older commit by running
`revenant diff <older> <repeat>` on the same backend. Then run
`revenant diff <older> <newer> --repeat-before <repeat>`. A removed candidate is suppressed when
the repeat sees past it, and an added candidate is suppressed when the repeat already sees it on
the surface. Occluded or uncovered points cast no vote. The comparison report
records the repeat's run and the number of candidate Gaussians it contradicted.

The joint solve and rendered-depth comparison build on methods from `omnisplat`
(`visit_register.py` and `view_changes.py`, November 18, 2026). [Reconstruction notes](reconstruction-notes.md)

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
an H100, then the usual cleanup in `clean_placed`). The train step uses the geometry mode recorded
as `used` by the older commit. For example, if an older commit requested walls and fell back to
depth, the aligned comparison uses depth. If the newer placement cannot use the matching mode,
the comparison reports `no_diff` and keeps both standalone commits. [Geometry priors](reconstruction-notes.md#optional-geometry-priors)

The joint solve is reused for the same pair of commit runs. Its trained splat is reused while the
placement and train settings match. `--redo-registration` recomputes both.

## Diff (`pipeline/diff.py`, Modal `diff_step` on an A10)

The December 1 Modal runs exercised the box clip, alignment check and colour evidence on real
bedroom and lounge footage. The optional physical cluster floor stayed off. Its thresholds are
proposed and tested on CPU. The real comparisons still missed some documented changes and
reported regions on a no-change control. [December 1 results](#measured-on-december-1-bedroom-and-lounge)

1. The filmed box: 2-98 % of both commits' SfM points grown by 10 %, then clipped to the
   cameras' own box grown by 2x the median point-to-camera distance (2026-12-01; points seen
   through a window had stretched the furnished-room box to 42 units around a 6-unit room).
   Fine alignment: trimmed ICP of the solid (opacity > 0.7) Gaussian centres inside the
   filmed box, radius from 1.5 % to 0.1 % of the box; kept only when it lowers the distance. A
   fine alignment that moves the newer splat over 3 % of the box or turns it over 2° sets
   `alignment_uncertain` in `diff.json`, and the CLI warns that the diff may miss or invent
   changes.
2. Every Gaussian is projected into up to 150 views per commit, against gsplat depth renders
   at 640 px (pixels covered under 60 % give no evidence).
   - **On the surface**: within 2 % depth of its own render in at least 2 of its own views.
   - **Gone**: the other commit's floater-free render lies over 5 % beyond it in at least 3 views
     and 70 % of the views that judged it. Views where it was hidden give no evidence.
   - **Unfilmed**: fewer than 2 views of the other commit judged it.
3. Gone Gaussians are grouped (400 cells along the box, joined within 2 cells); a group needs
   1,000 of them, then its loosely gone neighbours join so the whole object is marked; slivers
   are dropped. Optional physical floor (T15, off by default; tested on CPU): with
   `min_cluster_floor` set (the plan proposes 150), a smaller group also counts when its
   2-98 % box diagonal is at least `min_region_share` (0.5 %) of the diff box's diagonal, so a bag
   counts and a dense speck does not. `diff.json` `candidates` lists, per kind, the eight largest
   groups (`largest_groups`) with their extents as a share of the box diagonal
   (`largest_group_extents`) and how many groups the floor admitted (`floor_groups`): tune the
   two numbers from those on real pairs before turning the floor on.
4. **Changed appearance** (T16; proposed thresholds): newer Gaussians the
   depth test calls the same are rendered by both commits' floater-free splats from both videos'
   cameras. Where one lies within 3 % depth of both rendered surfaces, the two colours (5x5 box
   blur, alpha divided out) are matched by one gain per channel per view (exposure and white
   balance), then compared as a Lab distance with lightness at half weight. Over 20 in at least 3
   views and 70 % of the views that compared it: changed appearance, grouped like gone Gaussians.
   `colour_check=False` turns it off. Counts, regions and candidates are under `appearance` in
   `diff.json`; this costs two extra renders per view of both videos.
5. **Floaters** (not real, and 8 % in front of their own floater-free render in 3 views and
   70 % of them) are left out of all three splats shown.
6. Shown: the newer commit as filmed; **added** parts tinted green (70 %); parts of **changed
   appearance** tinted amber (70 %); **removed** parts of the older commit solid red (70 % tint,
   opacity raised as if drawn twice); **unfilmed** older parts grey. `diff.ply`'s `change` column
   holds the label (1 same, 2 added, 3 removed, 4 appearance, 5 unfilmed).
7. **No diff** when under 50 % of the judged older surface looks the same. The CLI writes the
   reason to `report.json` and exits 1. The local app keeps the two captures accessible.

## Measured on December 1 bedroom and lounge

The comparisons below reused the saved joint placements in the Modal `kiosync` workspace. The
older capture and the newer placement used SfM geometry. Region counts are ordered added,
removed, and changed appearance.

| Comparison | Regions | What the checks found |
|---|---:|---|
| Bedroom A before → after (`ap-GU5ecvjJVZmxkkjzy9LQPA`) | 1 / 2 / 0 | Marked the removed jug and a haze cloud. Missed the duffel bag and did not establish the backpack move. |
| Bedroom before A → before B (`ap-NzqZ17fcz8SZ2TEMkotFJa`) | 1 / 1 / 0 | False regions at a desk edge and in the same haze cloud. The documented capture states are identical. |
| ReScan lounge before → after (`ap-bkCDzceKSQ8nQmzdZ364au`) | 7 / 7 / 0 | Marked regions across the rearranged chairs and tables. 70% of the judged older surface matched. |

The bedroom comparison saw 95% of the older surface again. Fine alignment rotated the splat
0.26°, inside the 2° warning threshold. Each pair produced three SOG files. The bedroom diff was
4.7 MB in SOG, 45.1× smaller than its PLY. The integrated `quality-day1` branch later used the
independent repeat capture in app `ap-9SolSBIhWIid2OXOxIsGC5` and kept only the jug region. Its
unfiltered run is preserved under `outputs/quality-20261201/_experiments/bedroom-baseline/`.
The duffel bag stayed undetected. [Run notes](devlog.md)

## Measured on test2

The November 21 Modal comparison of `test2-a` and `test2-b` kept 114 newer camera frames in the
joint placement. It flagged three removed regions and one added region (the face-wash box, which had been
moved a little), marked 5,835 older splats unfilmed, and missed the jar lid change. The checked-in demo comes from that run after
review. The November 29 wall-refinement smoke run reused the desk camera solve and
verified depth-supervised training. [Run IDs and results](kiroween-submission.md#desk-run-results)
