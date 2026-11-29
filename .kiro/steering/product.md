# Product: Revenant, git for places

Revenant keeps the history of a physical place the way git keeps the history of code.
Kiroween 2026 entry, Frankenstein category: video capture, camera solving, Gaussian
splatting and change detection stitched into one tool.

## The model

| git | Revenant |
|---|---|
| repo | a place (a room, a desk, a shop front) |
| commit | one video of the place, reconstructed as a Gaussian splat `.ply` |
| first commit | the base capture; every later commit is placed in its frame |
| diff | what changed between two commits |

## The diff

- **Added** (in the newer commit only): tinted green.
- **Removed** (in the older commit only): solid red where they stood, clearly visible.
- **Unfilmed** (the newer video never looked there): grey. Never called "removed".
- Everything else: the newer commit as filmed.

A diff is only shown when the two commits line up well enough. A poor alignment
still keeps the new commit's own splat and says why there is no diff.

## Users and capture

- One person walks through a place with a phone, filming overlapping views along a slow path.
- A later video only has to show some of what stayed the same (walls, floor, furniture).
- Keep the scene still and people out of view. Insufficient camera motion or a weak solve can
  stop reconstruction with capture advice.

## Build order

1. **Reconstruction pipeline** (done): video to frames, cameras, trained splat, cleanup.
2. Registration of a second commit into the first one's frame (done).
3. Diff of two commits (done).
4. API and web app (done: `revenant serve`, then http://127.0.0.1:8780/; docs/api.md, docs/web.md).
5. Reading history (done): `revenant log` / `show`, and `revenant mcp` for Kiro's agent (docs/mcp.md).
6. Local GPU mode (done, not yet run on real footage): `revenant init` / `doctor` / `gui`, every
   step on a CUDA workstation without Modal (docs/local.md).

## Out of scope for now

Real-world scale (units are the reconstruction's own), 360° video, AI fill of
unfilmed areas, meshes, multi-user accounts.

## What "done" means

A result counts only when it came from a real run on real footage. Numbers from
synthetic tests are labelled as such; nothing is called measured that was not run.
