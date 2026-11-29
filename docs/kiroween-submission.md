# Revenant · Kiroween 2026 submission

## Project description

A workshop lead taking over a shift can often tell something moved, but a phone video leaves them scrubbing for the right angle. Revenant gives a space a commit history. Film the space at two points in time, reconstruct each capture in 3D, and compare them from matching viewpoints. At handoff, the lead can see where an item was removed and where another look is needed.

Revenant is a Frankenstein entry. It combines FFmpeg video decoding and sharp-frame selection with COLMAP camera reconstruction, gsplat 3D Gaussian splatting, and a multi-view depth comparison. The joint camera solve lets both visits share a coordinate system. The depth comparison distinguishes observed empty space from insufficient coverage. When the captures cannot be placed together reliably, the app keeps both commits and explains why a diff is unavailable.

## Desk run results

The bundled demo uses the owner-redacted 3D diff from the November 21 Modal comparison of `test2-a` and `test2-b`. The owner removed private details in SuperSplat. The base capture ran as `20261121-083315-a0a434`, the newer capture ran as `20261120-181614-9ed048`, and the joint registration ID was `0aa11c32c3e1`. [Live demo](https://revenant.voxelis.in/) · [Try the demo locally](../README.md#try-the-desk-comparison) · [Development log](devlog.md)

| Measured in this run | Result |
| --- | ---: |
| Newer camera frames kept in the joint placement | 114 |
| Removed regions marked in the diff | 3 |
| Candidate added regions | 1 |
| Older splats marked unfilmed | 5,835 |
| Judged older splats classified as unchanged | 72.6% |

The run found three removals, an oil bottle, a box, and a booklet. The green region was likely a false positive and the jar's new lid went undetected. The metrics describe the automated comparison before redaction. The splat counts are model elements, and regions group those elements. [Registration and diff](registration-and-diff.md)

### Later wall-refinement validation

The November 29 Modal smoke run `walls-validation/20261129-140926-a0fa11` reused the saved `test2-a` camera solve. It fitted depth in 133 frames, accepted 91 planar patches across 53 frames, and used depth supervision in 68 of 80 training steps. This run exercised the new training path. The bundled comparison comes from the November 21 run above. [Geometry priors](reconstruction-notes.md#optional-geometry-priors) · [Development log](devlog.md)

## How Kiro shaped the build

- **Specs made the pipeline testable.** The requirements-first spec starts with capture limits, failure behavior, and per-stage reports. Its design defines the file contracts and correctness properties. The task plan lands each stage alongside tests before the next stage depends on it. [Requirements](../.kiro/specs/commit-pipeline/requirements.md) · [Design](../.kiro/specs/commit-pipeline/design.md) · [Tasks](../.kiro/specs/commit-pipeline/tasks.md)
- **Property-based tests exercised failure cases on CPU.** Hypothesis checks byte-exact COLMAP and PLY round trips and injects failures into atomic writes. The trainer's finalization property exposed an empty-array reshape failure before the intended diagnostic could run. The fix gives a plain error even when no Gaussian survives. [COLMAP tests](../tests/test_colmap_io.py) · [PLY tests](../tests/test_splat_ply.py) · [Atomic write tests](../tests/test_fsutil.py) · [Trainer tests](../tests/test_trainer.py) · [Development log](devlog.md)
- **Steering kept paid and local work distinct.** The steering documents encode the 8 GB development machine's constraints, the CPU-only test approach, and the explicit spend gate. Reports distinguish real runs from results produced with fakes. [Product steering](../.kiro/steering/product.md) · [Technical steering](../.kiro/steering/tech.md) · [Repository instructions](../AGENTS.md)
- **Hooks shortened the feedback loop.** Kiro's lint-on-save and pre-tool guard fired during development. One formats and checks changed Python, while the other checks shell and file-write actions for unsafe Modal commands and likely secrets. Session-start and stop hooks also left local logs. The post-task hook is configured to run the CPU suite when a spec task completes. [Hook definitions](../.kiro/hooks/) · [Hook scripts](../scripts/hooks/) · [Development log](devlog.md)
- **MCP lets Kiro's agent read a place's history.** A second spec, place-history, adds `revenant log` and `revenant show a..b`, plus `revenant mcp`, a read-only MCP server that `.kiro/settings/mcp.json` starts. The agent can ask what changed. It gets the diff's regions and the check sheets, with a numbered ring where each region falls, so it can name the removed objects instead of guessing. Auto-included steering tells the agent to keep "removed" and "unfilmed" apart. A manual `/shift-handoff` steering command writes the handoff note. A command hook re-checks the MCP contract on save, and an agent hook flags acceptance criteria that no task covers. A Kiro power in `powers/revenant` packages the server for other workspaces. [Spec](../.kiro/specs/place-history/) · [MCP guide](mcp.md) · [Example handoff note](handoff/rom-test2-b.md)

The reconstruction notes carry settings and failure modes forward from a separate experiment. The registration and diff design also credits the earlier `omnisplat` method and records which implementation changed during this project. [Reconstruction notes](reconstruction-notes.md) · [Registration and diff](registration-and-diff.md)

Voxelis-Kiroween, a separate entry for turning a single video into a shareable 3D scene, inspired camera coverage cleanup, upward capture advice, and the optional depth and wall refinement workflow. Revenant fits depth to its own COLMAP tracks, checks wall corrections in held-out views, and uses the older capture's geometry method when training the newer capture for a diff. Revenant follows a place across visits and produces change evidence and shift handoff notes. [Reconstruction notes](reconstruction-notes.md#optional-geometry-priors)

Voxelis also inspired the Walk controls and camera-path playback. Revenant's viewer uses that path to scrub the older camera solve, jump to check-sheet cameras, and keep the same viewpoint across aligned layers. [Voxelis viewer controls](https://github.com/Voxelis-Org/Voxelis-Kiroween/commit/52a6e3992822a37ad99d3b739f5719ce8142932a)

## Demo video outline · 2:35

| Time | On screen | Narration |
| --- | --- | --- |
| 0:00–0:15 | Open **Diff** with the marked removals visible. | “When one shift takes over from another, a room can't tell you what changed. Revenant gives a physical place a commit history.” |
| 0:15–0:40 | Show the recording process in a space cleared for public viewing, then show the local commit history. | “Each phone video becomes a commit. A camera solve reconstructs the route the phone took. Gaussian splats preserve the scene in 3D.” |
| 0:40–1:15 | Orbit the redacted diff, jump to a removal, and scrub between the two reviewed camera viewpoints. | “Both visits are aligned. Red marks where an object was removed. Grey means the second video left too little evidence to tell.” |
| 1:15–1:40 | Show the run evidence and, if a capture pair is cleared for public viewing, a local evidence export. | “The diff found three removals. The green patch is a likely false positive, and the new lid was missed. The owner removed private details from the demo model.” |
| 1:40–2:15 | Show the Kiro requirements, design, tasks, and one running hook or its real log. Show the empty-array trainer regression and fix. | “Kiro helped turn the workflow into staged, testable contracts. A property test found a failure before an expensive GPU run was needed.” |
| 2:15–2:35 | Return to the redacted model and show the demo URL once verified. | “The next shift can start with where to look. Try both camera viewpoints in the desk demo.” |

Use footage and audio you have permission to publish. Choose a public video title and description that distinguish the recorded real-data comparison from a live reconstruction. [Official rules](https://kiroween.devpost.com/rules)

## Submission and judging access

The clone-first evaluation path serves the bundled comparison without a Modal account. Open the redacted model, select a removed region, and try both viewpoints. To evaluate the full pipeline, use the local app or CLI with two new captures and either an NVIDIA CUDA workstation in local GPU mode or an authorized Modal account. [Local GPU mode](local.md) [Local evaluation](../README.md#try-the-desk-comparison) · [Compare your own captures](../README.md#compare-your-own-captures)

1. Submit under **Frankenstein** by **December 4, 2026 at 2:00 p.m. PST** (**December 5 at 3:30 a.m. IST**). Include the working demo URL, the public open-source GitHub repository, the project description, the Kiro writeup, and a public YouTube demo under three minutes. Keep `.kiro/` tracked at the repository root. [Official rules](https://kiroween.devpost.com/rules)
2. The demo is live at **https://revenant.voxelis.in/**: a Cloudflare Worker named `revenant` that serves only the reviewed files, on the `voxelis.in` zone like the landing page. Redeploy after changing the demo with `scripts/deploy_demo.sh` (free, needs `npx wrangler login` on the voxelis.in account). The **Publish demo** workflow can still publish the same files to GitHub Pages as a fallback. [Deploy script](../scripts/deploy_demo.sh) · [Worker config](../deploy/cloudflare/wrangler.jsonc)
3. Verify the deployed still, 3D viewer, and saved viewpoints in a signed-out browser. Keep the demo accessible through **January 29, 2027 at 1:00 p.m. PST**. [Testing requirements](https://kiroween.devpost.com/rules)
