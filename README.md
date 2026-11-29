# Revenant

**Git for places.** Film a space twice and see what changed in 3D. Revenant turns phone videos into commits, aligns them in the same coordinate system, and marks changes in place. A workshop lead can use it during shift handoff to see what moved and which areas still need a look.

## Try the desk comparison

Open [web/demo/index.html](web/demo/index.html) in a browser from a local checkout to see the owner-redacted desk diff. With the local app running, choose **Explore in 3D** to orbit the edited model and jump to the changes Revenant flagged. The comparison comes from two real phone captures.

- **Red** marks regions the comparison identified as removed.
- **Green** marks candidate additions.
- **Grey** marks areas the newer capture could not verify.

In the desk run, the diff found the three documented removals. The green region is a likely false positive, and the new jar lid was missed. [Run notes](docs/devlog.md)

## Run the local app

You'll need Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), and a browser. `uv` can install Python 3.11 for this project.

```sh
git clone https://github.com/Voxelis-Org/revenant.git
cd revenant
uv sync --locked --python 3.11
uv run revenant serve
```

Open [the local app](http://127.0.0.1:8780/) to browse capture history, reports, and full 3D comparisons when you have artifacts in `outputs/`. The full 3D viewer needs WebGL and an internet connection for its pinned renderer. The large outputs and raw videos stay outside Git. With the original desk outputs, open [the full 3D desk diff](http://127.0.0.1:8780/d/test2-a/test2-b). [Web app guide](docs/web.md)

On any local diff with check sheets, choose **Review and export evidence** to inspect the original frame, use **Wipe** to compare matched renders, and download a single HTML file with the camera sheet, run provenance, and a handoff note. The file opens offline.

## Read history like git, or ask Kiro

`uv run revenant log` lists a place's commits newest first, with what changed between neighbours. `uv run revenant show test2-a..test2-b` prints the diff like `git diff --stat`: one line per removed or added region, the check sheets it appears in, and the alignment quality. Both only read `outputs/`.

Open the repo in Kiro and ask *"what changed on the desk?"*. `.kiro/settings/mcp.json` starts `revenant mcp`, a read-only MCP server that gives the agent the diff and its check sheets. Each sheet has a numbered ring where each region falls, so the agent names the removed objects instead of guessing. `/shift-handoff` writes the handoff note ([example](docs/handoff/rom-test2-b.md)). A [Kiro power](powers/revenant/) brings the same tools to other workspaces. [History and MCP guide](docs/mcp.md)

## Compare your own captures

Record two phone videos of the same place, at most 60 seconds each. Keep objects still during each capture. Walk slowly, keep the phone moving, and include overlapping views of stable surfaces and the areas you want to compare. Use a Modal account with compute access to run reconstruction and comparison. [Modal setup guide](https://modal.com/docs/guide/getting-started)

```sh
uv run modal setup
REVENANT_APPROVED_SPEND=1 uv run revenant commit before.mp4 --name shift-before
REVENANT_APPROVED_SPEND=1 uv run revenant commit after.mp4 --name shift-after
REVENANT_APPROVED_SPEND=1 uv run revenant diff shift-before shift-after --views 3
```

Each command with `REVENANT_APPROVED_SPEND=1` authorizes paid Modal compute for that command. Open [your comparison](http://127.0.0.1:8780/d/shift-before/shift-after) with the local app running. If there is too little evidence for a reliable alignment, Revenant preserves both captures and reports why it withheld the diff. [Registration and diff](docs/registration-and-diff.md)

For a room with plain walls, add `--priors walls` to both `revenant commit` commands or select **Depth + wall refinement** in the upload form. `--priors depth` uses depth estimates by themselves. Both modes add Modal work. The commit report shows which priors passed the checks and were used. [Geometry priors](docs/reconstruction-notes.md#optional-geometry-priors)

## How it was built

Revenant decodes video with FFmpeg, selects frames, reconstructs camera poses with COLMAP, and trains Gaussian splats with gsplat on Modal. A joint camera solve puts both captures in the same coordinate system. Depth renders from multiple cameras help distinguish a removal from an area the second capture left unverified. [Pipeline design](.kiro/specs/commit-pipeline/design.md)

For Kiroween's **Frankenstein** category, Revenant stitches those tools into one workflow for comparing a place over time. The repo records the Kiro development process in its [requirements](.kiro/specs/commit-pipeline/requirements.md), [task plan](.kiro/specs/commit-pipeline/tasks.md), a second spec for [reading history](.kiro/specs/place-history/), [steering](.kiro/steering/), [hooks](.kiro/hooks/), an [MCP config](.kiro/settings/mcp.json), and a [power](powers/revenant/). [Submission notes and Kiro writeup](docs/kiroween-submission.md)

Run `scripts/check.sh` for Ruff and the CPU test suite. [MIT license](LICENSE)
