# Revenant

**Git for places.** Film a space twice and see what changed in 3D. Revenant turns phone videos into commits, aligns them in the same coordinate system, and marks where things appeared, disappeared, or still need a look. It is built for workflows like workshop shift handoff. **Kiroween 2026 · Frankenstein**

## Try the desk comparison

The checkout includes a redacted comparison from two real phone captures. You'll need Git, `uv`, and a browser. `uv` can install Python 3.11. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
git clone https://github.com/Voxelis-Org/revenant.git
cd revenant
uv sync --locked --python 3.11
uv run revenant serve
```

Open the desk demo, then choose **Explore in 3D**. Orbit the desk, click a flagged region to jump to it, or switch between the two saved camera viewpoints. The demo and still are available without a Modal account. The 3D viewer needs WebGL and an internet connection for its pinned renderer. [Open the local desk demo](http://127.0.0.1:8780/demo/index.html)

![Redacted desk diff with removed regions highlighted in red](web/demo/assets/desk-diff-redacted.jpg)


**Red** marks candidate removals, **green** marks candidate additions, and **grey** marks areas with too little coverage to judge. The November 21 Modal run found three removals. The green patch on the face-wash box is a likely false positive, and the jar's new lid was missed. The bundled model is the owner-redacted diff. The full app shows the capture history and evidence for the runs in your local `outputs/` directory. [Run evidence](docs/kiroween-submission.md#desk-run-results) · [Local app](http://127.0.0.1:8780/)

## Compare your own captures

Record two phone videos of the same place, at most 60 seconds each. Keep the scene still during each take. Move the phone slowly and include overlapping views of stable surfaces and the areas you want to compare. Use a Modal account with compute access. [Modal setup guide](https://modal.com/docs/guide/getting-started)

```sh
uv run modal setup
REVENANT_APPROVED_SPEND=1 uv run revenant commit before.mp4 --name shift-before
REVENANT_APPROVED_SPEND=1 uv run revenant commit after.mp4 --name shift-after
REVENANT_APPROVED_SPEND=1 uv run revenant diff shift-before shift-after --views 3
```

Each inline `REVENANT_APPROVED_SPEND=1` authorizes paid Modal compute for that command. With the local app running, open the comparison. If alignment or change evidence falls below the required checks, Revenant preserves both captures and records the reason as `no_diff`. [Open your comparison](http://127.0.0.1:8780/d/shift-before/shift-after) · [Registration and diff](docs/registration-and-diff.md)

Choose a reconstruction mode on each commit. For diffs, Revenant trains the newer aligned model with the mode the older commit actually used.

| CLI flag | Upload form | Training geometry |
| --- | --- | --- |
| `--priors none` (default) | Standard | Starts from COLMAP points |
| `--priors depth` | Depth priors | Calibrates MoGe-2 depth to observed COLMAP points |
| `--priors walls` | Depth + wall refinement | Tests planar depth corrections across separate camera views |

Depth and wall refinement add Modal work. The commit report records the mode used and explains any fallback. To upload from the browser, stop the viewing server and start it with `REVENANT_APPROVED_SPEND=1 uv run revenant serve`. Create a place and choose **Add a commit**. With the follow-up option selected, a successful capture queues a diff against the previous commit when a job slot is available. [Geometry priors](docs/reconstruction-notes.md#optional-geometry-priors) · [Web app guide](docs/web.md)

## Review evidence and read history

Open a local diff with check sheets and choose **Review and export evidence**. **Wipe** compares matched renders. **Download evidence** saves a single offline HTML file with the selected sheet, run provenance, and a handoff note. Source footage, full splats, and local check sheets are stored outside Git. [Evidence and controls](docs/web.md)

```sh
uv run revenant log
uv run revenant show shift-after
uv run revenant show shift-before..shift-after
```

After using the CLI, create a place in the web app and select the finished commits to include them in `log`. `show` reads a commit or prints a region-by-region diff with alignment and check-sheet references. In Kiro, ask what changed in a place you have created. The workspace MCP server reads local reports and can send numbered check sheets. `/shift-handoff` drafts the handoff note, and the Kiro power makes the tools available in other workspaces. [History and MCP guide](docs/mcp.md) · [Example handoff](docs/handoff/rom-test2-b.md) · [Kiro power](powers/revenant/)

## How it was built

Revenant decodes video with FFmpeg, selects frames, reconstructs camera poses with COLMAP, and trains Gaussian splats with gsplat on Modal. A joint camera solve puts both captures in the same coordinate system. Depth renders from multiple cameras help distinguish a removal from an area the second capture left unverified. [Pipeline design](.kiro/specs/commit-pipeline/design.md)

For Kiroween's **Frankenstein** category, Revenant stitches those tools into one workflow for comparing a place over time. The repo records the Kiro development process in its [requirements](.kiro/specs/commit-pipeline/requirements.md), [task plan](.kiro/specs/commit-pipeline/tasks.md), a second spec for [reading history](.kiro/specs/place-history/), [steering](.kiro/steering/), [hooks](.kiro/hooks/), an [MCP config](.kiro/settings/mcp.json), and a [power](powers/revenant/). [Submission notes and Kiro writeup](docs/kiroween-submission.md)

Run `scripts/check.sh` for Ruff and the CPU test suite. [HTTP API](docs/api.md) · [Development log](docs/devlog.md) · [MIT license](LICENSE)
