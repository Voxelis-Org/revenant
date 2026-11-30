# Revenant

**Git for places.** Film a space twice and see what changed in 3D. Revenant turns phone videos into commits, aligns them in the same coordinate system, and marks where things appeared, disappeared, or still need a look. It is built for workflows like workshop shift handoff. Reconstruction runs on your own NVIDIA GPU or on Modal. **Kiroween 2026 · Frankenstein**

## Try the desk comparison

**Live demo: [revenant.voxelis.in](https://revenant.voxelis.in/)**, a comparison from two real phone captures, in any browser with WebGL. To run it from a checkout instead, you'll need Git, `uv`, and a browser. `uv` can install Python 3.11. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
git clone https://github.com/Voxelis-Org/revenant.git
cd revenant
uv sync --locked --python 3.11
uv run revenant serve
```

Open the desk demo, then choose **Explore in 3D**. Orbit the desk, use **Walk** to look around from inside the scene, or select **Play viewpoints** to move between the two reviewed camera positions. Click a flagged region to jump to it. The demo and still are available without a Modal account. The 3D viewer needs WebGL and an internet connection for its pinned renderer. [Open the live demo](https://revenant.voxelis.in/) · [Local copy, while `revenant serve` runs](http://127.0.0.1:8780/demo/index.html)

![Desk diff with removed regions highlighted in red](web/demo/assets/desk-diff-redacted.jpg)


**Red** marks candidate removals, **green** marks candidate additions, and **grey** marks areas with too little coverage to judge. Diffs made from 2026-12-01 on can also mark **amber**: the same shape with a new colour, such as a swapped poster (thresholds not yet measured). The November 21 Modal run found three removals, and marks the face-wash box green where it was moved. The full app shows the capture history and evidence for the runs in your local `outputs/` directory, or in `.revenant/outputs/` for a local project. [Run evidence](docs/kiroween-submission.md#desk-run-results) · [Local app](http://127.0.0.1:8780/)

## Compare your own captures

Record two phone videos of the same place, ideally 30-60 seconds each (60 s is the limit). Clips under 15 s, or that solve fewer than 60 frames, get capture advice: they tend to give blurry, one-sided splats. Keep the scene still during each take. Walk a slow path that circles back over the same area, and include overlapping views of stable surfaces and the areas you want to compare. Then process them on your own GPU or on Modal. Both backends run the same pipeline, write the same reports, and open in the same web app.

### Local GPU

A local project works like a Git repository: `revenant init` marks a folder, and every command run inside it uses that project's history and the workstation's GPU. No Modal account or spend approval is needed. Local mode needs x86-64 Linux or WSL2 with an NVIDIA GPU that supports CUDA 12.4, plus FFmpeg and COLMAP 4.2.1. It doesn't run on macOS. [Local setup and hardware requirements](docs/local.md)

```sh
uv sync --locked --python 3.11 --extra local
source .venv/bin/activate
revenant init ~/captures/workshop     # like `git init`
cd ~/captures/workshop
revenant doctor                       # checks FFmpeg, COLMAP, and a tiny CUDA training run
revenant commit before.mp4 --name before
revenant commit after.mp4 --name after
revenant diff before after --views 3
revenant log                          # like `git log`
revenant show before..after           # like `git show`
revenant gui                          # opens the project in your browser
```

| Command | Git equivalent | What it does |
| --- | --- | --- |
| `revenant init [dir] [--name place]` | `git init` | Creates a Git-ignored `.revenant/` folder with the project settings and results |
| `revenant commit <video> --name <name>` | `git commit` | Turns one video into a commit and adds it to the project's place |
| `revenant diff <older> <newer>` | `git diff` | Aligns the two commits and marks additions, removals, and unfilmed areas |
| `revenant log`, `revenant show <commit>` or `<older>..<newer>` | `git log`, `git show` | Reads history without starting jobs |
| `revenant fsck` | `git fsck` | Checks the results folder for broken or stray files |
| `revenant gui`, `revenant serve` | | Starts the web app on 127.0.0.1, with or without opening a browser |

Commands also work from a subfolder of the project. Because `.revenant/` ignores itself, you can run `git init` in the same folder to version your notes or scripts. In the browser, open the place, choose a video under **Add a commit**, and select **Reconstruct locally**. The **Jobs** page shows live logs. Outside a project, `commit`, `diff`, `serve`, and `gui` use Modal unless you pass `--local`.

### Modal

Use a Modal account with compute access. [Modal setup guide](https://modal.com/docs/guide/getting-started)

```sh
uv run modal setup
REVENANT_APPROVED_SPEND=1 uv run revenant commit before.mp4 --name shift-before
REVENANT_APPROVED_SPEND=1 uv run revenant commit after.mp4 --name shift-after
REVENANT_APPROVED_SPEND=1 uv run revenant diff shift-before shift-after --views 3
```

Each inline `REVENANT_APPROVED_SPEND=1` authorizes paid Modal compute for that command. With the local app running, open the comparison. If alignment or change evidence falls below the required checks, Revenant preserves both captures and records the reason as `no_diff`. [Open your comparison](http://127.0.0.1:8780/d/shift-before/shift-after) · [Registration and diff](docs/registration-and-diff.md)

### Reconstruction modes

Choose a reconstruction mode on each commit, on either backend. For diffs, Revenant trains the newer aligned model with the mode the older commit actually used.

| CLI flag | Upload form | Training geometry |
| --- | --- | --- |
| `--priors depth` (default since 2026-12-01) | Depth priors (default) | Calibrates MoGe-2 depth to observed COLMAP points |
| `--priors none` | Standard | Starts from COLMAP points |
| `--priors walls` | Depth + wall refinement | Tests planar depth corrections across separate camera views |

`--preset fast|default|quality` (CLI only) sets the frame cap, training steps and splat cap together: 120 / 7k / 1M, 150 / 15k / 1M (the default) or 200 / 30k / 2M. These values have not been measured against each other yet. A `--train-option KEY=VALUE` overrides the preset, and the commit report records both.

Depth and wall refinement add GPU work; when depth cannot be fitted or loaded, the commit trains from COLMAP points and its report says why. The new default has not yet been measured against `none` on a room capture; use `--priors none` for glass or mirrors. Local projects need the optional MoGe-2 install described in the [local guide](docs/local.md#optional-depth-and-wall-priors). The commit report records the mode used and explains any fallback. To upload from the browser, run `revenant gui` in a local project. For Modal, stop the viewing server and start it with `REVENANT_APPROVED_SPEND=1 uv run revenant serve`. Create a place and choose **Add a commit**. With the follow-up option selected, a successful capture queues a diff against the previous commit when a job slot is available. [Geometry priors](docs/reconstruction-notes.md#optional-geometry-priors) · [Web app guide](docs/web.md)

## Review evidence and read history

In the live 3D viewer, use **Play capture path** or scrub through the solved frames. When the camera solve matches the diff, use **Check-sheet camera** to jump to a recorded position and heading. Switch between Diff, Older, and Newer without losing that view. Choose **Review and export evidence** for matching renders, a wipe, and a single offline HTML download with the selected sheet, run provenance, and a handoff note. Source footage, full splats, and local check sheets are stored outside Git. [Evidence and controls](docs/web.md)

```sh
uv run revenant log
uv run revenant show shift-after
uv run revenant show shift-before..shift-after
```

In a local project, finished CLI commits appear in `log` automatically. For loose commits created outside a project, create a place in the web app and select the finished commits. `show` reads a commit or prints a region-by-region diff with alignment and check-sheet references. [History guide](docs/mcp.md)

## MCP in Kiro

After `uv sync`, open the checkout in Kiro. The workspace config registers a local, read-only MCP server and starts `uv run --quiet revenant mcp` over stdio. Try asking **“What changed in the workshop? Show me the check sheets and draft a shift handoff.”** Use the name of a place in your local history. [Workspace MCP config](.kiro/settings/mcp.json) · [MCP setup and tool list](docs/mcp.md#the-mcp-server)

The six tools cover places, commits, diffs, check sheets, and capture advice. `what_changed` can include numbered check sheets, and the `shift_handoff` prompt turns evidence into a draft handoff. MCP reads existing results without starting paid jobs. The Kiro power packages the tools for other workspaces. [Example handoff](docs/handoff/rom-test2-b.md) · [Kiro power](powers/revenant/)

## How it was built

Revenant decodes video with FFmpeg, selects frames, reconstructs camera poses with COLMAP, and trains Gaussian splats with gsplat on a local CUDA GPU or on Modal. A joint camera solve puts both captures in the same coordinate system. Depth renders from multiple cameras help distinguish a removal from an area the second capture left unverified. [Pipeline design](.kiro/specs/commit-pipeline/design.md)

For Kiroween's **Frankenstein** category, Revenant stitches those tools into one workflow for comparing a place over time. The repo records the Kiro development process in its [requirements](.kiro/specs/commit-pipeline/requirements.md), [task plan](.kiro/specs/commit-pipeline/tasks.md), a second spec for [reading history](.kiro/specs/place-history/), [steering](.kiro/steering/), [hooks](.kiro/hooks/), an [MCP config](.kiro/settings/mcp.json), and a [power](powers/revenant/). [Submission notes and Kiro writeup](docs/kiroween-submission.md)

Run `scripts/check.sh` for Ruff and the CPU test suite. [HTTP API](docs/api.md) · [Development log](docs/devlog.md) · [MIT license](LICENSE)
