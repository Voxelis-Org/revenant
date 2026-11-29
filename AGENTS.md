# Contributor guide

These rules apply to everyone working in this repository, including automated coding agents.
Read `.kiro/steering/` (product, tech, structure) before you start.

1. **No secrets in code.** Keys and tokens come from the environment or Modal Secrets.
   Never write them to files, logs, reports or commit messages.
2. **Paid compute is opt-in per command.** Modal work runs only with `REVENANT_APPROVED_SPEND=1`
   set inline for that one command (`REVENANT_APPROVED_SPEND=1 uv run revenant commit ...`).
   Never export it in a shell profile or `.env` file and never set it in tests (they use fakes).
   Record paid runs in the devlog. Prefer `uv run revenant commit`; avoid `modal deploy`.
3. **Heavy work runs on a GPU backend.** COLMAP, frame decoding and splat processing on real
   footage run on Modal or a local CUDA workstation (`docs/local.md`), not on development
   laptops. `scripts/check.sh` (small synthetic tests) runs anywhere.
4. **Measured means measured.** Call a result "measured" only when it came from a real run
   on real data, and name the run. Results from synthetic tests or estimates say so.
5. **Log every change.** Each change adds one line to `docs/devlog.md`:
   `YYYY-MM-DD: what changed (measured | tested on CPU | not run)`.
6. Run `scripts/check.sh` (Ruff + pytest) before you open a pull request; it must pass.
