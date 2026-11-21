# Rules for coding agents

Read `.kiro/steering/` (product, tech, structure) before you start.

1. **No secrets in code.** Keys and tokens come from the environment or Modal Secrets.
   Never write them to files, logs, reports or commit messages.
2. **Modal runs are approved by the owner (2026-11-20).** An agent may start paid Modal work
   itself by setting `REVENANT_APPROVED_SPEND=1` inline for that one command
   (`REVENANT_APPROVED_SPEND=1 uv run revenant commit ...`). Never export it in a profile,
   `.env` file or test, never set it in tests (they use fakes), and say in the devlog which
   runs spent money. Prefer `uv run revenant commit`; avoid `modal deploy` unless asked.
3. **Heavy work runs on Modal, not the Mac.** The owner's 8 GB Mac lags under COLMAP,
   frame decoding and splat processing. Do not run pipeline steps on real footage locally;
   run them on Modal. `scripts/check.sh` (small synthetic tests) stays local.
4. **Measured means measured.** Call a result "measured" only when it came from a real run
   on real data, and name the run. Results from synthetic tests or estimates say so.
5. **Log every task.** Each task adds one line to `docs/devlog.md`:
   `YYYY-MM-DD: what changed (measured | tested on CPU | not run)`.
6. Run `scripts/check.sh` (ruff + pytest) before you hand back; it must pass.
