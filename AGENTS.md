# AGENTS.md: mxg-waveform-designer

Shared instructions for any coding agent working in this repository (Claude Code, Codex or others).
`CLAUDE.md` imports this file. The operator's user-level rules also apply. If they conflict with this
file, stop and ask the operator.

## Project
A Tkinter GUI that builds multi-channel composite I/Q waveforms for Keysight N5182A/B MXG signal
generators. `docs/CHANGELOG.md` documents v1.16 dated 2026-04-05 and its roadmap; confirm the current
task before starting development or running the GUI.

## Scope
- Work only inside this repository.
- `params/` holds about 1.9 GB of generated waveform output (`.bin`, `.mat`, `.csv`), gitignored. Never
  delete it, regenerate it in bulk or commit it.

## Toolchain (baseline 2026-11-28; recheck before relying on it)
| Item | Declared | Notes |
|---|---|---|
| Runtime | Python 3.8+ (`docs/README.md`) | No portable exact interpreter pin; verify the approved interpreter and dependencies before execution. Installation/launcher instructions do not grant install or update authority |
| Dependencies | `requirements.txt` (numpy, scipy, matplotlib, pandas; optional pyvisa) | `>=` ranges, no lock |
| Tests | `python -m pytest tests/ -v` | 48 tests, no hardware |
| Lint / SAST | none | |
| Hooks | none | |
| CI | none | |
Use the declared tools, not whatever is first on PATH. Anything not listed is unverified.

## Workflow
- Branch from `main`. Stage explicit paths; never `git add -A` or `-a`.
- Tests first: watch the new test fail, then make it pass.
- Commit and push only within existing task authorization; report any unpublished changes. Open a PR. The agent that did not author it reviews the exact
  head SHA. Merge only under applicable explicit operator authorization, after exact-head peer review and required checks; otherwise hand the PR to the operator.
- Never skip hooks without operator authorization.

## Safety
- **Instruments:** GUI download and generated SCPI/MATLAB loaders can connect to a signal generator and enable RF output (`:OUTPUT:STATE ON`). Do not run download/load operations, execute generated hardware loaders or connect/send commands without explicit session-scoped operator authorization covering the target and RF operation. Preview generated text offline; output generation alone does not authorize transmission.
- Never commit `.env` files or credentials. Tool installs, settings or hook changes need the operator.
  Delete only by exact path.
- This repository is public. Put no local paths, machine names, instrument addresses or private project
  details in tracked files.
- Exact paths and process identities are safeguards, not permission to delete data or stop processes. Act only within existing task authorization and preserve other agents' work.

## References
`README.md`, `docs/README.md`, `docs/CHANGELOG.md`, `docs/MXG_Waveform_Designer_User_Guide.html`.
