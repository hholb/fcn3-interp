# FourCastNet3 interpretability

Read CONTRIBUTING.md for the compute each kind of work needs and the rules for results.

- Use `uv` for everything (`uv run pytest`, `uv run modal run modal_app.py::...`, `uv add`); never call pip or the system Python.
- Keep the real model and cloud code at the edges (`model.py`, `modal_app.py`, `cluster_app.py`). Analysis in `src/fcn3_interp/` is plain functions on arrays, tested on toy models with known answers (`tests/toy_*.py`).
- FCN3 runs in bfloat16 under autocast: cast anything read from a hook to float32 with autocast disabled before `.numpy()`.
- Do not compare forecasts made on different GPU types (H100 on Modal, A100 on Sophia); keep both sides of a paired comparison on one.
- Storm years 2022–2024 are the final test set: do not load them.

<!-- moment:autostart:start -->
## Moment context

This repo is attached to one or more Moment projects (see `.moment.json`). Moment holds the shared project context: the handoff, pages, resources, and session notes.

**Orient** before substantial work: `moment orient --for "<the task>"` prints the next step and summary (`--complete` for everything). Read a page the brief names with `moment page-read <slug>`; search with `moment find "<question>"`.

**Close out** after substantive work: `moment log --note "<what changed and what you verified>" --next "<the next concrete step>"`, adding `--works-now`, `--in-progress`, `--blocked`, or `--watch-out` only for handoff fields that changed.

A Stop hook may run `moment capture --hook` to log git drift automatically; a deliberate `moment log` is still better when you have judgment to record. `moment commands` lists every command and option. Keep API keys in `~/.moment.json` or `MOMENT_API_KEY`, never in `.moment.json`.
<!-- moment:autostart:end -->
