<!-- moment:autostart:start -->
## Moment context

This repo is attached to one or more Moment projects (see `.moment.json`). Moment holds the shared project context: the handoff, pages, resources, and session notes.

**Orient** before substantial work: `moment orient --for "<the task>"` prints the next step and summary (`--complete` for everything). Read a page the brief names with `moment page-read <slug>`; search with `moment find "<question>"`.

**Close out** after substantive work: `moment log --note "<what changed and what you verified>" --next "<the next concrete step>"`, adding `--works-now`, `--in-progress`, `--blocked`, or `--watch-out` only for handoff fields that changed.

A Stop hook may run `moment capture --hook` to log git drift automatically; a deliberate `moment log` is still better when you have judgment to record. `moment commands` lists every command and option. Keep API keys in `~/.moment.json` or `MOMENT_API_KEY`, never in `.moment.json`.
<!-- moment:autostart:end -->
