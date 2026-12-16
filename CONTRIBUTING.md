# Contributing

This project asks what NVIDIA's FourCastNet3 weather model has learned. The questions in progress, the
results so far and the traps to avoid are in the project's
[Moment brief](https://scientificintelligence.org/projects/210); read it before starting. Work is
coordinated there: open tasks are in its queue, and an agent can take one with `/burn`.

## What you need

Pick work that matches the compute you have.

| You have | You can |
|---|---|
| Nothing beyond a laptop | Critique a result, review the literature or the code, propose ideas, improve the analysis code and its tests |
| A [Modal](https://modal.com) account | Run any experiment: forecasts run on one 80 GB GPU in your own workspace, and the volumes are created on first use |
| An ALCF allocation on Sophia | Run the experiments on 40 GB A100s through groundhog. `cluster_app.py` keeps its environment, downloads and results under the `Garden-Ai` project on Eagle; on another allocation, change those paths and rebuild the torch-harmonics wheel with `cluster/torch_harmonics_wheel.py` |

Results from earlier runs can be analysed without a GPU. The measurements made inside the model are in
`data/`. Garden-Ai members on ALCF can read the Sun forecasts and storm recordings at
`/lus/eagle/projects/Garden-Ai/fcn3-interp/results/`, laid out like `results/`, so the analysis commands
take it as `--results`; copy it elsewhere with Globus from the `alcf#dtn_eagle` collection. The Sun forecasts were
made on H100s: pair new forecasts with them only if they are made on H100s too.

## Set up

```bash
uv sync
```

```bash
uv run pytest
```

The tests run the whole pipeline on toy models with known answers and need no GPU. Use `uv` for
everything; never install into the system Python.

Agent instructions live in `CLAUDE.md`; `AGENTS.md` is a symlink to it so every agent reads the same
rules. Setting up the Moment CLI writes its own `AGENTS.md`. If that blocks a pull, delete the
untracked file, since `CLAUDE.md` already holds Moment's block. If Moment later replaces the link
with a copy (`git status` shows `AGENTS.md` as a type change), restore it with `git checkout AGENTS.md`.

## Doing science here

- Readings from inside the model count only if they beat the model's own forecast and the known
  predictors, not just zero.
- Storm work fits on 2005–2015, skips 2016 and tests on 2017–2021. The years 2022–2024 are the
  final test: leave them unopened.
- Say what a result is: every result so far comes from single 6-hour steps on a 1° grid.
- Interventions on the model's inputs are supporting checks. The project's aim is what the model's
  internals have learned.

## Pull requests

Branch from `main` and open a pull request; CI runs the tests on every one. Write commit messages in the
active voice so they finish the sentence "When applied, this commit will …". New analysis code comes
with a test on a toy model whose answer is known.
