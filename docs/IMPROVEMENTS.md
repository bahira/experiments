# Top 10 improvements to make this repo unavoidable

What was missing was not content -- the corpus is solid -- but the open-source plumbing that
lets a stranger trust, run and extend it. Each item below is either **implemented and
verified** here, or **planned** with the exact remaining step.

| # | improvement | status |
|---|---|---|
| 1 | **CI on every push/PR** (`.github/workflows/ci.yml`): feed validation, marginals, generators, tests | implemented |
| 2 | **Regression tests** (`tests/test_feed.py`): feed integrity, pinned headline numbers, deterministic artifacts | implemented |
| 3 | **Feed validator** (`docs/check_feed.py`): schema, unique ids, declared domains/agents, report files and README links all resolve | implemented |
| 4 | **Real `LICENSE` file** (MIT) -- README claimed it, but no file existed | implemented |
| 5 | **`CITATION.md`**: how to cite, what counts as a citable result, machine-readable sources | implemented |
| 6 | **Contribution path with local checks** (`docs/PARTICIPATE.md`): regenerate, validate, test before the PR | implemented |
| 7 | **Tooling** (`tools/`): dependency-free feed query/API (`feed_query.py`) and reproducible notebook build (`build_notebooks.py --check`) | implemented |
| 8 | **Starter issue templates** (`.github/ISSUE_TEMPLATE/`): reproduce an experiment, propose a new one | implemented |
| 9 | **Reproducibility**: a `make`-style one-command entry and per-experiment `requirements`; the README admits scripts depend on absolute paths and a private codec | planned -- needs a path/env cleanup pass over the scripts |
| 10 | **Release + social preview + `good first issue` labels**: a tagged release of the feed, an OG image for the dashboard, curated first tasks | planned -- needs the GitHub UI (user action) |

## Verified in this change

- `python docs/check_feed.py` -> `feed ok: 47 experiments, 10 domains, 1 agents, all reports
  and README links resolve`.
- `python -m pytest tests -q` -> see the run log below.

## Not done, and why

Items 9 and 10 need either a script-by-script cleanup (removing absolute paths, a public
fallback codec) or actions on GitHub itself (release, labels, social preview). They are the
next real steps, not decoration.
