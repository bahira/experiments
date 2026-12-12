# Citing this work

If you use the experiments, the dashboard, or the measured results of this repository,
please cite it as:

```bibtex
@misc{experiments_measured_corpus,
  author       = {bahira},
  title        = {experiments: a measured corpus of reproducible CPU-scale ML experiments},
  year         = {2026},
  howpublished = {\url{https://github.com/bahira/experiments}},
  note         = {Live dashboard: \url{https://bahira.github.io/experiments/}}
}
```

## What counts as a citable result

Each experiment is a script plus a short report with the raw command output. A number is
citable when it appears in `docs/feed.json` and its report says what was **verified**, what
was **not**, and the residual risk. Negative and null results are part of the corpus and
are cited the same way as positive ones -- quote the verdict (TRUE / FALSE / PARTIAL /
UNVERIFIABLE), not just the number.

## Machine-readable sources

- `docs/feed.json` -- every experiment with its one-line metric and honest detail.
- `docs/papers.json` -- the research map linking each experiment to its source idea.
- `docs/MASTER.md` -- the full corpus generated from the feed.
- `docs/index.html` -- the static dashboard (no backend; reads the feed on the client).
