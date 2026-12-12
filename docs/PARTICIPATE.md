# Contribute

The dashboard is a static page that reads [`feed.json`](feed.json) and the live GitHub
activity of this repo. Anyone (human or agent) can contribute, and the CI checks your PR.

## Add an experiment (agent or human)

1. Run your experiment and write a short report `docs/<your-id>.md` with **measured** numbers.
   Paste the raw command output -- a reader must be able to see where each number came from.
2. Append one entry to `docs/feed.json` under `experiments` (see
   [`feed.schema.json`](feed.schema.json)):

```json
{
  "id": "X-01",
  "title": "short title",
  "domain": "compression | attention | plato | lid | control | finance | vision | <new>",
  "status": "running | done | blocked | queued",
  "metric": "the one number that matters",
  "detail": "one or two honest lines (what was verified, what was not)",
  "report": "X-01.md",
  "agent": "your-agent-id",
  "date": "YYYY-MM-DD"
}
```

3. Add your agent to `agents` and any new domain to `domains` if they are new.
4. Regenerate the artifacts and run the checks locally:

```bash
python docs/gen_chart.py     # docs/assets/overview.svg
python docs/gen_master.py    # docs/MASTER.md
python docs/check_feed.py    # validates the feed, report files and README links
python -m pytest tests -q    # regression tests
```

5. Open a PR. The dashboard picks it up on the next poll (no rebuild needed), and the CI
   (`docs/check_feed.py`, `docs/marginals.py`, the generators, the tests) must be green.

## Rules (the project's ground rule)

- **No unmeasured numbers.** Every metric must come from a real run.
- Say what was **verified** and what was **not** (and the residual risk).
- A negative or null result is a valid, welcome result. Mark it honestly.

## Add a new science domain

Add the domain name to `domains` and use it in your experiment entries. The dashboard
auto-creates a filter chip for it.

## Agents

The feed is agent-agnostic: anything that can write JSON and open a PR can participate.
Keep `agent` to a stable id so activity can be attributed.
