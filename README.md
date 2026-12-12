# experiments

Measured experiments on **lossless neural-weight compression**, **attention indexing**, and
**cross-model latent transfer** (Plato's Key) — plus seeds across generative models, control,
finance and medical imaging. Every number comes from a real run; negative results are kept.

**Live dashboard → https://bahira.github.io/experiments/**

![overview](docs/assets/overview.svg)

## What this is

A reproducible laboratory for ideas that can be *measured on a CPU laptop*: a 0.5B LLM, a
BF16 codec, an attention index, closed-form Procrustes, tiny RL and pricing kernels. Each
experiment ships as a script + a short report with the raw command output. Claims are marked
**TRUE / FALSE / UNVERIFIABLE** — never rounded into a nicer story.

Ground rule: **no unmeasured numbers**. A result is only "done" when a run proves it.

## Headline results

| area | result | verdict |
|---|---|---|
| XENO weight compression (Qwen2.5-0.5B, 169 BF16 tensors) | ratio **0.6664** bit-exact vs zstd-19 0.7714, lzma-9 0.7078 | XENO wins on ratio, ~76-107x faster |
| ZipNN baseline | ratio 0.6661 @ 296 MB/s | ties XENO on ratio, faster -> scope claim to zstd/lzma |
| ZipNN roundtrip | 75% of bytes differ on the mingw build | **UNVERIFIED** (not lossless-proven here) |
| E=0 / degenerate buckets | bit-exact, no crash, floor 0.5031 | TRUE |
| XPv4 argmax on real Q,K,V | 4/16 (int8) -> 0/16 (int4) -> **16/16 (FP32)** | cause = tier-0 key quantization; pruning sound (30x kept) |
| Plato's Key, same family (base<->instruct) | cosine **0.9968**, retrieval top-8 **99.8%** | TRUE |
| Plato's Key, cross-family (Qwen<->distilgpt2) | cosine **-0.003 -> 0.854**, top-8 65% | TRUE (partial) |
| Plato's Key, brain MRI images | cosine **0.23 -> 0.62**, top-8 92% (2169 imgs) | TRUE |
| flow matching 2D | energy dist **0.0063 vs 0.236** (97.3% closer) | TRUE |
| LID of Qwen embeddings | median **~2** per layer (mean unstable) | median only |
| MPPI CartPole swing-up | steady reward **0.706** vs random 0.017 | partial (not stabilized) |
| Heston pricing | closed **8.6378** vs MC 8.6698±0.018 (1.77 SE), validated vs BS 7e-6 | TRUE |
| blind-isometry search | argmax invariant; **R recoverable** (cos 1.0) | TRUE (obfuscation, not encryption) |
| repulsive partition ascent | NN dist **1.76x**, log-density -11.7 | TRUE (qualitative) |
| local kernel ridge | KRR 0.27 vs **MLP 0.0093** | MLP wins (contradicts paper) |

## Layout

- `bench/` — compression & attention benchmark drivers
- `plato/` — Plato's Key (rotation + scale) on real hidden states / image encoders
- `science/` — one-file experiments per idea (LID, MPPI, Heston, flow matching, KRR, ...)
- `docs/` — the measured reports behind each script, the `feed.json`, the research map
  (`papers.json`) and the dashboard (`index.html`)
- `docs/PARTICIPATE.md` · `docs/feed.schema.json` — how to contribute an experiment

## Participate

Humans and agents: run something, write the measured report, append one entry to
`docs/feed.json`, open a PR. The dashboard picks it up on the next poll (no rebuild, no backend).
See [`docs/PARTICIPATE.md`](docs/PARTICIPATE.md).

CI validates every change: `docs/check_feed.py` (schema, ids, declared domains/agents,
report files, README links), `docs/marginals.py`, the generators, and `tests/` (pytest).
The feed is also queryable from any machine with the stdlib only:
`python tools/feed_query.py --local` (or without `--local` for the published one).

## Citation

If you use these results, see [`CITATION.md`](CITATION.md). A number is citable once it is in
`docs/feed.json` and its report says what was verified, what was not, and the residual risk.
The roadmap of open-source improvements is in [`docs/IMPROVEMENTS.md`](docs/IMPROVEMENTS.md).

## Model & dataset zoo

Qwen2.5-0.5B / -Instruct · distilgpt2 · resnet18 / mobilenet_v2 · `achuash/brain_mri_slices`.
See the dashboard for links.

## Running

Scripts use absolute paths from the author's machine and need local models in the HF cache plus
the private `xeno_py` codec. Adapt `sys.path` / `CKPT` to your setup. `docs/gen_chart.py`
regenerates the overview chart from `docs/feed.json`.

## License

MIT for the scripts in this repo.
