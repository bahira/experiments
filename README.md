# experiments

Measured experiments on **lossless neural-weight compression**, **attention indexing**, and
**cross-model latent transfer** (Plato's Key) — plus seeds across generative models, control,
finance and medical imaging. Every number comes from a real run; negative results are kept.

**Full codex** (all experiments + audits) -> \docs/CODEX.md\n
**Live dashboard → https://bahira.github.io/experiments/**

![ci](https://github.com/bahira/experiments/actions/workflows/ci.yml/badge.svg)
![bench](https://github.com/bahira/experiments/actions/workflows/bench.yml/badge.svg)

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
| ZipNN roundtrip | bit-exact on the official wheel 0.1.1 (4 dtypes + weight matrix) | TRUE — the earlier non-exact bytes came from the mingw build |
| E=0 / degenerate buckets | bit-exact, no crash, floor 0.5031 | TRUE |
| XPv4 argmax on real Q,K,V | 4/16 (int8) -> 0/16 (int4) -> **16/16 exact with FP32 rerank** (5.6x) | int8 selection is the limit; the earlier "cause = tier-0 quantization" was an election bug (see I-09) |
| XPv4 exact int8 without rerank | every int8-only rule tried stays at 4/16 | FALSE — the int8 error at the top is a variable positive bias (+0.5..+2.0), not an offset |
| XPv4 long context | hits, cos **0.994773** and dlogZ identical at T = 2048 / 4096 / 8192 / 8960; cost 6.6 -> 9.9 ms | TRUE (quality invariant in T; speedups noisy) |
| Plato's Key, same family (base<->instruct) | cosine **0.9968**, retrieval top-8 **99.8%** | TRUE |
| Plato's Key, real Qwen hidden states at D != 128 | cos **0.99999** at D = 64 / 128 / 256 (control <= 0) | TRUE |
| Plato's Key, cross-family (Qwen<->distilgpt2) | cosine **-0.003 -> 0.854**, top-8 65% | TRUE (partial) |
| Plato's Key, brain MRI images | cosine **0.23 -> 0.62**, top-8 98% (400 imgs of 2169) | TRUE |
| flow matching 2D | energy dist **0.0057 vs 0.236** (97.6% closer); step curve bottoms at 110-120 steps | TRUE |
| LID of Qwen embeddings | median **~2** per layer (mean unstable) | median only |
| MPPI CartPole swing-up | steady reward **0.706** vs random 0.017 | partial (not stabilized) |
| Heston pricing | closed **8.6378** vs MC 8.6698±0.018 (1.77 SE), validated vs BS 7e-6 | TRUE |
| blind-isometry search | argmax invariant; **R recoverable** (cos 1.0); error grows linearly in noise | TRUE (obfuscation, not encryption) |
| repulsive partition ascent | NN dist **1.76x**, log-density -11.7 | TRUE (qualitative) |
| local kernel ridge | KRR 0.27 vs **MLP 0.0093** | MLP wins at every d tested (3.2-9.8x) |
| spin-glass ground state (bounded cut) | **exact at 28 qubits** (6.1 GB peak); 99.96% pruned | TRUE for bounded-cut pruning; the #P histogram (J-52) enumerates 2^30 states in 29.5 s with a few MB |
| Shannon rate-distortion | **0 points below Shannon** at N=800k, b=1..8; gap +0.947 | TRUE |
| Fibonacci braiding invariants | power traces exact to **9.5e-13** over 58 named knots + 8000 stress words | TRUE |
| LoRA synthesis rank frontier | retrieval beats SGD by **230x at 2D**, 1.6x at 32D, none at 48D | TRUE (continuous decay, quality not time) |
| O(2) gauge averaging (drumhead) | canonical gauge incomplete; completing it cuts E **0.8545 -> 0.6947**; O(2) averaging is worst (1.32) | TRUE |
| XENO bf16 ratio model | **ratio = P*(0.5 + H/16 + 0.0031 + 1.5p)** predicts all 11 sources within 0.0011; ~2/3 <=> H ~ 2.62 bits | TRUE - 2/3 is the bf16 format, not the model (raw fp16: 1.0005) |
| XENO vs ZipNN, LFM3-1.7B | **0.6651** vs lzma 0.7043, ZipNN 0.7125, zstd-19 0.7720 (3457 MB) | XENO wins on ratio, ~2x faster than ZipNN |
| XPv4 exact argmax at int8 cost | 16/16 hits with a top-K shortlist | but never faster than int8, and **K=16 gives 0/16 on a second dataset** |
| Dual-bound pruning kernel | materialized: **6.8-16.6x slower** than brute force | FALSE - the bound costs more than it saves |
| SHARP-P spin-glass #P (J-52) | 30 qubits (2^30 states) in 29.5 s: Z(DOS) = Z(direct) at **6e-16**, Omega_GS, all thermodynamics from one pass | TRUE (CI run 49549142698) |
| Lorenz-96 Koopman EDMD (J-53) | cos **0.996** over 20 closed-loop steps, zero PDE calls (persistence 0.850) | TRUE on accuracy; **no speedup** (x1.0) |
| Exact MAP + soft-LLR (J-54) | ML == syndrome decoder; posteriors calibrated; **29% block error at the Shannon limit** | gap = finite length (n=20) |
| LES grid convergence | non-monotone over 5 seeds (n=64 worse than n=32) | FALSE - no convergence observed |
| MPPI seeds / Heston seeds | 12 seeds: spread ~0.7 vs K effect 0.2; Heston 1600 steps: -2.2 SE, 2 seeds of 4 | K and the +1.77 SE were noise |
| Persona prompt bench | v1.2 = **10.33 [9-11]** verified defects at n=6 (base 7.33) | best measured prompt; no clause ranking |
| Twin selectivity (J-55) | pruned Dinkelbach on 1M bilinear ratios: lambda = brute at **0 ulp**, 4 iters, 31.7% blocks, **x10.6** | TRUE - first real pruning speedup; oscillates without a positive denominator |
| Dream-logic exclusion (J-56) | trap 8/8 -> **8/8** recovered by a rank-1 query projection, keys untouched; direction 0.9993 from 8 keys | TRUE - costs true signal when no trap exists |

## Benchmarks on Actions

The heavy corpus scripts run on GitHub-hosted runners (free on public repos) instead of a
laptop: `gh workflow run bench.yml -f scripts="j36_hear_the_drum j31_les_turbulence"`
(or any names under `science/`, without `.py`). The workflow runs them on `ubuntu-latest`
and commits each stdout under `docs/bench/actions/<script>.txt`, so the results are
readable from the repository. Inputs: `requirements` (pip packages, default `numpy scipy`),
`args` (env assignments such as `J10_LOGN=23`), `repeats` (runners are noisy: 3+ gives a
spread). `ci.yml` validates the feed and runs the test suite on every push.

Two more dispatchable benches: `plato.yml` (compile and run the Plato C kernel at a chosen
`D`; PASS at D=1024 measured locally in 811.7 s) and `xpv4.yml` (compile and run the XPv4
harness; the QKV input is regenerated from the committed npz and sha256-checked).

## Layout

- `bench/` — compression & attention benchmark drivers
- `plato/` — Plato's Key (rotation + scale) on real hidden states / image encoders; `plato/c/` is the C kernel
- `xpv4/` — the XPv4 attention harness (C source, QKV npz, `make_bin.py`)
- `science/` — one-file experiments per idea (LID, MPPI, Heston, flow matching, KRR, ...)
- `tools/` — `feed_query.py`, `repro_check.py` (local vs CI output diff)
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

## Quickstart (checks)

Everything CI runs, locally:

```bash
pip install -r requirements.txt
python docs/check_feed.py      # feed schema, ids, domains/agents, report files, README links
python docs/marginals.py       # every marginal sums to the number of experiments
python docs/gen_chart.py && python docs/gen_master.py
python -m pytest tests -q      # regression tests (pinned headline numbers, determinism)
python tools/feed_query.py --local
```

## License

MIT for the scripts in this repo.

## Ecosystem

Part of a four-repo pipeline (superspear -> SpearVM -> brainlab -> experiments). See [SYNERGIES.md](SYNERGIES.md); siblings: [SpearVM](https://github.com/bahira/SpearVM), [brainlab](https://github.com/bahira/brainlab), [experiments](https://github.com/bahira/experiments), [superspear](https://github.com/bahira/superspear).

All reports: [docs/INDEX.md](docs/INDEX.md) (generated index of every document).

## Honest Limits

- Results reflect the exact hardware, seeds, and sample sizes recorded per report JSON; negative results remain published.
