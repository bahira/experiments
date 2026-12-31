<div align="center">

# `experiments`

**Measured Open Laboratory for Lossless Neural-Weight Compression, `XPv4` Attention Indexing & Cross-Model Latent Transfer**

[![CI](https://github.com/bahira/experiments/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/experiments/actions/workflows/ci.yml)
[![Bench](https://github.com/bahira/experiments/actions/workflows/bench.yml/badge.svg)](https://github.com/bahira/experiments/actions/workflows/bench.yml)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live%20Dashboard-22c55e?logo=github)](https://bahira.github.io/experiments/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[Full Codex (`docs/CODEX.md`)](docs/CODEX.md)** · **[Live Dashboard (`bahira.github.io/experiments`)](https://bahira.github.io/experiments/)** · **[Headline Results](#headline-results)** · **[Actions Benchmarks](#benchmarks-on-actions)** · **[Quickstart](#quickstart-checks)** · **[Honest Limits](#honest-limits)**

![overview](docs/assets/overview.svg)

</div>

---

A reproducible laboratory for ideas that can be *measured on a CPU laptop*: a 0.5B LLM, a `BF16` codec, an attention index, closed-form Procrustes, tiny RL, and pricing kernels. Each experiment ships as a script + a short report with the raw command output. Claims are marked **TRUE / FALSE / UNVERIFIABLE** — negative results are kept.

Ground rule: **no unmeasured numbers**. A result is only "done" when a run proves it.

## Architecture

```mermaid
flowchart LR
    SC["science/ · bench/<br/>plato/ · xpv4/"] --> RUN["Local CPU or<br/>GitHub Actions (bench.yml)"]
    RUN --> REP["docs/*.md +<br/>docs/feed.json"]
    REP --> CHK["check_feed.py · marginals.py<br/>pytest tests"]
    CHK --> DASH["bahira.github.io/experiments<br/>(zero-build live dashboard)"]
```

## Headline Results

| Area | Result | Verdict |
| :--- | :--- | :--- |
| XENO weight compression (`Qwen2.5-0.5B`, 169 BF16 tensors) | ratio **`0.6664`** bit-exact vs `zstd-19` `0.7714`, `lzma-9` `0.7078` | XENO wins on ratio, ~76–107× faster |
| ZipNN baseline | ratio `0.6661` @ `296 MB/s` | ties XENO on ratio, faster → scope claim to `zstd`/`lzma` |
| ZipNN roundtrip | bit-exact on official wheel `0.1.1` (4 dtypes + weight matrix) | **TRUE** — earlier non-exact bytes came from mingw build |
| `E=0` / degenerate buckets | bit-exact, no crash, floor `0.5031` | **TRUE** |
| XPv4 argmax on real `Q,K,V` | `4/16` (int8) → `0/16` (int4) → **`16/16` exact with FP32 rerank** (`5.6×`) | int8 selection is the limit; earlier "cause = tier-0 quantization" was an election bug (I-09) |
| XPv4 exact int8 without rerank | every int8-only rule tried stays at `4/16` | **FALSE** — variable positive bias (`+0.5..+2.0`), not an offset |
| XPv4 long context | hits, cos **`0.994773`** and `dlogZ` identical at `T = 2048 / 4096 / 8192 / 8960`; cost `6.6 → 9.9 ms` | **TRUE** (quality invariant in `T`; speedups noisy) |
| Plato's Key, same family (`base ↔ instruct`) | cosine **`0.9968`**, retrieval top-8 **`99.8%`** | **TRUE** |
| Plato's Key, real Qwen hidden states at `D != 128` | cos **`0.99999`** at `D = 64 / 128 / 256` (control `<= 0`) | **TRUE** |
| Plato's Key, cross-family (`Qwen ↔ distilgpt2`) | cosine **`-0.003 → 0.854`**, top-8 `65%` | **TRUE** (partial) |
| Plato's Key, brain MRI images | cosine **`0.23 → 0.62`**, top-8 `98%` (`400` imgs of `2169`) | **TRUE** |
| Flow matching 2D | energy dist **`0.0057` vs `0.236`** (`97.6%` closer); step curve bottoms at `110–120` steps | **TRUE** |
| LID of Qwen embeddings | median `~2` per layer (mean unstable) | median only |
| MPPI CartPole swing-up | steady reward `0.706` vs random `0.017` | partial (not stabilized) |
| Heston pricing | closed `8.6378` vs MC `8.6698±0.018` (`1.77 SE`), validated vs BS `7e-6` | **TRUE** |
| Blind-isometry search | argmax invariant; **`R` recoverable** (`cos 1.0`); error grows linearly in noise | **TRUE** (obfuscation, not encryption) |
| Repulsive partition ascent | NN dist `1.76×`, log-density `-11.7` | **TRUE** (qualitative) |
| Local kernel ridge | KRR `0.27` vs **MLP `0.0093`** | MLP wins at every `d` tested (`3.2–9.8×`) |
| Spin-glass ground state (bounded cut) | **exact at `28` qubits** (`6.1 GB` peak); `99.96%` pruned | **TRUE** for bounded-cut; #P histogram (J-52) enumerates `2^30` in `29.5 s` |
| Shannon rate-distortion | **`0` points below Shannon** at `N=800k`, `b=1..8`; gap `+0.947` | **TRUE** |
| Fibonacci braiding invariants | power traces exact to **`9.5e-13`** over `58` named knots + `8000` stress words | **TRUE** |
| LoRA synthesis rank frontier | retrieval beats SGD by **`230×` at 2D**, `1.6×` at 32D, none at 48D | **TRUE** (continuous decay, quality not time) |
| `O(2)` gauge averaging (drumhead) | canonical gauge incomplete; completing it cuts `E` `0.8545 → 0.6947`; `O(2)` averaging worst (`1.32`) | **TRUE** |
| XENO `bf16` ratio model | **`ratio = P*(0.5 + H/16 + 0.0031 + 1.5p)`** predicts all `11` sources within `0.0011`; `~2/3 <=> H ~ 2.62` bits | **TRUE** — `2/3` is the `bf16` format, not the model (raw `fp16`: `1.0005`) |
| XENO vs ZipNN, `LFM3-1.7B` | **`0.6651`** vs `lzma` `0.7043`, `ZipNN` `0.7125`, `zstd-19` `0.7720` (`3457 MB`) | XENO wins on ratio, ~2× faster than ZipNN |
| XPv4 exact argmax at int8 cost | `16/16` hits with top-K shortlist | never faster than int8; **`K=16` gives `0/16` on a second dataset** |
| Dual-bound pruning kernel | materialized: **`6.8–16.6×` slower** than brute force | **FALSE** — bound costs more than it saves |
| SHARP-P spin-glass #P (J-52) | `30` qubits (`2^30` states) in `29.5 s`: `Z(DOS) = Z(direct)` at **`6e-16`**, `Omega_GS`, all thermodynamics | **TRUE** (CI run `49549142698`) |
| Lorenz-96 Koopman EDMD (J-53) | cos **`0.996`** over `20` closed-loop steps, zero PDE calls (persistence `0.850`) | **TRUE** on accuracy; **no speedup** (`×1.0`) |
| Exact MAP + soft-LLR (J-54) | ML == syndrome decoder; posteriors calibrated; `29%` block error at Shannon limit | gap = finite length (`n=20`) |
| LES grid convergence | non-monotone over `5` seeds (`n=64` worse than `n=32`) | **FALSE** — no convergence observed |
| MPPI seeds / Heston seeds | `12` seeds: spread `~0.7` vs `K` effect `0.2`; Heston `1600` steps: `-2.2 SE`, `2/4` seeds | `K` and `+1.77 SE` were noise |
| Persona prompt bench | `v1.2` = **`10.33 [9-11]`** verified defects at `n=6` (base `7.33`) | best measured prompt; no clause ranking |
| Twin selectivity (J-55) | pruned Dinkelbach on `1M` bilinear ratios: lambda = brute at **`0 ulp`**, `4` iters, `31.7%` blocks, **`×10.6`** | **TRUE** — first real pruning speedup; oscillates without positive denominator |
| Dream-logic exclusion (J-56) | trap `8/8` → **`8/8` recovered** by rank-1 query projection, keys untouched; direction `0.9993` from `8` keys | **TRUE** — costs true signal when no trap exists |

## Benchmarks on Actions

```bash
gh workflow run bench.yml -f scripts="j36_hear_the_drum j31_les_turbulence"
```

Inputs: `requirements` (default `numpy scipy`), `args` (e.g. `J10_LOGN=23`), `repeats` (`3+` gives spread). Raw stdout commits to `docs/bench/actions/<script>.txt`. Dispatchable siblings: `plato.yml` (`D=1024` PASS locally in `811.7 s`) and `xpv4.yml` (regenerates QKV input from committed `npz`, `sha256`-checked).

## Layout & Participate

- `bench/` — compression & attention benchmark drivers
- `plato/` — Plato's Key (rotation + scale) on real hidden states / image encoders; `plato/c/` C kernel
- `xpv4/` — XPv4 attention harness (C source, QKV `npz`, `make_bin.py`)
- `science/` — one-file experiments per idea (`LID`, `MPPI`, `Heston`, flow matching, `KRR`, …)
- `tools/` — `feed_query.py`, `repro_check.py` (local vs CI output diff)
- `docs/` — measured reports, `feed.json`, `papers.json`, dashboard (`index.html`), [INDEX](docs/INDEX.md), [CODEX](docs/CODEX.md), [PARTICIPATE](docs/PARTICIPATE.md)

Model & dataset zoo: `Qwen2.5-0.5B` / `-Instruct` · `distilgpt2` · `resnet18` / `mobilenet_v2` · `achuash/brain_mri_slices`. Citation: [`CITATION.md`](CITATION.md). Roadmap: [`docs/IMPROVEMENTS.md`](docs/IMPROVEMENTS.md).

## Quickstart (checks)

```bash
pip install -r requirements.txt
python docs/check_feed.py      # feed schema, ids, domains/agents, report files, README links
python docs/marginals.py       # every marginal sums to the number of experiments
python docs/gen_chart.py && python docs/gen_master.py
python -m pytest tests -q      # regression tests (pinned headline numbers, determinism)
python tools/feed_query.py --local
```

## Honest Limits

- Results reflect the exact hardware, seeds, and sample sizes recorded per report JSON; negative results remain published verbatim.
- Several local scripts use absolute paths from the author's machine and require local HF cache models plus the private `xeno_py` codec; adapt `sys.path` / `CKPT` to your environment.

## XENO 20-Site Ecosystem Observatory

Part of the four-repo pipeline (`superspear` → `SpearVM` → `brainlab` → `experiments`; see [SYNERGIES.md](SYNERGIES.md)) and the 20-site Observatory:

| Repository | Layer | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Central Silicon Studio Hub (14 zero-import WASMs) | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16`, `DS41-Fast`, `SimpleLoop` `LoopKV`, CUDA | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL v2.6.1` (`C99 / AVX-512 VNNI / 0-import WASM32 SIMD128 / CUDA / WGSL, 11-tool MCP + SE(3) WASM + Lean 4 proofs`) | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent VFS (`LD_PRELOAD` / Win32 IAT) & `XVM v1`–`v6` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-TERNLOG` W^X JIT, DFlash2 & LFlash | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Exact Bernstein minimax proofs, `KILO-PDF`, `S1` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel (QEMU/OVMF) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |
| **[`bahira/Vaektor`](https://github.com/bahira/Vaektor)** | SE(3) `exp`/`log`/6×6 Jacobian (`MIT`) | **[bahira.github.io/Vaektor](https://bahira.github.io/Vaektor/)** |
| **[`bahira/omega-inference`](https://github.com/bahira/omega-inference)** | Exact integer decision certs + `S3` router (`Apache-2.0`) | **[bahira.github.io/omega-inference](https://bahira.github.io/omega-inference/)** |
| **[`bahira/xeno-jepa`](https://github.com/bahira/xeno-jepa)** | BF16 JEPA + `S4` block-SO(3) + `S5` certified rollouts | **[bahira.github.io/xeno-jepa](https://bahira.github.io/xeno-jepa/)** |
| **[`bahira/xeno-video`](https://github.com/bahira/xeno-video)** | `.xv v2` (`I-LZ`/`P-LZ`), `XSV1 v2`, `S6` GF(2) self-healing | **[bahira.github.io/xeno-video](https://bahira.github.io/xeno-video/)** |
| **[`bahira/xeno-db`](https://github.com/bahira/xeno-db)** | Columnar OLAP + `S7` exact `TOP-K` + `S8 PLATO-DB` | **[bahira.github.io/xeno-db](https://bahira.github.io/xeno-db/)** |
| **[`bahira/superspear`](https://github.com/bahira/superspear)** | Symbolic regression (`143` kernels / `90` fast slots) + PULSE v2 | **[bahira.github.io/superspear](https://bahira.github.io/superspear/)** |
| **[`bahira/experiments`](https://github.com/bahira/experiments)** | Open lab & Paper 1 track (`TMLR`/`ICML 2027`) | **[bahira.github.io/experiments](https://bahira.github.io/experiments/)** |
| **[`bahira/xeno-showcase`](https://github.com/bahira/xeno-showcase)** | Public showcase — every claim with raw command/stdout | **[bahira.github.io/xeno-showcase](https://bahira.github.io/xeno-showcase/)** |
| **[`bahira/xeno-audit-cli`](https://github.com/bahira/xeno-audit-cli)** | Readiness audit & receipt-grounding hard-veto CLI | **[bahira.github.io/xeno-audit-cli](https://bahira.github.io/xeno-audit-cli/)** |
| **[`bahira/xeno-arch`](https://github.com/bahira/xeno-arch)** | `XIB-v4` breakthroughs B1–B9 (`MIT`) | **[bahira.github.io/xeno-arch](https://bahira.github.io/xeno-arch/)** |
| **[`bahira/xeno-olap-wasm`](https://github.com/bahira/xeno-olap-wasm)** | Browser-native compressed columnar OLAP WASM | **[bahira.github.io/xeno-olap-wasm](https://bahira.github.io/xeno-olap-wasm/)** |
| **[`bahira/xpv4-quantum-d128`](https://github.com/bahira/xpv4-quantum-d128)** | Exact Pauli-Z ground state & Gibbs (`MIT`) | **[bahira.github.io/xpv4-quantum-d128](https://bahira.github.io/xpv4-quantum-d128/)** |
