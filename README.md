# experiments

Measured experiments on **lossless neural-weight compression** and **cross-model latent transfer**
(Plato's Key). Scripts + the reports they produced, every number from a real run.

## Layout

- `bench/` — compression & attention benchmark drivers
  - `e07_weight_compression.py` — XENO BF16 vs zstd/lzma on Qwen2.5-0.5B, bit-exact roundtrip
  - `i03_e0_edge_cases.py` — degenerate / E=0 buckets (no crash, bit-exact)
  - `i04_zipnn_baseline.py` — ZipNN baseline on the same checkpoint
  - `i06_xeno_decomp_bw.py` — codec decompression bandwidth L3 -> DRAM
  - `g1g3_zipnn_roundtrip_zstd3.py` — ZipNN roundtrip check + zstd -3 baseline
  - `g2g4_fair_thread_stats.py` — 1-thread-each throughput + N-run statistics
  - `i08_extract_qkv.py` / `i08_export_bin.py` — real (Q,K,V) heads from a real LLM
- `plato/` — Plato's Key (closed-form orthogonal rotation + scale) on real hidden states
  - `plato_real_system.py` — Procrustes key + cross-model retrieval + neuron adjustment
  - `plato_crossfamily.py` — Qwen <-> distilgpt2 (different tokenizers/dims)
  - `plato_perlayer.py` — per-layer transfer quality
- `docs/` — the measured reports behind each script (markdown)

## Key measured results

| experiment | result |
|---|---|
| Qwen2.5-0.5B compression (169 BF16 tensors, 987.9 MB) | XENO 0.6664 (bit-exact) vs zstd-19 0.7714, lzma-9 0.7078, ZipNN 0.6661 |
| E=0 degenerate buckets | bit-exact, no crash, floor 0.5031 |
| Plato's Key, same family (base<->instruct), held-out | alignment cosine **0.9968**, retrieval top-8 **99.8%** |
| Plato's Key, cross family (Qwen<->distilgpt2), held-out | cosine **-0.003 -> 0.854**, retrieval top-8 **65%** |
| XPv4 argmax on real Q,K,V | 4/16 (int8), 0/16 (int4), **16/16 (FP32 probe)** -> cause = tier-0 key quantization |

## Running

The scripts use absolute paths from the author's machine and need local models in the HF cache
(Qwen2.5-0.5B, distilgpt2) plus the private `xeno_py` codec. Adapt `sys.path` / `CKPT` to your setup.

## License

MIT for the scripts in this repo.
