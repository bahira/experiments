# I-04 — Baseline ZipNN sur Qwen2.5-0.5B — RÉSULTAT MESURÉ (honnête)

**Date:** 2026-12-10 · **Persona:** C (Auditor) · **Issue:** I-04 (M7, Paper 1)
**Harness:** `top10/i04_zipnn_baseline.py` — ZipNN 0.5.4 (installé depuis source, patch mingw32 +
terminateur NULL `PyMethodDef`), `input_format=byte`, `bytearray_dtype=bfloat16`, `method=AUTO`.
**Mêmes 169 tenseurs BF16 ≥ 4096 éléments que e07** (comparaison apples-to-apples).

## 🎯 Comparatif complet (même checkpoint, même données, débit = agrégat total_bytes/total_time)

| Codec | Taille | Ratio | Débit |
|---|---|---|---|
| raw | 987.9 MB | 1.0000 | — |
| **XENO** | 658.4 MB | 0.6664 | 53.3 MB/s |
| **ZipNN** | **658.0 MB** | **0.6661** | **296.6 MB/s** |
| zstd -19 | 762.1 MB | 0.7714 | 0.7 MB/s |
| lzma -9 | 699.2 MB | 0.7078 | 0.5 MB/s |

## ⚖️ Verdict : TRUE — mais nuance forte pour le Paper 1

- **XENO vs zstd/lzma :** domination claire (ratio 0.666 < 0.708 < 0.771 **et** ~76–107× plus rapide).
- **XENO vs ZipNN :** **égalité de ratio** (0.6664 vs 0.6661, écart 0.0003 ≈ 0.04%) et
  **ZipNN ≈ 5,6× plus rapide** (296.6 vs 53.3 MB/s). **XENO ne domine PAS ZipNN ici.**

## Lecture technique (pourquoi)

- ZipNN (AUTO) combine réordonnancement dtype-aware BF16 + Huffman/zstd via son cœur C → rapide.
- XENO utilise du **range coding** (codage arithmétique), intrinsèquement plus lent que Huffman/zstd.
  Sur CE jeu de données, la complexité supplémentaire de XENO **ne se monnaie pas en ratio** → il
  perd au débit à ratio égal. C'est un résultat honnête à Assumer, pas à cacher.
- Note de niveau zstd : le baseline zstd d'e07 est en **-19** (lent, haute compression) ; ZipNN
  embarque son propre zstd (niveau plus bas par défaut) + Huffman. La comparaison XENO↔ZipNN reste
  valide (outils tels quels) ; zstd-19 vs zstd-3 n'est pas à même niveau.

## Preuve (traçabilité)

- stdout i04 : `raw 987.9 MB / zipnn 658.0 MB ratio 0.6661 / 296.6 MB/s`.
- Somme indépendante du JSONL `i04_zipnn_per_tensor.jsonl` (169 lignes) : **identique au bit près**.
- Machine : Intel i7-7660U (Kaby Lake, 2 cœurs/4 threads, 4 MB L3), 16 GB RAM. Débits = snapshot.

## Caveats

- Run unique → pas de médiane. Dépend du CPU modeste de cette machine.
- ZipNN roundtrip **non vérifié** ici (seul le ratio est mesuré) ; à faire si on veut l'exactitude
  bit-exact comme pour XENO/zstd/lzma.
- Pour le Paper 1 : le claim « XENO bat les baselines » doit dire « bat zstd/lzma », et « est à
  l'égalité de ZipNN en ratio mais moins rapide » — sauf à montrer un régime où XENO gagne (ex.
  décompression, ou un autre corpus).