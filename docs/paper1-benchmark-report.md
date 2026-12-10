# Paper 1 (XENO) — Rapport de benchmark `.safetensors` v2 (post-GOAL)

**Date:** 2026-12-10 · **Persona:** C (Auditor) · **Issue:** I-07 (M7) + goal G1–G5.
**Règle d'or :** aucun chiffre non mesuré. Chaque nombre vient d'un run réel, recoupé (stdout = somme JSONL par-tenseur).
**Modèle :** Qwen2.5-0.5B, 169 tenseurs BF16 ≥ 4096 éléments, 987.9 MB raw.
**Machine :** Intel i7-7660U (Kaby Lake, 2c/4t, 4 MiB L3), 16 GB RAM. Runs uniques sauf mention.

---

## 1. Compression des poids — multi-thread, même checkpoint

| Codec | Taille | Ratio | Débit | Roundtrip |
|---|---|---|---|---|
| raw | 987.9 MB | 1.0000 | — | — |
| **XENO** | **658.4 MB** | **0.6664** | 53.3 MB/s | **bit-exact ✅** |
| ZipNN 0.5.4 | 658.0 MB | 0.6661 | 296.6 MB/s | **NON VÉRIFIÉ** (voir §4) |
| zstd -19 | 762.1 MB | 0.7714 | 0.7 MB/s | bit-exact ✅ |
| zstd -3 | 766.3 MB | 0.7756 | ~109 MB/s | bit-exact ✅ |
| lzma -9 | 699.2 MB | 0.7078 | 0.5 MB/s | bit-exact ✅ |

## 2. Débit à threads-égal (1 thread chacun, 3 runs, médiane)

| codec | ratio | médiane MB/s | std |
|---|---|---|---|
| XENO | 0.6664 | 46.1 | 19.2 |
| ZipNN | 0.6661 | 102.7 | 52.7 |
| zstd -3 | 0.7756 | 109.2 | 63.3 |
| zstd -19 | 0.7693 | 1.0 | 0.37 |

> Variance énorme (le run 2 est ~2× plus rapide sur TOUS les codecs = throttling/turbo). Les ratios
> sont déterministes et recoupés ; les débits absolus sont un snapshot.

## 3. Cas E=0 / buckets dégénérés

Cas dégénérés (E=1, E=2, constant, uniforme) : **bit-exact, zéro crash**, plancher de compression
**0.5031**. Contrôle aléatoire 1.0005 → l'arbitrage par bloc retombe sur *raw* (aucune expansion).

## 4. Exactitude ZipNN — NON VÉRIFIÉ (honnête)

Le roundtrip `compress`→`decompress` de ZipNN 0.5.4 (build mingw) renvoie un buffer de même longueur
mais **75 % des octets diffèrent**, et le multiset d'octets change (ce n'est pas une permutation). Les
lectures uint16 se contredisent = buffer de décompression non sûr en mémoire. **On ne peut pas prouver
que ZipNN est lossless sur cette install.** Le build mingw du cœur C est le suspect (patch terminateur
NULL appliqué par nous). Détail : `docs/goal/G1-zipnn-roundtrip.md`.
→ ZipNN est utilisé comme **baseline de ratio/taille uniquement**, pas d'exactitude.

## 5. L3 vs DRAM

- **Décompression XENO vs bande passante brute :** XENO reste plat ~0.4 GB/s (compute-bound, range
  decoding) pendant que le raw chute 5.81→2.99 GB/s (L3→DRAM). Ratio 7.7→13.9 % du raw.
- **GEMV compressé (e19) vs Raw 4-acc FMA :** compressé ~2,9× plus lent sur 128 KiB→32 MiB.
- **Verdict :** les chemins compressés sont ALU-bound sur ce hardware ; l'hypothèse « 1.05×–1.27× » de
  la roadmap **n'est pas confirmée ici**. Détail : `roadmap/I-06-l3-vs-dram-result.md`.

---

## ⚖️ Verdicts défendables (mesurés)

1. **XENO compresse à 0.6664 (−33.4%), bit-exact**, mieux que zstd -19 (0.7714), zstd -3 (0.7756) et
   lzma -9 (0.7078), et **plus rapidement que zstd -19 / lzma -9** en multi-thread.
2. **XENO gère E=0** proprement, bit-exact.
3. **À threads-égal, XENO est ~2,2× plus lent que ZipNN et zstd -3** (46 vs ~105 MB/s) : le gain de
   XENO n'est pas la vitesse mais le ratio, et seulement face à zstd/lzma.

## 🚫 Verdicts à NE PAS claimer

4. « XENO bat toutes les baselines » → faux : ZipNN l'égale en ratio et le bat en vitesse.
5. « XENO est plus rapide car compressé » → non observé sur ce hardware (ALU-bound).
6. « ZipNN est lossless » → non vérifié ici.

## Manques restants avant soumission

- Débit sur matériel cible (serveur AVX-512, plus de cœurs) : cette machine modeste est défavorable.
- ZipNN : re-tester l'exactitude sur un wheel/buil MSVC officiel.
- Médiane sur N runs en environnement stable (pas de machine partagée) pour des débits citables.
- Mesure L3/DRAM sur poids réels plutôt que BF16 synthétique pour la décompression.

## Traçabilité

Bancs : `top10/e07_weight_compression.py`, `i04_zipnn_baseline.py`, `i03_e0_edge_cases.py`,
`i06_xeno_decomp_bw.py`, `e19_compressed_gemv.c`, `g1g3_zipnn_roundtrip_zstd3.py`,
`g2g4_fair_1thread_stats.py`. Rapports : `roadmap/I-0{2,3,4,6}-*.md`, `docs/goal/G*`.