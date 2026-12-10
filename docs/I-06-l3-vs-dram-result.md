# I-06 — Mesure honnête L3 vs DRAM — RÉSULTAT MESURÉ

**Date:** 2026-12-10 · **Persona:** C (Auditor) · **Issue:** I-06 (M7, Paper 1)
**Machine:** Intel i7-7660U (Kaby Lake, 2 cœurs/4 threads, **4 MiB L3**), 16 GB RAM.
**Deux mesures réelles, complémentaires :**

## 1) GEMV compressé vs Raw 4-acc FMA — `top10/e19_compressed_gemv.c` (compilé gcc -O3 -mavx2 -mfma)

`dot_raw` = 4 accumulateurs = le « Raw 4-acc FMA ». Chemins compressés = Top7-3Bit (1.375 B/poids).
ms par GEMV (best-of, N = 128 KiB → 32 MiB, traverse L3=4 MiB) :

| N (poids) | raw | fused | avx2 | avx2/raw |
|---|---|---|---|---|
| 65 K (128 KiB, cache) | 0.080 | 0.422 | 0.218 | 2.71× |
| 1 M (2 MiB, L3) | 1.366 | 7.121 | 4.038 | 2.96× |
| 16 M (32 MiB, DRAM) | 24.31 | 123.1 | 71.58 | 2.94× |

→ **Le GEMV compressé est ~2,9× PLUS LENT que raw sur toute la plage** (l'unpack 3-bit est ALU-bound,
même en DRAM). Exactitude vérifiée vs f64 (err ≤ 1.4e-4).

## 2) Décompression XENO vs bande passante brute — `top10/i06_xeno_decomp_bw.py`

BF16 synthétique gaussien, compressé via `xeno_py`, décompressé (best-of), roundtrip assert.
rawBW = lecture séquentielle numpy (plafond mémoire).

| taille | rawBW GB/s | XENO décomp GB/s | ratio | comp ratio | régime |
|---|---|---|---|---|---|
| 1 MB | 5.81 | 0.44 | 0.077 | 0.6618 | L3 |
| 4 MB | 4.28 | 0.47 | 0.109 | 0.6620 | L3 |
| 16 MB | 3.83 | 0.48 | 0.125 | 0.6621 | NT-seuil |
| 64 MB | 3.38 | 0.40 | 0.119 | 0.6621 | DRAM |
| 256 MB | 2.99 | 0.41 | 0.139 | 0.6621 | DRAM |

→ La hiérarchie mémoire est **visible dans rawBW** (5.81→2.99 GB/s, L3→DRAM). **XENO décomp reste
plat ~0.4 GB/s → compute-bound (range decoding), pas memory-bound.** Ratio 7.7→13.9% du raw ; il
remonte avec la taille car le raw s'écroule en DRAM pendant que XENO ne ralentit pas.

## ⚖️ Verdict : TRUE (mesuré) — mais l'hypothèse « 1.05×–1.27× » N'EST PAS CONFIRMÉE ici

- Les deux chemins compressés (GEMV Top7-3Bit, décompression XENO) sont **ALU-bound sur cette
  machine**, pas memory-bound. La réduction de trafic mémoire de la compression **ne se traduit pas
  en gain de vitesse** → le « 1.05×–1.27× vs Raw 4-acc FMA » de la roadmap n'est **pas reproduit**.
- C'est un résultat **honnête à Assumer** pour le Paper 1 : le benefit « compresser → plus rapide en
  DRAM-bound » dépend du ratio ALU:mémoire du hardware. Sur ce i7-7660U modeste, non.

## Caveats

- Run unique, best-of peu de rounds (5–20). Pas de médiane.
- Mesure 2 avec BF16 **synthétique** (le comportement mémoire dépend de la taille, pas des valeurs ;
  le comp ratio 0.662 est cohérent avec le 0.6664 réel d'e07).
- Le « 1.05×–1.27× » provient probablement d'un **autre hardware** (serveur, ratio ALU:mémoire
  différent) ou d'un **autre kernel** (décompression pure vs GEMV). À re-mesurer sur la cible du papier.
- e19 = prototype Top7-3Bit, pas le codec v7 final ; la mesure 2 couvre le codec XENO réel.