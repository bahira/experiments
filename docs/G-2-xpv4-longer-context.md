# G-2 — XPv4 réel à contexte plus long (T=8960) — RÉSULTAT MESURÉ

**Date:** 2026-12-11 · **Persona:** C (Auditor) · **Milestone:** G-2
**Données:** vraies Q,K,V Qwen2.5-0.5B à **T=8960** tokens (2,2× plus que 4096 ; tronqué à un
multiple de PAGE_SZ=256). Même harnais `xpv4_real/`, M=2 têtes concaténées → D=128.

## Résultats (hits = argmax XPv4 == brute-force FP32)

| probe d'argmax | B=1 | B=8 | B=16 | speedup B=16 | min_cos | dlogZ |
|---|---|---|---|---|---|---|
| int8 (défaut) | 1/1 | 2/8 | **4/16** | 31.5x | 0.9948 | 1.71 |
| **FP32 (+ rerank)** | 1/1 | 8/8 | **16/16** | 30.5x | 1.0000 | 0.00 |

## Lecture

- **Le contexte plus long ne change pas la conclusion** : int8 reste 4/16, FP32 reste 16/16.
  L'échec de l'argmax int8 est **indépendant de T** (même nombre de hits corrects).
- **Le pruning paie davantage à long contexte** : speedup B=16 passe de ~3.5× (T=4096) à ~30×
  (T=8960), car plus de pages peuvent être élaguées. Confirmé à probe FP32 exact.
- Cause toujours = quantification des clés Tier-0 dans le probe (déjà prouvée en P-9).

## Caveats
- T=8960 (texte épuisé avant 16384) ; D=128 = concat 2 têtes ; un run.
- Machine partagée (un job vision tournait) → les temps absolus sont bruités ; les hits/cos sont exacts.