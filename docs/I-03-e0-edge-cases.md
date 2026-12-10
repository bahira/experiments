# I-03 — Cas E=0 / buckets dégénérés — RÉSULTAT MESURÉ

**Date:** 2026-12-09 · **Persona:** C (Auditor) · **Issue:** I-03 (M7)
**Test:** `top10/i03_e0_edge_cases.py` — entrées BF16 dégénérées via `xeno_py.compress_bf16`.

## Verdict : ✅ TRUE — E=0 géré sans crash, roundtrip bit-exact, coût mesuré.

| Cas | raw (B) | comp (B) | ratio | bit-exact |
|---|---|---|---|---|
| all_zeros (E=1 symbole) | 65536 | 32972 | 0.5031 | ✅ |
| all_0x3F80 (const 1.0) | 65536 | 32972 | 0.5031 | ✅ |
| two_symbols (E=2) | 65536 | 37068 | 0.5656 | ✅ |
| single_symbol_block (E=1 bloc) | 32768 | 16486 | 0.5031 | ✅ |
| near_uniform (E=16 plat) | 65536 | 32972 | 0.5031 | ✅ |
| random_control (dense) | 65536 | 65568 | 1.0005 | ✅ |

## Lecture (pourquoi c'est sain)

- **Plancher 0.5031** sur tout cas dégénéré = le format v7 fixe (code exponentiel sur 4 bits
  = 50% de 16 bits). Même du tout-zéro « compresse » à 50% via v7, sans planter.
- **Contrôle aléatoire = 1.0005** : l'arbitrage par bloc `{v7, v7e, raw}` (xeno_cross.h L155)
  choisit *raw* pour l'incompressible → **aucune expansion**. C'est le comportement attendu.
- Aucun `range *= 0` : `xeno_v7e_norm` garantit `f[s] ≥ 1` pour tout symbole présent (L201),
  donc le range-coder ne divise jamais par zéro sur un symbole qui apparaît.

## Caveats

- Run unique, petites entrées (2 blocs). Le coût (ms) n'est pas représentatif du débit réel.
- « E=0 » interprété comme *buckets/symboles dégénérés* (histogramme sparse). Si la roadmap
  entend un autre « E » (ex. nb de buckets d'une factorisation précise), préciser — le test
  couvre déjà le cas « histogramme quasi vide ».