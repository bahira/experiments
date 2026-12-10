# XPv4 sur vraies Q,K,V — sonde de correction (M9 / I-09 préliminaire)

**Date:** 2026-12-10 · **Persona:** C (Auditor) · **Statut : trouvaille réelle, à creuser**

## Setup

Harnais `xpv4-d128` câblé pour lire mes vraies Q,K,V (`top10/i08_qkv_D128_T4096.bin`, issues de
Qwen2.5-0.5B : forward + poids + RoPE réels). Patch : remplacer la génération synthétique
(`xp_d128_gqa.c` lignes 896–919) par un `fread` ; compiler `-DN_TOK=4096`. Copie dans
`top10/xpv4_real/` (repo source non touché). Machine : i7-7660U.

## Mesures réelles (argmax XPv4 vs brute-force FP32)

| config | B=1 | B=8 | B=16 | min_cos | max dlogZ |
|---|---|---|---|---|---|
| défaut (int8 tier0, DSCALE=10) | 1/1 | 2/8 | **4/16** | 0.9948–0.9986 | 0.998–1.707 |
| DSCALE=100 (moins de pruning) | 1/1 | 2/8 | 4/16 | idem | idem |
| DSCALE=1000 (pruning quasi nul) | 1/1 | 2/8 | 4/16 | idem | idem |
| **+ XP_FP32_RERANK** | 1/1 | 2/8 | **4/16** | **1.000000** | **0.00000** |

## Lecture (ce que chaque chiffre prouve)

1. **Le wiring est correct** : B=1 donne hits=1/1, et avec rerank `min_cos=1.0`, `dlogZ=0.0`
   (V et logZ **exacts**). Le pipeline lit bien K,V,Q dans le bon ordre.
2. **Ce n'est PAS le pruning** : à DSCALE=1000 (cutoff quasi nul), hits identiques (4/16).
3. **Ce n'est PAS la valeur ni le logZ** : avec rerank ils sont exacts (cos=1, dlogZ=0) et
   **l'argmax reste faux**. Donc l'erreur est dans la **sélection de l'argmax**, en amont du rerank.
4. Cause la plus probable : la **quantification int8 de Tier-0** des clés (le « Top-8 probe » lit
   Tier-0, README l.326). Sur des vraies têtes d'attention, les scores sont quasi-égaux (attention
   diffuse) → l'erreur int8 départage mal, alors qu'en synthétique un **needle** injecté sépare
   nettement le max (hits 16/16 trivialement).

## ⚖️ Verdict : TRUE (mesuré) — le claim « argmax toujours juste » NE tient PAS sur données réelles

Sur données synthétiques à needle, XPv4 a hits=16/16. Sur de vraies Q,K,V sans needle, hits=4/16
(int8) ou 0/16 (int4) même sans pruning et avec value/logZ exacts ; **16/16 avec un probe FP32**.
C'est un **écart synthétique→réel** réel pour le Paper 2, et sa cause est identifiée : la
quantification des clés Tier-0 dans le probe d'argmax.

## Caveats (honnêtes)

- D=128 obtenu par concat de 2 têtes de 64 (pas une tête native 128) — géométrie légitime mais pas
  identique à Llama-3.
- T=4096 (le modèle plafonne à 32K). Un contexte plus long pourrait changer la distribution.
- Un run par config. La conclusion « argmax int8 » est une **hypothèse étayée** (rerank exact + hits
  invariants au pruning), pas encore prouvée par isolation (ex. désactiver l'int8 du probe).
- Spec RULER/NIAH complète (I-09/I-10) reste à faire : elle exige un modèle long-contexte D=128 natif.

## Prochaine étape pour confirmer

Isoler le probe d'argmax : le forcer en FP32 (ou compter combien de fois le vrai max est dans les
chunks ouverts). Si le vrai max est ouvert mais non élu → bug/probe int8 ; s'il n'est pas ouvert →
bound invalide sur données réelles. Les deux sont informatifs.

## Confirmation par escalade de quantification (mesurée)

Avec `XP_FP32_RERANK` (value/logZ exacts dans tous les cas), on fait varier la précision Tier-0 :

| Tier-0 | B=1 | B=8 | B=16 | min_cos | dlogZ |
|---|---|---|---|---|---|
| int8 (défaut) | 1/1 | 2/8 | 4/16 | 1.000000 | 0.0 |
| **int4** (`D128_INT4=1`) | **0/1** | **0/8** | **0/16** | 1.000000 | 0.0 |

Plus les clés sont quantifiées, moins l'argmax est juste (4/16 → 0/16), **à value et logZ exacts**.
C'est la preuve directe que la sélection de l'argmax est limitée par la **précision des clés Tier-0**,
pas par le pruning ni par l'agrégation. Corollaire testable : un probe d'argmax en FP32 devrait
donner 16/16.

## ✅ Preuve finale : probe FP32 (mesuré)

Patch `-DPROBE_FP32` : même ensemble de pages ouvertes, mais le score du probe est calculé en FP32
exact (`fp32_dot_128(q_f32, K_fp32 + tok*D)`). Résultat (`XP_FP32_RERANK` aussi activé) :

| probe Tier-0 | B=1 | B=8 | B=16 | min_cos | dlogZ | speedup B=16 |
|---|---|---|---|---|---|---|
| int8 | 1/1 | 2/8 | **4/16** | 1.0 | 0.0 | 4.0x |
| int4 | 0/1 | 0/8 | **0/16** | 1.0 | 0.0 | 4.3x |
| **FP32** | 1/1 | **8/8** | **16/16** | 1.0 | 0.0 | **3.5x** |

**Conclusion prouvée** : l'argmax est exact (16/16) avec un probe FP32, tout en gardant le pruning
(speedup 3.5x à B=16). L'unique source d'erreur d'argmax était la quantification int8/int4 des clés
Tier-0. Le pruning lui-même est sain sur données réelles.