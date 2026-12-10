# I-08 — Extraction de vraies têtes (Q,K,V) pour XPv4

**Date:** 2026-12-10 · **Persona:** C (Auditor) · **Issue:** I-08 (M9, Paper 2)
**Statut : PARTIEL** — pipeline réel et vérifié, mais 2 écarts à la spec (D=128, T).

## Ce qui a été fait (réel, vérifié)

Modèle réel : **Qwen2.5-0.5B-Instruct** (cache HF local). Texte réel tokenisé, **forward réel**
(hidden states réels), **poids réels** de `q_proj/k_proj/v_proj` de la couche 0, **RoPE réelle**
(theta=1e6), GQA répété pour aligner les têtes K,V sur Q.

Livrables (`top10/`) :
- `i08_extract_qkv.py` → `i08_qkv_L0_H2x128_T4096.npz` (q,k,v [4096, 256] float32) + `.json` (manifeste).
- `i08_export_bin.py` → `i08_qkv_D128_T4096.bin` (K,V,Q [4096,128] float32 LE, layout exact du harnais
  `K_fp32[t*128+d]`), **roundtrip vérifié exact**.

Vérifs (réelles) : toutes les valeurs finies, non dégénérées (q std 7.41, k std 30.73, v std 0.018) ;
le `.bin` relu == les arrays sauvegardés (assert).

## ⚠️ Écarts à la spec (honnêtes)

| Spec roadmap §3 | Réalisé | Écart |
|---|---|---|
| Llama-3 / Qwen2.5 | Qwen2.5-0.5B-Instruct ✅ | OK (famille) |
| D = 128 | 128 = **concat de 2 têtes réelles** de 64 | head_dim natif = 64 ; pas de vraie tête 128-wide sans Llama-3/Qwen2.5-7B |
| 64K–256K tokens | **4096** tokens | ce modèle plafonne à **32768** positions (`max_position_embeddings`) → 64K–256K impossible dessus |

## Pourquoi les écarts

- Aucun modèle D=128 natif en local (Llama-3, Qwen2.5-7B absents). La concat de 2 têtes donne des
  vecteurs 128-D **réels** mais pas issus d'une seule tête native.
- Contexte long 64K–256K : `Qwen2.5-0.5B` est limité à 32K. Il faut un modèle long-contexte
  (Qwen2.5-1M, Llama-3.1, etc.) pour la vraie mesure RULER/NIAH.

## Reste pour clore I-08

- Un modèle à tête native 128 (Llama-3) et contexte ≥64K → ré-extraire sans concat et à T réel.
- Brancher `i08_qkv_D128_T4096.bin` dans `xp_d128_gqa.c` (remplacer la génération lignes 896–919 par
  un `fread`, fixer `N_TOK=4096`) → c'est I-09 (RULER) qui utilise ces données.

## Socratic check
- *Vérifié ?* Données finies/non dégénérées, `.bin` roundtrip exact, dimensions réelles du modèle.
- *Falsifierait ?* Un décalage Q/K/V (mauvais ordre) : le roundtrip le garantit non.
- *Run vs texte ?* Shapes/stds = run réel ; « D=128 natif » = texte de spec, non atteint ici.
- *Pas vérifié ?* Que ces Q,K,V donnent un retrieval correct sous XPv4 (nécessite le branchement).