# Plato's Key sur données réelles + ajustement de neurones — RÉSULTAT MESURÉ

**Date:** 2026-12-10 · **Persona:** C (Auditor) · **Plan:** `docs/goal/PLAN-PLATO.md` (P1–P4)
**Système:** `top10/plato_real_system.py` → `top10/plato_real_result.json`
**Comble la limite admise du repo** `xpv4-plato-telepathy` : « rotations fitted on synthetic
anchors, not real model hidden states ».

## Setup (réel)

Deux vrais modèles, même tokenizer, même hidden dim 896 :
- **A (donneur)** = Qwen2.5-0.5B (base)
- **B (receveur, « modèle au-dessus »)** = Qwen2.5-0.5B-Instruct (aligné par instruction)
Texte réel tokenisé (2048 tokens), forward réels, hidden states réels à la couche 12.
**Split train/test** sur les tokens (1024 / 1024) : la clé est fitée sur train, évaluée sur held-out
→ test **non tautologique**.

## Résultats (mesurés)

| # | Métrique | Valeur | Lecture |
|---|---|---|---|
| P1 | échelle `s` | 0.9439 | proche de 1 (espaces déjà similaires) |
| P1 | erreur orthogonalité `‖RRᵀ−I‖` | **1.66e-05** | R est bien orthogonale |
| P1 | cosine alignement **train** | 0.9985 | ajustement |
| P1 | cosine alignement **held-out** | **0.9968** | **généralise** (pas de surapprentissage) |
| P2 | rétention **top-1** (held-out) | **0.8730** | hasard = 0.0010 → ×873 le hasard |
| P2 | rétention **top-8** (held-out) | **0.9980** | quasi parfait |
| P3 | cosine(élève, maître) **raw** | 0.9851 | avant la clé |
| P3 | cosine(élève, maître) **après clé** | **0.9968** | Δ **+0.0116** |

## Ce que ça prouve

1. **Plato's Key marche sur de vrais hidden states** : R,s fittés sur train donnent 0.9968 sur
   held-out, et la rétention cross-model top-8 atteint 99.8% en requêtant l'index du donneur
   **inchangé** (identité adjointe `<Q_B, sR K_A> = <sRᵀQ_B, K_A>` vérifiée par l'usage).
2. **Ajustement de neurones** : appliquer la clé aux activations du petit modèle les rapproche
   mesurablement du modèle au-dessus sur held-out (+0.0116 cosine).

## ⚖️ Honnêteté / caveats

- Le gain P3 est **petit** (+0.0116) car base et instruct ont déjà des hidden states très proches
  (raw 0.9851 à la couche 12). La clé ne fait que polir une alignement déjà fort.
- **Une seule paire de la même famille**, une couche, un texte, 2048 tokens. Le vrai test de l'exp #20
  (« does Plato's Key transfer semantically ») demanderait **deux familles différentes**
  (Qwen ↔ GPT-2/SmolLM) → dims différentes → projection commune (PCA) d'abord.
- « Modèle au-dessus » interprété comme le modèle instruction-aligned (même dim). Un modèle
  réellement plus gros (Qwen3.5-2B, hidden ≠ 896) exige un match de dimension avant Procrustes.
- La rétention P2 est un **self-retrieval** (index = mêmes ancres que les requêtes) : 0.873 top-1 est
  un contrôle d'identité nearest-neighbor, pas une recherche open-domain.

## Pour aller plus loin (réel)

- Cross-family : projeter les deux hidden states en D=64 par PCA (fit sur train), puis Procrustes →
  répond à la question #20. Mesure : cosine held-out + rétention.
- Multi-couches : fitter une clé par couche, mesurer où le transfert est le meilleur.
- Brancher l'index XPv4 réel (au lieu de la matrice de similarité dense) pour la rétention à 1M.

---

# Cross-famille : Qwen ↔ distilgpt2 (exp #20) — RÉSULTAT MESURÉ

**Système:** `top10/plato_crossfamily.py` → `top10/plato_crossfamily_result.json`
Deux familles, hidden 896 vs 768, **tokenizers différents** → alignement par **caractère** (offset
mapping), **PCA** commun D=64 (fit train), **Procrustes** sur train, évalué held-out.
Couches : Qwen hidden_states[12] (24 couches), distilgpt2 hidden_states[3] (6 couches) = mi-profondeur.

| Métrique | Valeur | Lecture |
|---|---|---|
| caractères alignés | 4488 | ancres réelles |
| échelle `s` | 0.8390 | |
| erreur orthogonalité `‖RRᵀ−I‖` | 1.85e-06 | R orthogonale |
| cosine held-out **raw** | **-0.0029** | espaces quasi décorrélés au départ |
| cosine held-out **Plato** | **0.8542** | **Δ +0.8572** — transfert sémantique réel |
| cross-retrieval **top-1** | 0.1145 | dur |
| cross-retrieval **top-8** | **0.6515** | (hasard 0.0004) |

## Verdict : TRUE (mesuré) — Plato's Key transfère entre familles différentes

Sur du held-out, entre deux architectures et deux tokenizers distincts, la clé porte le cosine de
~0 à **0.854** et la rétention top-8 à **65%** (×1600 le hasard). C'est la réponse réelle à la
question #20 (« does Plato's Key transfer semantically? ») : **oui, partiellement**.

## Caveats
- top-1 faible (11%) : l'alignement (0.854) est bien meilleur que la récupération exacte.
- Couches à mi-profondeur de modèles de profondeurs différentes (12/24 vs 3/6) : comparable mais
  pas identique.
- Un texte, un split (50/50), un run. La PCA D=64 jette de l'information (caveat standard).
- Alignment par caractère = approximation (un caractère → hidden du token qui le couvre).