# Plan - GOAL : Plato's Key sur données réelles + ajustement de neurones

Objectif : combler la limite honnête du repo `xpv4-plato-telepathy` (« rotations fitted on
synthetic anchors, not real model hidden states ») et en faire un système réel : fitter Plato's Key
entre deux modèles réels sur de vrais hidden states, benchmarker la rétention cross-model (cas XPv4),
et ajuster les neurones du petit modèle vers le modèle au-dessus via la clé.

| # | Milestone | Done when | Type | État |
|---|-----------|-----------|------|------|
| P1 | Clé réelle base↔instruct | Procrustes (R,s) fitté sur hidden states réels (Qwen2.5-0.5B ↔ -Instruct, même dim 896) ; cosine d'alignement mesuré | normal | FAIT - s=0.9439, ortho err 1.7e-5, cosine train 0.9985 / held-out 0.9968 |
| P2 | Benchmark rétention cross-model | query espace B → adjoint → index A → top-k → valeur remappée ; rétention % vs baseline | normal | FAIT - top-1 0.8730, top-8 0.9980 (hasard 0.001) |
| P3 | Ajustement de neurones (modèle au-dessus) | appliquer la clé aux activations du petit pour les rapprocher du maître ; cosine avant/après mesuré | normal | FAIT - 0.9851 → 0.9968 (Δ +0.0116) held-out |
| P4 | Rapport + système consolidé | doc avec chiffres mesurés + caveats | normal | FAIT - `docs/P1-P4-plato-real.md` |
| P5 | Cross-famille (exp #20) | Qwen ↔ distilgpt2, alignement caractère + PCA + Procrustes held-out | normal | FAIT - cosine -0.0029 → 0.8542, top-8 rétention 0.6515 |
| P6 | Généralisation à D du lifting | `xpv4-plato-d128` ne dépend plus de D=128 : D paramétrable à la compilation, vérifié dans le binaire C | normal | FAIT - `-DD=<n>` (défaut 128), PASS à D=32/64/128/256/512/1024, 0 violation ; poussé (ac91aea, 25884cd) |

Ordre : P1 (socle) → P2 → P3 → P4. Règle : aucun chiffre non mesuré.
