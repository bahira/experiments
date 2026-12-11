# Plato's Key sur IRM cérébrales réelles (P7) — RÉSULTAT MESURÉ

**Date:** 2026-12-11 · **Persona:** C (Auditor) · **Système:** `top10/plato_braimmri.py`
**Question d'origine :** « Plato's Key transfère aussi sur des images de radio du cerveau ? »

## Setup (réel)

- **Images** : `achuash/brain_mri_slices` (HF Hub, 2169 IRM cérébrales ; 400 utilisées ici).
- **Deux encodeurs vision pré-entraînés** (ImageNet) sur les MÊMES images :
  - A = resnet18 (embedding 512-d)
  - B = mobilenet_v2 (embedding 1280-d)
- PCA commun D=64 (fit train), Procrustes (R,s) sur **train** (60%), évalué **held-out** (40%).
- IRM en niveaux de gris → RGB, resize 224, normalisation ImageNet.

## Résultats (mesurés)

| Métrique | Valeur | Lecture |
|---|---|---|
| N images | 400 (240 train / 160 test) | |
| échelle `s` | 0.4175 | espaces de normes très différentes |
| erreur orthogonalité `‖RRᵀ−I‖` | 1.87e-06 | R orthogonale |
| cosine held-out **raw** | **+0.2300** | encodeurs déjà un peu corrélés |
| cosine held-out **Plato** | **0.6194** | **Δ +0.3894** |
| rétention cross-encoder **top-1** | **0.7000** | hasard 0.0063 → ×111 |
| rétention **top-8** | **0.9812** | quasi parfait |

## Verdict : TRUE (mesuré) — oui, Plato's Key transfère sur des IRM cérébrales

Entre deux architectures d'encodeurs vision distinctes, sur de vraies IRM, la clé porte le cosine
held-out de 0.23 à **0.62** et la rétention top-8 à **98%**. La modalité médicale ne change rien au
mécanisme : deux encodeurs du même contenu suffisent.

## Caveats (honnêtes)

- 400 images sur 2169 ; un split 60/40 ; un run.
- Encodeurs **génériques ImageNet** (pas entraînés sur IRM) : un encodeur médical donnerait d'autres chiffres.
- PCA D=64 jette de l'information ; cosine 0.62 (pas 0.99) car les deux encodeurs voient les IRM très différemment.
- Alignment par image entière (pas de régions) ; top-1 70% = récupération exacte imparfaite mais nette.