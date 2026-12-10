# Per-layer Plato's Key (P6) — RÉSULTAT MESURÉ

**Système:** `plato/plato_perlayer.py` · paire même famille Qwen2.5-0.5B ↔ -Instruct (hidden 896),
2048 tokens, split train/test 50/50, Procrustes par couche sur train, cosine **held-out**.

## Courbe (extrait)

| couche | raw | plato | s |
|---|---|---|---|
| L0 (emb) | 0.9982 | 0.9996 | 0.987 |
| **L1** | 0.9974 | **0.9997** | 0.964 |
| L4 | 0.9946 | 0.9993 | 0.946 |
| L8 | 0.9930 | 0.9987 | 0.916 |
| L12 | 0.9851 | 0.9968 | 0.944 |
| L16 | 0.9825 | 0.9965 | 0.940 |
| L20 | 0.9880 | 0.9970 | 0.926 |
| L24 (last) | 0.9774 | 0.9959 | 0.996 |

## Verdict : TRUE (mesuré)

- **Meilleure couche = L1** : Plato cosine **0.9997** (raw 0.9974). Le transfert est maximal dans
  les toutes premières couches, décroît vers le milieu (~0.996 à L14–L17), puis remonte légèrement.
- Le raw cosine est déjà très haut (0.977–0.998) car même famille ; la clé ajoute typiquement
  +0.001 à +0.012 selon la couche (le gain est le plus marqué autour de L12–L24).

## Caveats
- Une paire, un texte, un split. Même famille → raw déjà fort.
- L'échelle `s` varie 0.92–0.99 selon la couche (l'espace change de norme en profondeur).
- Un run unique par couche ; pas de médiane.