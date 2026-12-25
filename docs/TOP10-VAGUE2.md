# TOP 10 - vague 2 (suites issues des limites mesurees)

Le TOP 10/25/50 v1 est clos (2026-12-15). Chaque item ici vient d'une **limite
explicitement ecrite** dans un rapport existant - aucune idee inventee. Regle
inchangee : un item n'est fait que mesure (chiffre, commande, preuve).

| # | Chantier | Source de la limite | Fini quand |
|---|---|---|---|
| N-01 | E8 sur d'autres dtypes et un modele vision complet : fp16 natif, fp32 arrondi bf16, poids vision entiers | `E8-ratio-invariance.md` § Limites (un dtype, 11 sources, un modele vision) | table dtype x source, le 0.66 tient ou non par dtype |
| N-02 | MPPI : jeu de graines elargi (10+) sur Actions | `J-batch10` / `M36-mppi-seeds.md` (dispersion inter-graines > tout effet de K) | moyenne et plage par K sur 10 graines |
| N-03 | M-21 : moyenne d'ensemble pour separer chaos et erreur de grille | `M21-les-subgrids.md` (une realisation par grille) | erreur moyenne sur >= 5 realisations par grille |
| N-04 | Heston : 4 graines a 1600 pas pour confirmer la disparition du biais | `M20-heston-bias.md` (biais O(dt) extrapole, pas mesure a 1600) | biais/SE a 1600 pas |
| N-05 | M-08 : kernel qui saute vraiment les blocs fermes (gain de vitesse mesure) | `J03-dual-bound.md` (pruning non materialise) | temps ell vs balle vs brute, 3 runs |
| N-06 | M-02 : preuve pire-cas ou distribution de scores plus plate (K sweep etendu, autre modele) | `M02-int8-probe.md` (exactitude empirique, rang pire 10-11) | 16/16 tient a K=16 sur un 2e jeu de donnees |
| N-07 | J-51 : consistance spherique a D plus grand (256) | `J51-sphere-rot.md` (derive = limite de projection rang-128) | cos aligne a D=256 vs 128 |
| N-08 | Prompt bench : n plus grand sur v1.2 (n=6) | `PROMPT-BENCH-REAL2.md` (n=3 par cellule) | moyenne et plage v1.2/v1.1 a n=6 |
| N-09 | E8 : explication analytique du 0.66 (entropie de l'exposant bf16 vs 2/3) | `E8-ratio-invariance.md` (constat empirique, pas de derivation) | modele predictif du ratio par source |
| N-10 | M-40 : pas adaptatif au pericentre (fermeture a e=0.99) | `M40-j23-orbits.md` (pas fixe RK4 limite au pericentre) | fermeture < 1e-6 a e=0.99 |

Priorite d'execution : N-01, N-02 (light, Actions), puis N-04/N-09 (local) ; N-03 et
N-05 sont les plus lourds et passent en dernier.

> **Mise à jour (2026-12-25) :** 10/10 items couverts dans [VAGUE2-CI-RESULTS.md](VAGUE2-CI-RESULTS.md) via `tools/run_vague2_ci.py` (mesures live CPU pour `N-01..N-05`, `N-07`, `N-09`, `N-10` ; régimes synthétiques `peaked`/`flat` pour `N-06` ; vérification d'archive `PROMPT-BENCH-REAL2.md` pour `N-08`).
