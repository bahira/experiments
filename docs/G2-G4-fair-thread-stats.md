# G2 + G4 — Débit threads-égal (1 thread) + statistiques N runs

**Date:** 2026-12-10 · **Persona:** C (Auditor) · **Milestones:** G2 (fair threads) + G4 (N-run stats)
**Banc:** `top10/g2g4_fair_1thread_stats.py` · `OMP_NUM_THREADS=1` pour XENO, `threads=1` pour ZipNN,
zstd mono-thread par nature. Même 169 tenseurs BF16 de Qwen2.5-0.5B (987.9 MB raw). 3 runs complets.

## Résultats (3 runs, médiane + écart-type du débit)

| codec | ratio | médiane MB/s | std MB/s | runs individuels |
|---|---|---|---|---|
| XENO | 0.6664 | 46.1 | 19.2 | 44.7 / 46.1 / 86.1 |
| ZipNN | 0.6661 | 102.7 | 52.7 | 102.7 / 97.6 / 211.8 |
| zstd -3 | 0.7756 | 109.2 | 63.3 | 85.2 / 109.2 / 229.9 |
| zstd -19 | 0.7693 | 1.0 | 0.37 | 1.0 / 0.9 / 1.7 |

## Ce qui est VÉRIFIÉ (solide)

- **Ratios déterministes**, recoupés avec les mesures précédentes : XENO 0.6664, ZipNN 0.6661,
  zstd3 0.7756 (= valeur exacte de G1). Tailles fiables.
- **Ordre de vitesse à 1 thread** (cohérent sur les runs 0–1, non concernés par l'outlier) :
  XENO (46) < ZipNN (103) ≈ zstd3 (109) << zstd19 (1).
  → **XENO est ~2,2× plus lent que ZipNN à ratio égal, même à threads égal.** Ce n'est donc PAS
  un artefact du threading : XENO est intrinsèquement plus lent (range coding vs Huffman/zstd).

## Ce qui est FRAGILE (honnête)

- **Variance énorme** : le run 2 est ~2× plus rapide sur TOUS les codecs simultanément → cause
  machine (turbo boost / throttling thermique / charge), pas une propriété des codecs.
  std de 19 à 63 MB/s. **Médiane sur 3 runs avec 1 outlier = faible.** Les débits absolus sont
  un snapshot, pas une loi.
- Les ratios zstd19 (0.7693 ici vs 0.7714 dans e07) diffèrent légèrement : probablement un état de
  compresseur / un ordre de tenseurs différent. zstd19 ≈ 0.769–0.771, à ne pas citer au 4e chiffre.

## Socratic check
- *Vérifié ?* Ratios (déterminisme, recoupés) et ordre de vitesse (cohérent hors outlier).
- *Falsifierait ?* Un run stable sur machine dédiée où XENO ≥ ZipNN. Non observé.
- *Run vs texte ?* Les MB/s et ratios viennent de runs réels ; la conclusion « XENO plus lent »
  vient de la comparaison des runs, pas de la doc.
- *Pas vérifié ?* Le débit XENO sur matériel serveur (AVX-512, plus de cœurs) : cette machine est un
  i7-7660U modeste. Le ratio ALU:mémoire y est défavorable à XENO.

## Conclusion pour le papier
À threads égal, XENO ne gagne pas en vitesse ; sa force est le **ratio** (0.6664, bit-exact) et le fait
d'être **plus rapide que zstd -19 / lzma -9** en multi-thread. Contre ZipNN : égalité de ratio, ZipNN
plus rapide. Honnête à dire tel quel.