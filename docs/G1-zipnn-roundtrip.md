# G1 — Roundtrip ZipNN : NON VÉRIFIÉ bit-exact (audit honnête)

**Date:** 2026-12-10 · **Persona:** C (Auditor) · **Milestone:** G1
**Sujet:** ZipNN 0.5.4 (build mingw32 + patch terminateur NULL) sur Qwen2.5-0.5B.

## Ce qui a été mesuré (réel)

Sur `model.layers.0.mlp.down_proj.weight` (8 716 288 octets) :
`compress` → `decompress` renvoie un buffer de **même longueur** mais :
- **75 % des octets diffèrent** (6 536 269 / 8 716 288).
- `sorted(original_bytes) != sorted(back_bytes)` → ce n'est **pas** une simple permutation
  (donc pas un réordonnancement dtype/endianness).
- Les comparaisons uint16 se **contredisent entre lectures** : `np.array_equal` renvoie parfois
  True, alors que la comparaison élémentaire montre `u16[0]` orig=30874 vs back=48154 (valeurs
  différentes). Cette incohérence entre lectures = signature d'un **buffer de décompression non
  sûr en mémoire** (lecture sur mémoire réutilisée/aliasing), pas d'un bug d'interprétation.

## Verdict : UNVERIFIABLE / NON CONFORME

- Le **roundtrip ZipNN n'est pas bit-exact** sur cette plateforme ; on ne peut pas prouver qu'il est
  lossless ici. Le build mingw du cœur C de ZipNN (0.5.4) en est le suspect le plus probable.
- Ce qui **reste valide** : le **ratio** de compression ZipNN (0.6661 sur les 169 tenseurs) est une
  mesure de taille fiable (sortie de `compress` de longueur déterministe). C'est un baseline de ratio,
  **pas** un baseline d'exactitude.
- Ce qui **n'est pas** valide : affirmer « ZipNN est lossless » dans le papier sur la base de cette
  install. Il faudrait un build MSVC officiel ou un wheel précompilé pour re-tester.

## Socratic check
- *Qu'est-ce qui a été vérifié ?* Les octets du buffer décompressé vs l'original, sur un tenseur réel,
  avec copies explicites pour éviter l'aliasing.
- *Qu'est-ce qui le falsifierait ?* Un `back == rb` sur un build ZipNN officiel (wheel/MSVC).
- *Quel chiffre vient d'un run vs du texte ?* 75 % d'octets différents et la longueur : run réel.
  Le « ZipNN est lossless » : du texte (doc), non reproduit ici.
- *Qu'est-ce qui n'a pas été vérifié ?* Les 169 tenseurs un par un au niveau valeur (le probe 1
  contradictoire rend la stats globale peu fiable). Le plus sûr : re-tester sur un build officiel.

## Recommandation
Ne pas claimer l'exactitude ZipNN. Pour le Paper 1, citer ZipNN comme **baseline de ratio**
(débit + taille), et garder XENO/zstd/lzma comme baselines **bit-exact vérifiées**. Si un wheel
ZipNN officiel est dispo, rejouer G1 dessus.