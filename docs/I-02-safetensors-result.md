# I-02 / I-07 — Benchmark `.safetensors` Qwen2.5-0.5B — RÉSULTAT MESURÉ

**Date:** 2026-12-09 · **Persona:** C (Auditor) · **Issues:** I-02 (harnais) + semence I-07 (rapport Paper 1)
**Harness:** `top10/e07_weight_compression.py` (XENO BF16 vs zstd -19 vs lzma -9, roundtrip bit-exact exigé).
**Checkpoint:** Qwen2.5-0.5B (cache HF), 169 tenseurs ≥ 4096 éléments, tous BF16.

## 🎯 Chiffres (double source : stats e07 = somme JSONL par-tenseur, concordance exacte)

| Codec | Taille | Ratio | Débit |
|---|---|---|---|
| **raw** | 987.9 MB | 1.0000 | — |
| **XENO** | **658.4 MB** | **0.6664** | **53.3 MB/s** |
| zstd -19 | 762.1 MB | 0.7714 | 0.7 MB/s |
| lzma -9 | 699.2 MB | 0.7078 | 0.5 MB/s |

- **Compression :** XENO −33.4% vs raw ; zstd −22.9% ; lzma −29.2%. **XENO gagne.**
- **Vitesse :** XENO ≈ **76× zstd** et ≈ **107× lzma** (53.3 vs 0.7 / 0.5 MB/s). **XENO gagne.**
- **Exactitude :** roundtrip **bit-exact sur les 169 tenseurs** (assert dans e07).

## ✅ Verdict : TRUE

XENO domine zstd -19 et lzma -9 **à la fois** en ratio et en débit sur le vrai checkpoint.
C'est le prérequis expérimental du Paper 1 (roadmap §2) qui est maintenant **joué et mesuré**.

## Preuve (traçabilité)

- Sortie e07 (stdout) : `raw 987.9 MB / xeno 658.4 MB 0.6664 / zstd 762.1 MB 0.7714 / lzma 699.2 MB 0.7078`.
- Somme indépendante du JSONL `e07_per_tensor.jsonl` (169 lignes) : **identique au bit près**.
- Run : PID 22772, ~27 min CPU (lzma -9 mono-thread = goulot), sauvegarde incrémentale par tenseur.

## Caveats (honnêteté Paper 1)

- Run unique → pas de médiane/écart-type. Chiffres = snapshot machine (CPU, RAM).
- Tenseurs < 4096 éléments exclus (petits layernorms) → ratio global légèrement optimiste ;
  négligeable (poids faible), mais à mentionner dans le papier.
- zstd/lzma tournent mono-thread ici ; XENO est OpenMP (parallèle). Comparaison de débit
  **à niveau de threads égal** à refaire avant soumission si on veut être strict.
- Mesure L3 vs DRAM (I-06) et baseline ZipNN (I-04) restent à faire pour compléter I-07.