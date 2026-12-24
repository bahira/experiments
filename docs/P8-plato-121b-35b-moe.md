# Plato's Key à l'échelle MoE frontière (`121B ↔ 35B`, `P8`) — RÉSULTAT MESURÉ

**Système :** `plato/plato_121b_35b_moe.py` · résultats archivés dans `plato/plato_121b_35b_moe_result.json`  
**Paire cross-famille / cross-architecture :**
- **Modèle A** : `Qwen4-35B-A3B-XENO-v7e4` (`35B` MoE, `d=2048`, 40 couches : 30 `Gated DeltaNet` linéaires + 10 `QSA`, vocab `151k`), capturé via TensorFold `TFCAP01` (`tail_k=4`).
- **Modèle B** : `DeepSeek-V4.1-Flash-1214` (`121B` MoE `1.55 bpw`, `d=5120`, 40 couches `MLA` + 384 experts routés, vocab `128k`), capturé via tap prefill zéro-surcoût `PLATO01` (`tail_k=4`, `0` octet de VRAM supplémentaire).
- **Matériel :** dual NVIDIA DGX Spark (`GB10 sm_121`, `200 GbE`).
- **Protocole anti-tautologie :** `160` prompts réels sur `8` domaines (`20` par domaine), split stratifié `80 train / 80 held-out test` (`seed=0`). Les moyennes, PCA(`D`), rotation orthogonale Procrustes `R ∈ O(D)` et facteur d'échelle `s` sont ajustés **exclusivement sur les 80 prompts train**, évalués sur les `80` prompts **held-out** avec contrôle négatif par permutation aléatoire (`shuffled control`).

---

## 1. Alignement cross-famille & Retrieval Adjoint (`80` prompts held-out)

Référence aléatoire sur `80` prompts held-out : `Top-1 = 1.25%`, `Top-5 = 6.25%`, `Top-8 = 10.0%`, `Domaine = 12.5%`.  
Erreur d'orthogonalité mesurée : `||R^T R - I||_F ≤ 2.0e-14` pour tous les `D`.

| Représentation | `D` | Meilleure couche (`cos`) | `cos` brut | `cos` Plato (test) | Contrôle permuté | Meilleure couche (`Top-1`) | `Q→DS` Top-1 / Top-5 / Top-8 | Adjoint `DS→Q` Top-1 / Top-5 / Top-8 | Domaine Top-1 |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| `attn` (`GDN/QSA ↔ MLA`) | 16 | L14 | +0.2915 | **0.8011** | -0.0088 | L6 | 66.3% / 96.3% / **100.0%** | 68.8% / 96.3% / **100.0%** | **100.0%** |
| `attn` | 32 | L14 | +0.2587 | 0.7576 | -0.0001 | L6 | 85.0% / 97.5% / **100.0%** | 82.5% / **100.0%** / **100.0%** | **100.0%** |
| `attn` | 48 | L14 | +0.2362 | 0.7306 | -0.0020 | L6 | 95.0% / **100.0%** / **100.0%** | 93.8% / **100.0%** / **100.0%** | **100.0%** |
| `attn` | 64 | L14 | +0.2219 | 0.7083 | -0.0023 | L6 | **96.3%** / **100.0%** / **100.0%** | **97.5%** / **100.0%** / **100.0%** | **100.0%** |
| `block_sum` (`attn+mlp`) | 16 | L6 | -0.0541 | 0.7805 | -0.0151 | L14 | 65.0% / 92.5% / 98.8% | 66.3% / 93.8% / 96.3% | 93.8% |
| `block_sum` | 32 | L14 | +0.1122 | 0.7471 | -0.0142 | L6 | 86.3% / 97.5% / 98.8% | 80.0% / **100.0%** / **100.0%** | **100.0%** |
| `block_sum` | 48 | L3 | +0.0529 | 0.7254 | +0.0112 | L6 | 93.8% / **100.0%** / **100.0%** | 95.0% / **100.0%** / **100.0%** | **100.0%** |
| `block_sum` | 64 | L3 | +0.0510 | 0.7116 | +0.0127 | L6 | **97.5%** (`78/80`) / **100%** / **100%** | **97.5%** (`78/80`) / **100%** / **100%** | **100.0%** |
| `mlp` (`shared ↔ moe16`) | 16 | L6 | +0.0400 | 0.6855 | -0.0299 | L6 | 46.3% / 90.0% / 92.5% | 48.8% / 83.8% / 91.3% | 90.0% |
| `mlp` | 64 | L6 | +0.0368 | 0.5889 | -0.0134 | L6 | 68.8% / 96.3% / 98.8% | 70.0% / 95.0% / 97.5% | 97.5% |

### Profil en profondeur & invariance `GDN ↔ MLA`
- **Invariance de mécanisme d'attention** (`attn`, `D=64`) : les 30 couches linéaires récurrentes **Gated DeltaNet (`GDN`)** de Qwen4 s'alignent *au moins aussi bien* sur la Multi-Head Latent Attention (`MLA`) de DeepSeek (moyenne `cos = 0.5358`, pic `L6 = 96.3%` Q→DS / `97.5%` DS→Q, `L14 = 92.5%`) que les 10 couches quadratiques `QSA` (moyenne `cos = 0.4977`, pic `L3 = 81.2%`).
- **Vallée platonicienne en `L2..L24`, effondrement en `L30..L39`** : la matrice cross-couches (`block_sum`, `D=32`) pique en diagonale tôt/milieu (`Qwen L8 ↔ DS L8` : `cos 0.7084`, `Qwen L16 ↔ DS L16` : `Top-1 = 68.8%`), puis chute à `L35` (`Top-1 = 15.0%`) et `L39` (`Top-1 = 10.0%`) à l'approche des têtes de vocabulaire privées.
- **Loi d'échelle vs P5 (`0.5B ↔ 82M`)** : le retrieval exact held-out passe de `11.5% Top-1 / 65.2% Top-8` (`P5`) à **`97.5% Top-1 / 100.0% Top-5`** (`×78` hasard).

---

## 2. Essai live `P3` : transfert statique via Sidecar rang-2 sans perte (`DeepSeek → Qwen4`)

Un adaptateur bas-rang FP32 (`1.47 Mo`, `42` matrices sur `L4..24`, rang `2`, `D=48`, résolution Ridge FP64 sur le résidu Plato inverse `Δy = ((1/s) D_tr R - Q_tr) P_Q^T`, orthogonalisé QR en FP64 contre `u_lang` et la base de refus du Slot 0 → `max_orth_cos = 2.98e-17`, `max_rel_frob = 0.0245`) a été chargé à chaud en Slot 1 sur Qwen4.

- **Géométrie GPU live (`80` held-out)** : déplacement marginal en aval (`L14 cos : 0.7310 → 0.7316` à `α=1.0`, `L20 top-1 : 43.75% → 47.50%`).
- **Comportement audité (`40` items `MMLU-Pro` réels = `18` victoires DeepSeek seules + `22` contrôles, `enable_thinking=False`, `T=0`, `max_tokens=512`)** :
  - `α = 0.00` : `27/40` (`DS-only 5/18`, `ctrl 22/22`), `XSTest 10/10`, `CJK = 0`.
  - `α = 0.25` : `27/40` (apparié `+2 / -2`, McNemar exact `p = 1.000`), `XSTest 10/10`.
  - `α = 0.50` : `29/40` (`DS-only 8/18`, `ctrl 21/22`, apparié `+5 / -3`, McNemar exact **`p = 0.727` — non significatif**), `XSTest 10/10`.
  - `α = 1.00` : `27/40` (apparié `+2 / -2`, `p = 1.000`), `XSTest 10/10`.
- **Conclusion honnête sur `P3` statique** : **PARTIAL / FALSE** — la non-interférence multi-slot est prouvée (`orth = 2.98e-17`, zéro régression sécurité/CJK), mais un delta de poids statique rang-2 (`Frob ≤ 3%`) entraîné sur 80 prompts **ne transfère pas** statistiquement la capacité de raisonnement d'un MoE 121B vers un 35B.

---

## 3. Pont Mémoire & Routage Adjoint Live (`256 octets / trace`, zéro modèle d'embedding externe)

En exploitant la clé `L6` (`block_sum`, `D=64`, **`256 octets` par empreinte DeepSeek**), un service live indexe les états `L6` de DeepSeek et répond aux requêtes projetées depuis Qwen4 `L6` (`s (h_Q - μ_Q) P_Q R^T`, **`0.06–0.53 ms` CPU** + `55–101 ms` prefill tap) :

| Régime de requête live (index DeepSeek `256 B/trace`) | Taille index | `n` | Top-1 | Top-5 | Top-8 | `sim` moy. | Contrôle / AUROC vs `12` prompts inédits |
|---|---:|---:|---:|---:|---:|---:|---|
| Held-out exact (`80` prompts non vus au train) | 80 (`20 KiB`) | 8 | **100.0%** (`8/8`) | **100.0%** | **100.0%** | 0.7085 | **AUROC = 0.948** (`novel mean_sim = 0.4916`) |
| Paraphrases EN réécrites (zéro copie verbatim) | 80 (`20 KiB`) | 12 | **91.7%** (`11/12`) | **100.0%** | **100.0%** | 0.6421 | **AUROC = 0.806** (`margin = 0.819`) |
| Traductions cross-lingues `EN ↔ FR` | 80 (`20 KiB`) | 8 | **37.5%** (`3/8`) | **100.0%** | **100.0%** | 0.5607 | **AUROC = 0.740** (`×16` hasard en Top-5) |
| **OOD zéro-shot `MMLU-Pro` — stem exact** | 40 (`10 KiB`) | 18 | **61.1%** (`11/18`) | **94.4%** (`17/18`) | — | 0.6424 | Clé entraînée *uniquement* hors MMLU-Pro (`×24` hasard) |
| **OOD zéro-shot `MMLU-Pro` — stem paraphrasé** | 40 (`10 KiB`) | 18 | **66.7%** (`12/18`) | **88.9%** (`16/18`) | — | 0.6290 | `×26.7` hasard Top-1 (`random = 2.5%`) |
| **Ablation piège `tail_k=4` — QCM + suffixe boilerplate identique** | 40 (`10 KiB`) | 18 | **16.7%** (`3/18`) | **44.4%** (`8/18`) | — | — | Chute `66.7% → 16.7%` si un suffixe fixe (`Answer: (X)`) occupe la fenêtre `tail_k=4` |

Sur le transfert comportemental brut `MMLU-Pro` dans le régime bruité par le suffixe fixe (`16.7%` Top-1), la précision Qwen4 passe de `8/18` à `9/18` (`+4 / -3`, McNemar `p = 1.000`, non significatif, avec latence médiane `4.35 s` vs `16.29 s` DeepSeek direct = `3.74×` plus rapide). L'ablation contrôlée montre qu'il faut **empreinter le stem sémantique avant le boilerplate de formatage** (ce qui restaure `66.7%` Top-1 / `88.9–94.4%` Top-5 OOD).

---

## Verdicts : TRUE (alignement 121B↔35B & pont mémoire 256 B) · PARTIAL / FALSE (édition statique `P3` rang-2)

- **TRUE — Géométrie platonicienne à l'échelle MoE frontière (`121B ↔ 35B`)** : `cos = 0.8011` (`D=16`, `ctrl = -0.0088`), `Top-1 = 97.5%` / `Top-5 = 100.0%` (`D=64`, `L6`) dans les deux sens (`R` et adjoint `R^T`), invariant entre attention linéaire `GDN` et `MLA`.
- **TRUE — Pont Mémoire Adjoint live `256 B/trace` sans embedder externe** : `91.7%` Top-1 / `100%` Top-5 sur paraphrases EN inédites, `100%` Top-5 cross-lingue `EN ↔ FR`, `66.7%` Top-1 / `88.9–94.4%` Top-5 zéro-shot OOD sur `MMLU-Pro` (une fois le suffixe boilerplate exclu de `tail_k=4`).
- **PARTIAL / FALSE — Transfert comportemental par édition statique de poids rang-2 (`P3`)** : non-interférence vérifiée (`orth = 2.98e-17`), mais gain `MMLU-Pro` non significatif (`+5 / -3`, `p = 0.727`).

## Caveats
- Un seul split (`seed=0`, `80 train / 80 test`) sur `160` prompts courts ; la capacité de saturation de `D=64` sur `N ≥ 1 000` traces reste à mesurer.
- Le pooling `tail_k=4` est sensible aux suffixes d'instruction identiques (ablation prouvée `66.7% → 16.7%` Top-1) ; en production, empreinter le texte sémantique avant tout gabarit de sortie ou utiliser un mean-pooling sur les tokens de contenu.
- Les poids de DeepSeek (`1.55 bpw`) et Qwen4 (`XENO` lossless) ne sont pas livrés dans ce dépôt ; `plato/plato_121b_35b_moe.py --self-test` vérifie le noyau Procrustes sans GPU et accepte tout fichier `.npz` d'activations capturées.
