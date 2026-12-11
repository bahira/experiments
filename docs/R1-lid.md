# R-1 -- Local intrinsic dimension of embeddings

Levina-Bickel MLE per layer on Qwen2.5-0.5B hidden states (1024 tokens).

- **Median LID ~ 1.7-2.3** across layers (low intrinsic dimension vs the 896 embedding width).
- LID rises slightly with depth (early ~1.7, late ~2.0).
- **The MEAN is unreliable** (outliers 2007/207/137 even after exact-duplicate removal): repeated text
  leaves near-duplicate tokens whose log distance ratios blow up the MLE. Only the median is trustworthy.
- **Multi-k stability** (last layer): k=5 -> 2.52, k=10 -> 2.02, k=20 -> 1.71 (median). The estimate
  drifts down as k grows -- the known MLE bias -- so LID is ~2, not a precise constant.

Verdict: intrinsic dimension is a small fraction of 896 (median ~2), consistent with the known
low-dimensionality of transformer representations. Mean LID = not reported (unstable).
