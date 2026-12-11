# R-1 -- Local intrinsic dimension of embeddings

Levina-Bickel MLE per layer on Qwen2.5-0.5B hidden states (1024 tokens).

- **Median LID ~ 1.7-2.3** across layers (low intrinsic dimension vs the 896 embedding width).
- LID rises slightly with depth (early ~1.7, late ~2.0).
- **The MEAN is unreliable** (nan at L0, outliers 2007/207/137): the repeated-text corpus creates
  near-duplicate tokens whose log distance ratios blow up the MLE. Only the median is trustworthy.
- Fix for a clean mean: dedupe points or use diverse text. Not yet done.

Verdict: intrinsic dimension is a small fraction of 896 (median ~2), consistent with the known
low-dimensionality of transformer representations. Mean LID = not reported (unstable).
