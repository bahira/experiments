"""Plato's Key at Frontier MoE Scale: DeepSeek-V4.1-Flash (121B, d=5120) <-> Qwen4-35B-A3B (35B, d=2048).

Cross-family, cross-architecture, 40-layer alignment and Adjoint Memory evaluation:
  - Model A: Qwen4-35B-A3B (35B MoE, d=2048, 40 layers: 30 linear Gated DeltaNet + 10 QSA, vocab 151k)
  - Model B: DeepSeek-V4.1-Flash-1214 (121B MoE, d=5120, 40 layers MLA + 384 routed experts, vocab 128k)
  - Non-tautological 50/50 stratified split (160 real prompts across 8 domains -> 80 train / 80 held-out test, seed=0)
  - PCA(D) + orthogonal Procrustes (R, s) fit strictly on train; evaluated on held-out test
  - Negative control: random permutation of held-out pairing (shuffled control)
  - Bidirectional adjoint retrieval: Q->DS (<s R^T Q_q, K_d>) and DS->Q (<(1/s) R Q_d, K_q>)

Usage:
  # Reproduce full 40-layer metrics from captured hidden states (.npz):
  python plato/plato_121b_35b_moe.py --captures captures_160_ds_qwen4.npz --out plato/plato_121b_35b_moe_result.json

  # Run fast deterministic self-test (no GPU / weights required):
  python plato/plato_121b_35b_moe.py --self-test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def pca_fit(X: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit PCA(d) in float64 strictly on training matrix X [N, width]."""
    X64 = X.astype(np.float64)
    mu = X64.mean(axis=0)
    Xc = X64 - mu
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    total_var = float((S ** 2).sum())
    var_exp = float((S[:d] ** 2).sum() / max(total_var, 1e-12))
    return mu, Vt[:d].T, var_exp


def fit_eval_plato(
    Q_tr: np.ndarray,
    D_tr: np.ndarray,
    Q_te: np.ndarray,
    D_te: np.ndarray,
    dom_te: np.ndarray,
    d: int,
    seed: int = 0,
) -> dict:
    """Fit PCA(d) + orthogonal Procrustes (R, s) on train; evaluate held-out + shuffled control."""
    mq, Pq, vq = pca_fit(Q_tr, d)
    md, Pd, vd = pca_fit(D_tr, d)

    Qtr_p = (Q_tr.astype(np.float64) - mq) @ Pq
    Dtr_p = (D_tr.astype(np.float64) - md) @ Pd
    Qte_p = (Q_te.astype(np.float64) - mq) @ Pq
    Dte_p = (D_te.astype(np.float64) - md) @ Pd

    # Orthogonal Procrustes: minimize ||s Q R^T - D||_F subject to R^T R = I
    C = Qtr_p.T @ Dtr_p
    U, S, Vt = np.linalg.svd(C)
    R = Vt.T @ U.T
    s = float(S.sum() / max((Qtr_p ** 2).sum(), 1e-12))
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(d)))

    def mean_cos(A: np.ndarray, B: np.ndarray) -> float:
        an = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
        bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
        return float((an * bn).sum(axis=1).mean())

    def retrieval(A: np.ndarray, B: np.ndarray) -> dict:
        an = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
        bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
        sim = an @ bn.T
        order = np.argsort(-sim, axis=1)
        idx = np.arange(len(A))
        return {
            "top1": float((order[:, 0] == idx).mean()),
            "top5": float(np.mean([idx[i] in order[i, :5] for i in range(len(A))])),
            "top8": float(np.mean([idx[i] in order[i, :8] for i in range(len(A))])),
            "domain_top1": float((dom_te[order[:, 0]] == dom_te).mean()),
        }

    # Raw baseline (before rotation R)
    cos_raw = mean_cos(Qte_p, Dte_p)
    # Plato-aligned forward (Q -> DS) and adjoint (DS -> Q)
    Qtr_mapped = s * Qtr_p @ R.T
    Qte_mapped = s * Qte_p @ R.T
    Dte_adjoint = (Dte_p @ R) / max(s, 1e-12)

    cos_train = mean_cos(Qtr_mapped, Dtr_p)
    cos_plato = mean_cos(Qte_mapped, Dte_p)

    # Shuffled negative control on held-out pairing
    rng = np.random.default_rng(seed + 1337)
    perm = rng.permutation(len(Dte_p))
    cos_ctrl = mean_cos(Qte_mapped, Dte_p[perm])

    return {
        "D": d,
        "s": s,
        "ortho_err": ortho_err,
        "var_exp_qwen": vq,
        "var_exp_ds": vd,
        "cos_train": cos_train,
        "cos_raw": cos_raw,
        "cos_plato": cos_plato,
        "cos_ctrl": cos_ctrl,
        "qwen_to_ds": retrieval(Qte_mapped, Dte_p),
        "ds_to_qwen_adjoint": retrieval(Dte_adjoint, Qte_p),
    }


def run_on_captures(npz_path: Path, dims: tuple[int, ...] = (16, 32, 48, 64), seed: int = 0) -> dict:
    z = np.load(npz_path)
    H_Q_attn, H_Q_shared = z["H_Q_attn"], z["H_Q_shared"]
    H_D_attn, H_D_moe = z["H_D_attn"], z["H_D_moe"]
    n_layers, n_total, _ = H_Q_attn.shape
    n_domains = 8
    per_dom = n_total // n_domains
    domains = np.repeat(np.arange(n_domains), per_dom)

    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for d_i in range(n_domains):
        base = d_i * per_dom
        p = rng.permutation(per_dom) + base
        tr_idx.extend(p[: per_dom // 2].tolist())
        te_idx.extend(p[per_dom // 2 :].tolist())
    tr = np.array(tr_idx)
    te = np.array(te_idx)
    dom_te = domains[te]

    reps = {
        "attn": (H_Q_attn, H_D_attn),
        "mlp": (H_Q_shared, H_D_moe),
        "block_sum": (H_Q_attn + H_Q_shared, H_D_attn + H_D_moe),
    }

    out = {
        "n_total": int(n_total),
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "random_top1": 1.0 / len(te),
        "random_top8": 8.0 / len(te),
        "by_rep": {},
    }
    for rep_name, (HQ, HD) in reps.items():
        out["by_rep"][rep_name] = {}
        for d in dims:
            per_layer = []
            for L in range(n_layers):
                r = fit_eval_plato(HQ[L, tr], HD[L, tr], HQ[L, te], HD[L, te], dom_te, d=d, seed=seed)
                r["layer"] = L
                per_layer.append(r)
            best_cos = max(per_layer, key=lambda x: x["cos_plato"])
            best_t1 = max(per_layer, key=lambda x: x["qwen_to_ds"]["top1"])
            out["by_rep"][rep_name][str(d)] = {
                "best_cos": best_cos,
                "best_top1": best_t1,
                "per_layer": per_layer,
            }
    return out


def strip_boilerplate_and_mean_pool(
    hidden_seq: np.ndarray,
    boilerplate_suffix_len: int = 0,
) -> np.ndarray:
    """Mean-pool semantic content tokens after excluding a fixed boilerplate suffix.

    Avoids the P8 tail_k=4 ablation failure (66.7% -> 16.7% Top-1) when an
    identical prompt template suffix (e.g. 'Answer: (X)') dominates the window.
    """
    if hidden_seq.ndim != 2 or hidden_seq.shape[0] == 0:
        raise ValueError(f"Expected non-empty (seq_len, dim) array, got {hidden_seq.shape}")
    if boilerplate_suffix_len < 0:
        raise ValueError("boilerplate_suffix_len must be >= 0")
    end = hidden_seq.shape[0] - boilerplate_suffix_len
    if end <= 0:
        raise ValueError("boilerplate_suffix_len removes all tokens")
    return hidden_seq[:end].mean(axis=0)


def run_scale_bench(sizes: tuple[int, ...] = (80, 256, 512, 1000, 2000), d: int = 64, seed: int = 0) -> list[dict]:
    """Deterministic D=64 Procrustes scaling & CPU query-latency benchmark (256 B/trace)."""
    import time

    rows: list[dict] = []
    for n_test in sizes:
        rng = np.random.default_rng(seed + n_test)
        n_total = 2 * n_test
        dom = np.repeat(np.arange(8), (n_total + 7) // 8)[:n_total]
        Z = rng.normal(size=(n_total, d))
        Bq, _ = np.linalg.qr(rng.normal(size=(256, d)))
        Bd, _ = np.linalg.qr(rng.normal(size=(512, d)))
        Q = Z @ Bq.T + 0.25 * rng.normal(size=(n_total, 256))
        D = 2.0 * (Z @ Bd.T) + 0.25 * rng.normal(size=(n_total, 512))
        res = fit_eval_plato(Q[:n_test], D[:n_test], Q[n_test:], D[n_test:], dom[n_test:], d=d, seed=seed)

        # Measure live CPU query latency against a float32 D=64 index (256 B/trace)
        idx_mat = rng.normal(size=(n_test, d)).astype(np.float32)
        idx_mat /= np.linalg.norm(idx_mat, axis=1, keepdims=True) + 1e-12
        q_vecs = rng.normal(size=(128, d)).astype(np.float32)
        q_vecs /= np.linalg.norm(q_vecs, axis=1, keepdims=True) + 1e-12
        t0 = time.perf_counter()
        for q in q_vecs:
            _ = int(np.argmax(idx_mat @ q))
        ms_per_q = (time.perf_counter() - t0) * 1000.0 / len(q_vecs)

        rows.append({
            "n_traces": n_test,
            "index_kib": round(n_test * d * 4 / 1024.0, 2),
            "ortho_err": res["ortho_err"],
            "cos_plato": round(res["cos_plato"], 4),
            "top1_q2d": round(res["qwen_to_ds"]["top1"] * 100.0, 2),
            "top5_q2d": round(res["qwen_to_ds"]["top5"] * 100.0, 2),
            "query_ms": round(ms_per_q, 4),
        })
    return rows


def self_test() -> None:
    """Fast deterministic unit check verifying Procrustes invariance, adjoint symmetry, and null control."""
    rng = np.random.default_rng(42)
    N = 160
    dom = np.repeat(np.arange(8), 20)
    Z = rng.normal(size=(N, 32))
    # Two different widths (256 vs 512) with independent random orthonormal bases + noise
    Bq, _ = np.linalg.qr(rng.normal(size=(256, 32)))
    Bd, _ = np.linalg.qr(rng.normal(size=(512, 32)))
    Q = Z @ Bq.T + 0.15 * rng.normal(size=(N, 256))
    D = 2.5 * (Z @ Bd.T) + 0.15 * rng.normal(size=(N, 512))
    res = fit_eval_plato(Q[:80], D[:80], Q[80:], D[80:], dom[80:], d=32, seed=0)
    assert res["ortho_err"] < 1e-12, f"Bad ortho_err: {res['ortho_err']}"
    assert res["cos_plato"] > 0.90, f"Expected high aligned cos, got {res['cos_plato']}"
    assert abs(res["cos_ctrl"]) < 0.15, f"Expected near-zero shuffled control, got {res['cos_ctrl']}"
    assert res["qwen_to_ds"]["top1"] > 0.95 and res["ds_to_qwen_adjoint"]["top1"] > 0.95

    # Verify boilerplate suffix stripping recovers semantic mean over fixed template tail.
    seq_a = np.vstack([rng.normal(1.0, 0.05, (6, 32)), np.full((4, 32), 10.0)])
    seq_b = np.vstack([rng.normal(-1.0, 0.05, (6, 32)), np.full((4, 32), 10.0)])
    tail_cos = float(np.dot(seq_a[-4:].mean(0), seq_b[-4:].mean(0)) / (np.linalg.norm(seq_a[-4:].mean(0)) * np.linalg.norm(seq_b[-4:].mean(0))))
    pa = strip_boilerplate_and_mean_pool(seq_a, boilerplate_suffix_len=4)
    pb = strip_boilerplate_and_mean_pool(seq_b, boilerplate_suffix_len=4)
    clean_cos = float(np.dot(pa, pb) / (np.linalg.norm(pa) * np.linalg.norm(pb)))
    assert tail_cos > 0.99 and clean_cos < -0.90, f"Unexpected pooling check: tail={tail_cos}, clean={clean_cos}"

    print(
        f"PASS self-test: cos_raw={res['cos_raw']:+.4f} -> cos_plato={res['cos_plato']:.4f} "
        f"(ctrl={res['cos_ctrl']:+.4f}), ortho_err={res['ortho_err']:.2e}, "
        f"Q->D top1={res['qwen_to_ds']['top1']*100:.1f}%, D->Q top1={res['ds_to_qwen_adjoint']['top1']*100:.1f}%, "
        f"boilerplate_trap={tail_cos:+.3f} -> clean_mean={clean_cos:+.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", type=Path, default=None, help="Path to captures .npz (H_Q_attn, H_Q_shared, H_D_attn, H_D_moe)")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    ap.add_argument("--self-test", action="store_true", help="Run fast deterministic Procrustes self-test")
    ap.add_argument("--scale-bench", action="store_true", help="Benchmark D=64 Procrustes scaling at N=80..2000")
    args = ap.parse_args()

    if args.self_test or (args.captures is None and not args.scale_bench):
        self_test()
    if args.scale_bench:
        rows = run_scale_bench()
        print("n_traces | index_KiB | ortho_err | cos_plato | top1_% | top5_% | query_ms")
        for r in rows:
            print(
                f"{r['n_traces']:8d} | {r['index_kib']:9.2f} | {r['ortho_err']:.2e} | "
                f"{r['cos_plato']:9.4f} | {r['top1_q2d']:6.2f} | {r['top5_q2d']:6.2f} | {r['query_ms']:8.4f}"
            )
    if args.captures is not None:
        res = run_on_captures(args.captures)
        if args.out is not None:
            args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
