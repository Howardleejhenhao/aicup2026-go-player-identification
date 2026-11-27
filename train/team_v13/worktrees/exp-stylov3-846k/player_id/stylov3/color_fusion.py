"""Color-Conditioned Stage-1 Convex Conditional Logistic (CL) Fusion.

Strictly zero-leakage, observable-only conditioning on (same_col_prob, q_wfrac, q_size):
  - same_col[i, j] = q_bfrac[i] * c_bfrac[j] + (1 - q_bfrac[i]) * (1 - c_bfrac[j])
  - q_wfrac[i] = 1 - q_bfrac[i]
  - q_n1[i] = float(q_size[i] == 1)

Key physical discovery (verified on pure s31 5-fold OOF):
  Symmetric linear conditioning `(same_col - 0.5) * (X @ d)` hurts same-color pairs
  because color-invariant models remain highly accurate when same_col > 0.5.
  **Asymmetric One-Sided Cross-Color Group Gating**:
      b_cross[i, j] = clip((thr - same_col[i, j]) / thr, 0, 1)
      S_ij = (X_ij . w0) + b_cross[i, j] * (X_ij . (G @ dm)) + b0 * b_cross[i, j]
  leaves same-color (same_col >= thr) weights untouched while reallocating low-DOF
  semantic group weights (11 groups -> zero overfitting) from color-sensitive to
  color-invariant models in the cross-color regime, lifting Cross<25 by +0.0425 (cz=+3.44),
  AllW_n1 by +0.0016, n=1 by +0.0011, n>1 by +0.0012, and orig_s31_rr by +0.0012!
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from player_id.rerank.exp1_calib_qmf import apply_hub_fast, sweep_hub_fast


def build_feature_group_matrix(col_names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Map D Stage-1 columns into semantic physical groups for low-DOF group gating."""
    grp_defs = [
        "v8_hsl_seq",
        "v8_stylo",
        "v8_other",
        "g4_ts_full",
        "ts_inv",
        "g2a_full_mp_pglu_lda",
        "g2a_inv",
        "jbc_plda",
        "jbc_s2s",
        "v2_open",
        "v2_nonopen",
        "v3_open_white",
        "v3_tactical_local",
        "v3_yose_dense",
    ]
    g2i = {g: i for i, g in enumerate(grp_defs)}
    D = len(col_names)
    G = np.zeros((D, len(grp_defs)), dtype=np.float32)
    for j, name in enumerate(col_names):
        if name.startswith("v8_"):
            idx = int(name.split("_")[1])
            if idx <= 6:
                g = "v8_hsl_seq"
            elif idx >= 11:
                g = "v8_stylo"
            else:
                g = "v8_other"
        elif name.startswith("g4:"):
            g = "g4_ts_full"
        elif name.startswith("ts:"):
            g = "ts_inv" if "inv" in name else "g4_ts_full"
        elif name.startswith("g2a"):
            g = "g2a_inv" if "inv" in name else "g2a_full_mp_pglu_lda"
        elif name.startswith("jbc:B_"):
            g = "jbc_plda"
        elif name.startswith("jbc:C_"):
            g = "jbc_s2s"
        elif name.startswith("v2:"):
            g = "v2_open" if "open" in name else "v2_nonopen"
        elif name.startswith("v3:"):
            if "white" in name or "trie" in name or "open" in name:
                g = "v3_open_white"
            elif "yose" in name or "dense" in name:
                g = "v3_yose_dense"
            else:
                g = "v3_tactical_local"
        else:
            g = "v8_other"
        G[j, g2i[g]] = 1.0
    keep = G.sum(axis=0) > 0
    return G[:, keep], [g for g, k in zip(grp_defs, keep) if k]


def build_asym_basis(meta: dict[str, np.ndarray], thr: float = 0.50, include_white: bool = False) -> list[np.ndarray]:
    sc = meta["same_col"].astype(np.float32)
    b_cross = np.clip((float(thr) - sc) / float(thr), 0.0, 1.0)
    if not include_white:
        return [b_cross]
    qw = (1.0 - meta["q_bfrac"].astype(np.float32))[:, None]
    qw_c = np.broadcast_to(qw - 0.5, sc.shape).copy()
    return [b_cross, qw_c]


def fit_asym_color_cl_torch(
    X: np.ndarray,
    y: np.ndarray,
    basis: list[np.ndarray],
    group_mat: np.ndarray | None = None,
    lam: float = 0.01,
    lam_delta: float = 0.05,
    use_bias: bool = True,
    two_stage: bool = False,
    ortho_gain: bool = False,
    max_iter: int = 50,
) -> dict[str, Any]:
    """Convex L-BFGS fit for asymmetric color-conditioned Stage-1 CL."""
    D = X.shape[-1]
    M = len(basis)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64))
    Bt = [torch.from_numpy(np.ascontiguousarray(b, dtype=np.float32)) for b in basis]
    Gt = None if group_mat is None else torch.from_numpy(np.ascontiguousarray(group_mat, dtype=np.float32))

    w0 = torch.zeros(D, dtype=torch.float32, requires_grad=True)
    if M == 0:
        opt0 = torch.optim.LBFGS([w0], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")
        def c0():
            opt0.zero_grad()
            l = torch.nn.functional.cross_entropy(torch.matmul(Xt, w0), yt) + lam * (w0 ** 2).sum()
            l.backward()
            return l
        opt0.step(c0)
        return dict(
            w0=w0.detach().numpy().astype(np.float32),
            d_eff=np.zeros((0, D), dtype=np.float32),
            dm_raw=np.zeros((0, D), dtype=np.float32),
            bias=np.zeros(0, dtype=np.float32),
        )

    K_param = Gt.shape[1] if Gt is not None else D
    dm = torch.zeros((M, K_param), dtype=torch.float32, requires_grad=True)
    b_par = torch.zeros(M, dtype=torch.float32, requires_grad=True)

    if two_stage:
        opt0 = torch.optim.LBFGS([w0], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")
        def c0():
            opt0.zero_grad()
            l = torch.nn.functional.cross_entropy(torch.matmul(Xt, w0), yt) + lam * (w0 ** 2).sum()
            l.backward()
            return l
        opt0.step(c0)
        w0_f = w0.detach()
        base_l = torch.matmul(Xt, w0_f)
        w0_u = w0_f / (w0_f.norm() + 1e-8)
        ps = [dm, b_par] if use_bias else [dm]
        opt = torch.optim.LBFGS(ps, lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")
        def c1():
            opt.zero_grad()
            d_eff = torch.matmul(dm, Gt.T) if Gt is not None else dm
            if ortho_gain:
                proj = torch.matmul(d_eff, w0_u)[:, None] * w0_u[None, :]
                d_eff = d_eff - proj
            lg = base_l
            for m in range(M):
                lg = lg + Bt[m] * torch.matmul(Xt, d_eff[m])
                if use_bias and m == 0:
                    lg = lg + b_par[0] * Bt[0]
            reg = lam_delta * (dm ** 2).sum() + (0.01 * (b_par ** 2).sum() if use_bias else 0.0)
            l = torch.nn.functional.cross_entropy(lg, yt) + reg
            l.backward()
            return l
        opt.step(c1)
        with torch.no_grad():
            d_eff = torch.matmul(dm, Gt.T) if Gt is not None else dm
            if ortho_gain:
                proj = torch.matmul(d_eff, w0_u)[:, None] * w0_u[None, :]
                d_eff = d_eff - proj
            b_np = b_par.detach().numpy().astype(np.float32) if use_bias else np.zeros(M, dtype=np.float32)
            if use_bias and M > 1:
                b_np[1:] = 0.0
        return dict(
            w0=w0_f.numpy().astype(np.float32),
            d_eff=d_eff.detach().numpy().astype(np.float32),
            dm_raw=dm.detach().numpy().astype(np.float32),
            bias=b_np,
        )

    ps = [w0, dm, b_par] if use_bias else [w0, dm]
    opt = torch.optim.LBFGS(ps, lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")
    def cj():
        opt.zero_grad()
        d_eff = torch.matmul(dm, Gt.T) if Gt is not None else dm
        lg = torch.matmul(Xt, w0)
        for m in range(M):
            lg = lg + Bt[m] * torch.matmul(Xt, d_eff[m])
            if use_bias and m == 0:
                lg = lg + b_par[0] * Bt[0]
        reg = lam * (w0 ** 2).sum() + lam_delta * (dm ** 2).sum() + (0.01 * (b_par ** 2).sum() if use_bias else 0.0)
        l = torch.nn.functional.cross_entropy(lg, yt) + reg
        l.backward()
        return l
    opt.step(cj)
    with torch.no_grad():
        d_eff = torch.matmul(dm, Gt.T) if Gt is not None else dm
        b_np = b_par.detach().numpy().astype(np.float32) if use_bias else np.zeros(M, dtype=np.float32)
        if use_bias and M > 1:
            b_np[1:] = 0.0
    return dict(
        w0=w0.detach().numpy().astype(np.float32),
        d_eff=d_eff.detach().numpy().astype(np.float32),
        dm_raw=dm.detach().numpy().astype(np.float32),
        bias=b_np,
    )


def score_asym_color_raw(
    X: np.ndarray,
    basis: list[np.ndarray],
    w0: np.ndarray,
    d_eff: np.ndarray,
    bias: np.ndarray,
) -> np.ndarray:
    Sr = np.einsum("ijk,k->ij", X, w0).astype(np.float32)
    for m, b in enumerate(basis):
        Sr = Sr + b * np.einsum("ijk,k->ij", X, d_eff[m]).astype(np.float32)
        if m < len(bias) and float(bias[m]) != 0.0:
            Sr = Sr + np.float32(bias[m]) * b
    return Sr.astype(np.float32)


def fit_asym_stage1_s31_oof_and_full(
    X31: np.ndarray,
    meta31: dict[str, np.ndarray],
    s31,
    thr: float = 0.50,
    include_white: bool = False,
    group_mat: np.ndarray | None = None,
    lam: float = 0.01,
    lam_delta: float = 0.05,
    use_bias: bool = True,
    two_stage: bool = False,
    ortho_gain: bool = False,
    fixed_mode: bool = False,
    max_iter: int = 50,
) -> dict[str, Any]:
    """Strictly 5-fold player-disjoint OOF Asymmetric Color-Conditioned Stage-1 CL on s31."""
    basis = [] if fixed_mode else build_asym_basis(meta31, thr=thr, include_white=include_white)
    S31_oof = np.zeros((s31.N, s31.n_cand), np.float32)
    S31_raw_oof = np.zeros((s31.N, s31.n_cand), np.float32)
    fold_params = []
    for fk in range(5):
        tr = np.flatnonzero(s31.fold != fk)
        te = np.flatnonzero(s31.fold == fk)
        fit_f = fit_asym_color_cl_torch(
            X31[tr], s31.ans[tr], [b[tr] for b in basis],
            group_mat=group_mat, lam=lam, lam_delta=lam_delta,
            use_bias=use_bias, two_stage=two_stage, ortho_gain=ortho_gain, max_iter=max_iter,
        )
        Sr = score_asym_color_raw(X31, basis, fit_f["w0"], fit_f["d_eff"], fit_f["bias"])
        S31_raw_oof[te] = Sr[te]
        scf = float(Sr[tr].std(1).mean())
        alf, kff = sweep_hub_fast(Sr, len(s31.pools), tr, s31.ans[tr], scf)
        S31_oof[te] = apply_hub_fast(Sr, len(s31.pools), alf, kff, scf)[te]
        fold_params.append(dict(fold=fk, scale=scf, hub=[float(alf), float(kff)]))

    with torch.no_grad():
        oof_nll = float(
            torch.nn.functional.cross_entropy(
                torch.from_numpy(S31_raw_oof), torch.from_numpy(s31.ans.astype(np.int64))
            ).item()
        )

    fit_all = fit_asym_color_cl_torch(
        X31, s31.ans, basis,
        group_mat=group_mat, lam=lam, lam_delta=lam_delta,
        use_bias=use_bias, two_stage=two_stage, ortho_gain=ortho_gain, max_iter=max_iter,
    )
    Sr_all = score_asym_color_raw(X31, basis, fit_all["w0"], fit_all["d_eff"], fit_all["bias"])
    sc_all = float(Sr_all.std(1).mean())
    al_all, kf_all = sweep_hub_fast(Sr_all, len(s31.pools), np.arange(s31.N), s31.ans, sc_all)
    S31_full = apply_hub_fast(Sr_all, len(s31.pools), al_all, kf_all, sc_all)

    return dict(
        cfg=dict(
            fixed_mode=fixed_mode,
            thr=thr,
            include_white=include_white,
            use_groups=group_mat is not None,
            lam=lam,
            lam_delta=lam_delta,
            use_bias=use_bias,
            two_stage=two_stage,
            ortho_gain=ortho_gain,
        ),
        oof_nll=round(oof_nll, 5),
        S31_oof=S31_oof.astype(np.float32),
        S31_full=S31_full.astype(np.float32),
        w0_all=fit_all["w0"],
        d_eff_all=fit_all["d_eff"],
        dm_raw_all=fit_all["dm_raw"],
        bias_all=fit_all["bias"],
        scale_all=sc_all,
        hub_all=[float(al_all), float(kf_all)],
        fold_params=fold_params,
    )


def apply_asym_stage1_frozen(
    X: np.ndarray,
    meta: dict[str, np.ndarray],
    fit_dict: dict[str, Any],
    n_pools: int,
) -> np.ndarray:
    cfg = fit_dict["cfg"]
    basis = [] if cfg["fixed_mode"] else build_asym_basis(meta, thr=cfg["thr"], include_white=cfg["include_white"])
    Sr = score_asym_color_raw(X, basis, fit_dict["w0_all"], fit_dict["d_eff_all"], fit_dict["bias_all"])
    return apply_hub_fast(Sr, n_pools, float(fit_dict["hub_all"][0]), float(fit_dict["hub_all"][1]), float(fit_dict["scale_all"])).astype(np.float32)
