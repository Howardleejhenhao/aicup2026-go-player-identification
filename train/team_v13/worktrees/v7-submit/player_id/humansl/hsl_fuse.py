"""HumanSL scorers + the validated fusion  S = d3 + v * H  (d3 = z(D) + 1.0 z(A_large) = the existing d3 score matrix).
H = z( mean( z(PLDA), z(seq-Transformer g2g, beta 10), z(MLP g2g, beta 10) ) )  - the 'full' combination of stack.py; v = 4 was the one weight selected
by player-disjoint CV in docs/player-id-humansl.md (0.5279 -> 0.6417 on the HumanSL-covered pseudo-test; simulated, paired).
Everything is indexed by the global game index of the table it was built for (ZG / embeddings are full-size arrays)."""
import numpy as np

V_SELECTED = 4.0
z = lambda s: ((s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)).astype(np.float32)


class PLDA:
    """Two-level Gaussian model (between-player / within-player covariance) on the standardised 196-d per-game features (protocol2.PLDA, same arithmetic)."""

    def __init__(self, Ftr, pl):
        """Ftr: [n, d] float32 raw features of the training games (ascending game index), pl: player id of each."""
        self.mu = Ftr.mean(0); self.sd = Ftr.std(0) + 1e-6; Zt = ((Ftr - self.mu) / self.sd).astype(np.float32)
        o = np.argsort(pl, kind="stable"); Zt, pl = Zt[o], pl[o]; up, st, cnt = np.unique(pl, return_index=True, return_counts=True); keep = cnt >= 2
        means = np.add.reduceat(Zt, st, axis=0) / cnt[:, None]; dev = Zt - np.repeat(means, cnt, axis=0); keepg = np.repeat(keep, cnt)
        d = Zt.shape[1]; self.Sw = dev[keepg].T @ dev[keepg] / (keepg.sum() - keep.sum()) + 1e-3 * np.eye(d)
        mc = means[keep]; Sb = np.cov(mc.T) - self.Sw * np.mean(1.0 / cnt[keep]); w_, U = np.linalg.eigh((Sb + Sb.T) / 2); Sb = (U * np.clip(w_, 1e-3, None)) @ U.T
        self.mu0 = mc.mean(0); self.Swi = np.linalg.inv(self.Sw); self.Sbi = np.linalg.inv(Sb)

    def transform(self, Fm): return ((Fm - self.mu) / self.sd).astype(np.float32)

    def scores(self, ZG, cand, q, nc):
        """ZG: standardised features indexed by game index; cand: list of game-index arrays (nc games each); q: list of game-index arrays."""
        mc_ = np.stack([ZG[c].mean(0) for c in cand]); out = np.zeros((len(q), len(cand)), np.float32)
        Sp = np.linalg.inv(self.Sbi + nc * self.Swi); muh = (Sp @ (self.Sbi @ self.mu0[:, None] + nc * self.Swi @ mc_.T)).T
        nqs = np.array([len(g) for g in q]); mq = np.stack([ZG[g].mean(0) for g in q])
        for nq in np.unique(nqs):
            idx = np.flatnonzero(nqs == nq); M = self.Sw / nq + Sp; Li = np.linalg.inv(np.linalg.cholesky(M))
            dif = (mq[idx][:, None, :] - muh[None]) @ Li.T; out[idx] = -0.5 * (dif ** 2).sum(-1)
        return out


def l2_table(n, games, emb):
    """Full-size [n, dim] float32 table of L2-normalised embeddings (rows of games without an embedding stay 0)."""
    E = np.zeros((n, emb.shape[1]), np.float32); E[games] = emb.astype(np.float32); return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def h_scores(cand, q, plda, ZG, E_mlp, E_seq, g2g_sim, nc=10, beta=10.0):
    """Per-question z-scored component matrices and H for one pool (cand / q: lists of game-index arrays)."""
    S = {"plda": z(plda.scores(ZG, cand, q, nc)), "seq": z(g2g_sim(E_seq, cand, q, beta=beta)), "mlp": z(g2g_sim(E_mlp, cand, q, beta=beta))}
    S["H"] = z(sum(z(S[c]) for c in ("plda", "seq", "mlp")) / 3); return S


def fuse(d3, H, v=V_SELECTED): return d3 + v * H
