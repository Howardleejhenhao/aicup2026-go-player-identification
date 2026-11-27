"""Muon optimizer (our re-implementation after K. Jordan et al. 2024, github.com/KellerJordan/Muon) for the 2-D hidden weights of HSL3,
plus ``Both``: two optimizers (or two LR schedulers) behind one interface, so the training loop and the checkpoints treat them as one."""
import torch


def ns5(G, steps=5, eps=1e-7):
    """Quintic Newton-Schulz iteration: approximately U V^T for G = U S V^T (batched over the leading dims), computed in bfloat16."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16(); tr = G.size(-2) > G.size(-1)
    if tr: X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT; B = b * A + c * (A @ A); X = a * X + B @ X
    return X.mT if tr else X


class Muon(torch.optim.Optimizer):
    """Nesterov momentum; the update is orthogonalised by ns5 and scaled by sqrt(max(1, rows / cols)); decoupled weight decay p *= 1 - lr * wd.
    A parameter with the attribute _mu_split = k is treated as k stacked matrices (the fused q / k / v projection)."""
    def __init__(s, params, lr=0.02, momentum=0.95, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(s, closure=None):
        for g in s.param_groups:
            for p in g["params"]:
                if p.grad is None: continue
                st = s.state[p]
                if "buf" not in st: st["buf"] = torch.zeros_like(p)
                buf = st["buf"]; buf.lerp_(p.grad, 1 - g["momentum"]); u = p.grad.lerp(buf, g["momentum"])
                k = getattr(p, "_mu_split", 1); u = u.reshape(k, p.shape[0] // k, p.shape[1])
                u = ns5(u) * max(1.0, u.shape[-2] / u.shape[-1]) ** 0.5
                p.mul_(1 - g["lr"] * g["weight_decay"]); p.add_(u.reshape(p.shape).to(p.dtype), alpha=-g["lr"])


class Both:
    """Two optimizers or two schedulers behind one interface: zero_grad / step / state_dict / load_state_dict / last_epoch."""
    def __init__(s, *xs): s.xs = xs

    def zero_grad(s, set_to_none=True):
        for x in s.xs: x.zero_grad(set_to_none=set_to_none)
    def step(s):
        for x in s.xs: x.step()
    def state_dict(s): return {"both": [x.state_dict() for x in s.xs]}
    def load_state_dict(s, d):
        for x, y in zip(s.xs, d["both"]): x.load_state_dict(y)
    @property
    def last_epoch(s): return s.xs[0].last_epoch
