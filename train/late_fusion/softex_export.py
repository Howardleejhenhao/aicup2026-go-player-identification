# Test export with the SOFT exclusivity stage in place of the team's QA-ebBP (validated in softex.py: g 1.5, eps 0.05 beats QA-ebBP on sing83 AND sing100,
# s31 +0.0011 / +0.0030, s32 one look +0.0048 / +0.0057).  Pool-2 rows = fused scores of TAG -> size temperatures -> soft exclusivity -> top 5.
# Pool-1 rows and the row order are copied from TAG's own file.   usage: softex_export.py TAG [OUTTAG=TAGsx]
import os, sys, json, pickle, hashlib, numpy as np, pandas as pd
from scipy.special import logsumexp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ["CUDA_VISIBLE_DEVICES"] = ""
from aicup_go.paths import path as _layout_path  # [refactor] data root = $AICUP_GO_ROOT (configs/paths.json)
HERE = _layout_path("t1fuse_dir")
import late_fuse_hsl3 as LF
tag = sys.argv[1]; otag = sys.argv[2] if len(sys.argv) > 2 else tag + "sx"; G, EPS, KAPPA = 1.5, 0.05, 1.0
M = LF.bootstrap(os.path.join(HERE, "root")); P = LF._paths(M); lock = json.load(open(f"{HERE}/routeA/{tag}/lock_s31.json")); tau = {int(k): float(v) for k, v in json.load(open(f"{HERE}/routeA/hd19/excl_lock.json"))["tau"].items()}
VF, TF = [LF.reroot(f) for f in lock["hsl3"]["files"]["val"]], [LF.reroot(f) for f in lock["hsl3"]["files"]["test"]]
HD = os.environ.get("HD_TAG")      # larger TEST ensemble (head_final.py): its val file must be the locked val column, byte for byte
if HD:
    SCd = os.path.join(os.path.dirname(os.path.dirname(HERE)), "runs/HSL3/scores"); vf2 = [f"{SCd}/hd_{HD}_val.npz"]; tf2 = [f"{SCd}/hd_{HD}_test.npz"]
    assert len(VF) == 1 and hashlib.sha256(open(vf2[0], "rb").read()).hexdigest() == hashlib.sha256(open(VF[0], "rb").read()).hexdigest(), "HD_TAG val file differs from the locked val column"
    VF, TF = vf2, tf2; print("test head file", TF[0], "| summary", json.load(open(f"{SCd}/hd_{HD}_summary.json")).get("added"))
SW = os.environ.get("HD_SWAP")    # OLD:NEW -> use hd_NEW_test.npz (larger TEST ensemble) for the locked file hd_OLD; hd_NEW_val.npz must be byte-identical to hd_OLD_val.npz
if SW:
    o_, n_ = SW.split(":"); SCd = os.path.join(os.path.dirname(os.path.dirname(HERE)), "runs/HSL3/scores"); VF, TF = list(VF), list(TF); ix = [k for k, f in enumerate(VF) if os.path.basename(f) == f"hd_{o_}_val.npz"]
    assert len(ix) == 1 and hashlib.sha256(open(f"{SCd}/hd_{n_}_val.npz", "rb").read()).hexdigest() == hashlib.sha256(open(VF[ix[0]], "rb").read()).hexdigest(), "HD_SWAP val file differs"
    VF[ix[0]], TF[ix[0]] = f"{SCd}/hd_{n_}_val.npz", f"{SCd}/hd_{n_}_test.npz"; print("HD_SWAP", o_, "->", n_, "| test files", TF)
hs = LF.load_hsl3(VF, TF, lock["hsl3"]["prims"], lock["hsl3"]["combine"]); tz = np.load(P["test"]); T = pickle.load(open(P["test_pkl"], "rb"))
base = pd.read_csv(f"{HERE}/routeA/{tag}/sub_t1fuse_routeA_{tag}.csv"); cols = list(base.columns); new = base.set_index("question_id").copy(); bidx = base.set_index("question_id")
def softex(L, eps, kappa=1.0, iters=60, damp=0.5):
    lp = L - logsumexp(L, axis=1, keepdims=True); adj = np.zeros_like(L)
    for _ in range(iters):
        l1m = np.log1p(-np.clip(np.exp(lp), 0.0, 1.0 - 1e-9)); lP0 = l1m.sum(0, keepdims=True) - l1m          # log P(no OTHER query takes c)
        new_ = kappa * (np.logaddexp(lP0, np.log(eps) + np.log1p(-np.exp(np.minimum(lP0, -1e-12)))) if eps > 0 else lP0)
        adj = damp * adj + (1.0 - damp) * new_; Z = L + adj; lp = Z - logsumexp(Z, axis=1, keepdims=True)
    return L + adj
def npairs(v): c = pd.Series(v).value_counts().values; return int((c * (c - 1) // 2).sum())
for p in T["pools"]:
    if p["kind"] != "id2": continue
    pn = p["name"]; qids = [q[0] for q in p["q"]]; cids = list(p["cand_ids"]); n = np.array([len(q[1]) for q in p["q"]]); c = np.array(cids)
    assert list(np.asarray(tz[f"{pn}_qids"]).tolist()) == qids and list(np.asarray(tz[f"{pn}_cand_ids"]).tolist()) == cids
    assert list(np.asarray(hs["ids"][pn][0]).tolist()) == qids and list(np.asarray(hs["ids"][pn][1]).tolist()) == cids and sorted(np.bincount(n)[[1, 2, 3, 5]].tolist()) == [100] * 4
    S = LF.fuse(np.asarray(tz[f"{pn}_pre_stage3"]).astype(np.float32), hs["test"][pn], lock["locked_w_abs"]).astype(np.float64); assert S.shape == (400, 600) and np.isfinite(S).all()
    Z = softex(G * S / np.array([tau[int(j)] for j in n])[:, None], EPS, KAPPA); assert np.isfinite(Z).all(); t0 = np.argsort(-S, axis=1, kind="mergesort")[:, :5]; t1 = np.argsort(-Z, axis=1, kind="mergesort")[:, :5]
    old = bidx.loc[qids, cols[1:]].values; ch = c[t1[:, 0]] != old[:, 0]
    print(f"{pn}: top-1 pairs sharing a candidate: plain {npairs(t0[:, 0])} | {tag} file (team QA) {npairs(old[:, 0])} | new {npairs(t1[:, 0])}")
    print(f"   top-1 changed vs the {tag} file: {int(ch.sum())} of 400 | by size", {int(j): int(ch[n == j].sum()) for j in (1, 2, 3, 5)}, "| of these, old top-1 still in the new top 5:", int(sum(old[i, 0] in c[t1[i]] for i in np.flatnonzero(ch))), "| new top-1 was in the old top 5:", int(sum(c[t1[i, 0]] in old[i] for i in np.flatnonzero(ch))), "| rows with any change:", int((c[t1] != old).any(1).sum()))
    for i, qid in enumerate(qids):
        assert all(cids[j].split("_p_")[0] == qid.split("_q_")[0] for j in t1[i]) and len(set(t1[i].tolist())) == 5; new.loc[qid, cols[1:]] = [cids[j] for j in t1[i]]
out = new.loc[base.question_id.values].reset_index()[cols]; id1 = (out.question_id.str.startswith("pub_q_") | out.question_id.str.startswith("priv_q_")).values
assert len(out) == 1600 and int(id1.sum()) == 800 and (out.values[id1] == base.values[id1]).all() and not out.isna().any().any() and out.question_id.is_unique and list(out.question_id) == list(base.question_id)
os.makedirs(f"{HERE}/routeA/{otag}", exist_ok=True); fp = f"{HERE}/routeA/{otag}/sub_t1fuse_routeA_{otag}.csv"; out.to_csv(fp, index=False)
json.dump(dict(base_tag=tag, g=G, eps=EPS, kappa=KAPPA, tau=tau, sha256=hashlib.sha256(open(fp, "rb").read()).hexdigest()), open(f"{HERE}/routeA/{otag}/softex_export.json", "w"), indent=1)
print("rows", len(out), "| pool-1 rows identical | pool-2 rows changed:", int((out.values != base.values).any(1).sum()), "| sha256", hashlib.sha256(open(fp, "rb").read()).hexdigest()[:12], "|", fp)
