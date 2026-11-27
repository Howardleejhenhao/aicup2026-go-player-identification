"""Task 1 candidate heads: original runs/HSL3/head_extra.py / head_mix2.py vs train.candidate_head.{fit_model_heads,build_column}.

  fit_model_heads  one smoke-test model (mu_smk; validation + test embeddings) -> hdm/<name>.npz, compared exactly
                   root: EQ_T1_SMOKE_ROOT (the smoke-test work root of the reference run, read only)
  build_column     the final lists of configs/task1_head_column.json on the saved per-model heads (EQ_T1_ROOT = a root with the 89 files of
                   configs/sha256/task1_head_column_inputs.sha256): validated-only column (lz12x) and the full column (lz12), compared exactly
                   (both versions fit the 27 all-player heads with torch on the CPU, same threads); the summary JSON byte for byte.
Each test runs in a fresh symlink overlay, so the roots are never written.
"""
import json
import os

from _common import env_dir, fresh_root, original, record, refactored, same_bytes, same_npz, work

CFG = json.load(open(os.path.join(os.path.dirname(__file__), "../../configs/task1_head_column.json")))
L = lambda k: ",".join(CFG[k])


def test_fit_model_heads():
    root = fresh_root("heads/fit/root", env_dir("EQ_T1_SMOKE_ROOT")); S = os.path.join(root, "runs/HSL3/scores/hdm")
    for f in ("mu_smk.npz",):
        if os.path.lexists(os.path.join(S, f)): os.remove(os.path.join(S, f))
    original(1, "runs/HSL3/head_extra.py", ["mu_smk"], root, work("heads/fit/old.log"), extra_env={"HE_THREADS": "6"})
    os.rename(os.path.join(S, "mu_smk.npz"), os.path.join(S, "mu_smk_old.npz"))
    refactored("train.candidate_head.fit_model_heads", ["mu_smk", "--threads", "6"], root, work("heads/fit/new.log"))
    bad = same_npz(os.path.join(S, "mu_smk_old.npz"), os.path.join(S, "mu_smk.npz")); record("candidate_head:fit_model_heads(mu_smk)", diff=bad, bytes_equal=same_bytes(os.path.join(S, "mu_smk_old.npz"), os.path.join(S, "mu_smk.npz")))
    assert not bad, bad


def test_build_column():
    root = fresh_root("heads/column/root", env_dir("EQ_T1_ROOT")); S = os.path.join(root, "runs/HSL3/scores"); env = {"HM_THREADS": "4"}
    original(1, "runs/HSL3/head_mix2.py", ["write", "eqox", "twofam", L("MUV"), L("LZV"), "-", "-"], root, work("heads/column/old_x.log"), extra_env=env)
    refactored("train.candidate_head.build_column", ["eqnx", "--validated-only", "--threads", "4"], root, work("heads/column/new_x.log"))
    original(1, "runs/HSL3/head_mix2.py", ["write", "eqo", "twofam", L("MUV"), L("LZV"), L("MUT"), L("LZT"), "eqox"], root, work("heads/column/old.log"), extra_env=env)
    refactored("train.candidate_head.build_column", ["eqn", "--val-from", "eqnx", "--threads", "4"], root, work("heads/column/new.log"))
    res = {}
    for o, n in (("eqox_val", "eqnx_val"), ("eqox_test", "eqnx_test"), ("eqo_val", "eqn_val"), ("eqo_test", "eqn_test")):
        a, b = f"{S}/hd_{o}.npz", f"{S}/hd_{n}.npz"; res[n] = dict(diff=same_npz(a, b), bytes_equal=same_bytes(a, b))
    so, sn = json.load(open(f"{S}/hd_eqo_summary.json")), json.load(open(f"{S}/hd_eqn_summary.json")); so.pop("val_from"); sn.pop("val_from")
    res["summary_equal_except_tag"] = so == sn
    saved = {k: same_bytes(f"{S}/hd_{n}.npz", f"{S}/hd_{k}.npz") for k, n in (("lz12x_val", "eqnx_val"), ("lz12x_test", "eqnx_test"), ("lz12_val", "eqn_val"), ("lz12_test", "eqn_test"))}
    record("candidate_head:build_column(final lists)", **res, bytes_equal_to_saved_competition_files=saved)
    assert all(not v["diff"] for k, v in res.items() if isinstance(v, dict)) and res["summary_equal_except_tag"], res
