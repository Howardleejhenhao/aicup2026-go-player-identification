"""Task 1 submission checks: format against the test bundle, plus top-1 / top-5 differences per pool to reference files.

usage: python -m inference.task1.check_submission NEW.csv [REF.csv ...]
Checks: 1600 unique question ids, 5 distinct candidates per row, every candidate from the question's own pool.
"""
import argparse

import numpy as np
import pandas as pd

from aicup_go.games import load_test_bundle
from aicup_go.paths import resolve


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new"); ap.add_argument("refs", nargs="*")
    a = ap.parse_args(); T = load_test_bundle(); new = pd.read_csv(resolve(a.new)); cols = list(new.columns)
    qpool, cand = {}, {}
    for P in T["pools"]:
        for q in P["q"]: qpool[q[0]] = P["name"]
        cand[P["name"]] = set(np.asarray(P["cand_ids"]).tolist())
    V = new[cols[1:]].values; ok_n = len(new) == 1600 and new[cols[0]].is_unique; ok_u = all(len(set(r)) == len(r) for r in V)
    ok_c = all(set(r) <= cand[qpool[q]] for q, r in zip(new[cols[0]], V))
    print(a.new.split("/")[-1], "| rows", len(new), "cols", cols, "| unique qids", ok_n, "| 5 distinct per row", ok_u, "| all in own pool", ok_c)
    for ref in a.refs:
        R = pd.read_csv(resolve(ref)).set_index(cols[0]).loc[new[cols[0]]]; assert list(R.columns) == cols[1:]
        pn = new[cols[0]].map(qpool).values; d1 = new[cols[1]].values != R[cols[1]].values; d5 = np.array([set(x) != set(y) for x, y in zip(V, R.values)])
        print("  vs", ref.split("/")[-1], "| top-1 changed:", {p: int(d1[pn == p].sum()) for p in sorted(set(pn))}, "| top-5 set changed:", {p: int(d5[pn == p].sum()) for p in sorted(set(pn))})
    if not (ok_n and ok_u and ok_c): raise SystemExit(1)


if __name__ == "__main__":
    main()
