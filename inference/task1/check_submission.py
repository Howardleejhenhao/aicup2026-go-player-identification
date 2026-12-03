"""Task 1 submission checks: format against the test bundle, plus top-1 / top-5 differences per pool to reference files.

usage: python -m inference.task1.check_submission NEW.csv [REF.csv ...]
Checks (exit code 1 if any fails):
  * header is exactly  question_id,top_1,top_2,top_3,top_4,top_5
  * the question ids are exactly the full set of the test bundle (1600 for the four pools), each once
  * every row has 5 non-empty, distinct candidates, all from the question's own pool
Values are compared as strings (the CSV is read with dtype=str), so no id is changed by number parsing.
"""
import argparse

import numpy as np
import pandas as pd

from aicup_go.games import load_test_bundle
from aicup_go.paths import resolve

HEADER = ["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"]


def read_submission(f):
    return pd.read_csv(f, dtype=str, keep_default_na=False)


def pool_maps(T):
    """test bundle -> ({question_id: pool name}, {pool name: set of candidate ids}) with every id as a string."""
    qpool, cand = {}, {}
    for P in T["pools"]:
        for q in P["q"]: qpool[str(q[0])] = P["name"]
        cand[P["name"]] = {str(c) for c in np.asarray(P["cand_ids"]).tolist()}
    return qpool, cand


def validate(df, qpool, cand):
    """-> list of error strings (empty = valid)."""
    cols = list(df.columns)
    if cols != HEADER: return [f"header {cols} != {HEADER}"]
    err = []; qids = df["question_id"].tolist()
    if any(q == "" for q in qids): err.append("empty question_id")
    dup = sorted({q for q in qids if qids.count(q) > 1}) if len(set(qids)) != len(qids) else []
    if dup: err.append(f"{len(dup)} duplicated question ids, e.g. {dup[:3]}")
    missing, extra = set(qpool) - set(qids), set(qids) - set(qpool)
    if missing: err.append(f"{len(missing)} question ids missing, e.g. {sorted(missing)[:3]}")
    if extra: err.append(f"{len(extra)} unknown question ids, e.g. {sorted(extra)[:3]}")
    if len(df) != len(qpool): err.append(f"{len(df)} rows, expected {len(qpool)}")
    V = df[HEADER[1:]].values
    bad_empty = [q for q, r in zip(qids, V) if any(str(x).strip() == "" for x in r)]
    bad_dup = [q for q, r in zip(qids, V) if len(set(r)) != len(r)]
    bad_pool = [q for q, r in zip(qids, V) if q in qpool and not set(r) <= cand[qpool[q]]]
    if bad_empty: err.append(f"{len(bad_empty)} rows with an empty candidate, e.g. {bad_empty[:3]}")
    if bad_dup: err.append(f"{len(bad_dup)} rows with repeated candidates, e.g. {bad_dup[:3]}")
    if bad_pool: err.append(f"{len(bad_pool)} rows with a candidate outside the question's pool, e.g. {bad_pool[:3]}")
    return err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new"); ap.add_argument("refs", nargs="*")
    a = ap.parse_args(); qpool, cand = pool_maps(load_test_bundle()); new = read_submission(resolve(a.new))
    err = validate(new, qpool, cand)
    print(a.new.split("/")[-1], "| rows", len(new), "cols", list(new.columns), "|", "OK" if not err else "INVALID: " + "; ".join(err))
    if err: raise SystemExit(1)
    cols = HEADER; V = new[cols[1:]].values
    for ref in a.refs:
        R = read_submission(resolve(ref)).set_index(cols[0]).loc[new[cols[0]]]; assert list(R.columns) == cols[1:]
        pn = new[cols[0]].map(qpool).values; d1 = new[cols[1]].values != R[cols[1]].values; d5 = np.array([set(x) != set(y) for x, y in zip(V, R.values)])
        print("  vs", ref.split("/")[-1], "| top-1 changed:", {p: int(d1[pn == p].sum()) for p in sorted(set(pn))}, "| top-5 set changed:", {p: int(d5[pn == p].sum()) for p in sorted(set(pn))})


if __name__ == "__main__":
    main()
