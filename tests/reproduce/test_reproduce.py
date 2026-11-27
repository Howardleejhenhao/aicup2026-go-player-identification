"""Byte-exact reproduction of the upload from the saved intermediates (CPU).

  EQ_T1_ROOT  a data root with the files of configs/sha256/task1_reproduce_inputs.sha256 (+ the 89 head-column inputs for
              the --from-heads case and the v13 artifacts for the --team-chain case)
Each case runs scripts/reproduce.sh and checks its final OK line (the script itself checks every sha256).
"""
import os
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run(script, root_var, *args):
    root = os.environ.get(root_var)
    if not root: pytest.skip(f"{root_var} not set")
    r = subprocess.run(["bash", os.path.join(REPO, "scripts", script), *args], env=dict(os.environ, AICUP_GO_ROOT=root), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_task1():
    assert "REPRO_TASK1_OK sha256 b7c3dc6d96dedc442b065d0d4c5e80578e1b54ea7bfd369ff4b6f36d080baaf3" in run("reproduce.sh", "EQ_T1_ROOT")


@pytest.mark.skipif(not os.environ.get("EQ_FULL"), reason="EQ_FULL=1 for the 4-minute head-column rebuild and the v13-chain check")
def test_task1_from_heads_and_team_chain():
    out = run("reproduce.sh", "EQ_T1_ROOT", "--from-heads", "--team-chain")
    assert "REPRO_TASK1_OK" in out and out.count("OK   b7c3dc6d") == 2

