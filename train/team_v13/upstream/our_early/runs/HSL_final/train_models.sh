#!/usr/bin/env bash
# re-train the HumanSL models with the exact original settings, this time saving the weights (originals were not saved)
cd "${AICUP_GO_ROOT:?set AICUP_GO_ROOT}"; export AICUP_GO_ROOT=$PWD PLAYER_ID_SRC=$PWD/src; PY=.venv/bin/python; H=runs/HSL_final
$PY -I $H/mlp_emb.py gf2_target.npz $H/mlp_f2_v2.npz --save $H/mlp_f2_v2.pt > $H/mlp_f2_v2.log 2>&1; echo mlp done
$PY -I $H/seq_h.py $H/seqH_big_v2.npz --d 192 --layers 6 --heads 6 --emb 192 --epochs 20 --save $H/seqH_big_v2.pt > $H/seqH_big_v2.log 2>&1; echo seq done
