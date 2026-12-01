# Third-party code, models and data

| Component | Used as | License / terms | Notes |
|---|---|---|---|
| Leela Zero (`leela-zero/leela-zero`, `src/Network.cpp`) | `strength_predict/lz_policy.py` re-implements its network forward pass and weight-file format in PyTorch | GPL-3.0-or-later (text: `licenses/GPL-3.0-or-later.txt`) | No upstream source file is copied verbatim; because the module is derived from GPL code, treat distribution of this repository under GPL-3.0-or-later obligations. |
| Leela Zero network weights (zero.sjeng.org) | downloaded by `strength_predict.assets`, not included | no explicit weight license found | Only URLs and sha256 are stored here. |
| Strength Estimator (Chen, Shih & Wu, ICLR 2025; models from https://rlg.iis.sinica.edu.tw/papers/strength-estimator/) | `se_go.pt` is downloaded, not included; `gofeat.py` independently re-implements the MiniZero-style 18-plane Go input | no license / terms stated on the download page (not verified) | Kuboki et al. 2025 (arXiv:2505.00279) is a later paper that *uses* these models; it is not their source. PDF not included. |
| GoAIRatings (`breakwa11/GoAIRatings`) | rating rows and groups quoted in `assets/teachers.json` / `assets/reference/` | see upstream repository | Only short table rows are quoted; the upstream pages are not copied. |
| AI CUP 2026 Go dataset | user-provided input | competition use only | Never committed. |
| Python dependencies (numpy, pandas, pyarrow, numba, lightgbm, torch) | installed via pip | their own licenses | Not vendored. |

This repository itself has no license file yet (private project); add one before any wider distribution, keeping it
compatible with the GPL obligation above.
