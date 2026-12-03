# Third-party code, models and data

Two different kinds of rights are involved here and they are listed separately: (1) **code** in this repository that is
derived from third-party source code, and (2) **external weights and data** that this repository only points to (URL +
sha256) and never contains.

## 1. Derived code in this repository (GPL-3.0-or-later)

| File | Derived from | License | Notes |
|---|---|---|---|
| `strength_predict/lz_policy.py` | Leela Zero (`leela-zero/leela-zero`), `src/Network.cpp`: network forward pass and weight-file format, re-implemented in PyTorch | GPL-3.0-or-later (full text: `licenses/GPL-3.0-or-later.txt`) | No upstream source file is copied verbatim, but the module is a derived work of GPL code: distributing it (or this repository with it) carries the GPL-3.0-or-later obligations for this file. |

Within `external/strength_predict/` this is the only file recorded as derived from third-party source code. `gofeat.py` re-implements the MiniZero-style
18-plane Go input independently (see section 2, Strength Estimator).

## 2. External weights and data (not included; separate rights)

The GPL above applies to the code only; it does **not** license any network weights or data. Each item below keeps its
own terms, and none of them is stored in this repository.

| Component | Used as | License / terms | Notes |
|---|---|---|---|
| Leela Zero network weights (zero.sjeng.org; 35 networks of the `base35` set) | downloaded by `strength_predict.assets fetch`, not included | **not verified**: no explicit weight license found (checked 2026-11-26); the Leela Zero *code* license (GPL-3.0) is not a weight license | URL, `sha256_compressed` and `sha256_weights` of each network: `assets/teachers.json`. |
| KataGo Human SL network `b18c384nbt-humanv0` (used elsewhere in this repository, `external/katago/`) | downloaded from the official KataGo v1.15.0 release, not included | KataGo neural network license, https://katagotraining.org/network_license/ (names the KataGo Human SL Network) | URL + sha256: `configs/weights_source.json` at the repository root. |
| Strength Estimator (Chen, Shih & Wu, ICLR 2025; models from https://rlg.iis.sinica.edu.tw/papers/strength-estimator/) | `se_go.pt` is not used by this repository's pipeline (removed from `assets/assets.json`), not included | no license / terms stated on the download page (not verified) | Kuboki et al. 2025 (arXiv:2505.00279) is a later paper that *uses* these models; it is not their source. PDF not included. |
| GoAIRatings (`breakwa11/GoAIRatings`) | rating rows and groups quoted in `assets/teachers.json` (`rating_group`, `rating_row`) | see upstream repository (not verified) | Only short table rows are quoted; the upstream pages are not copied. |
| AI CUP 2026 Go dataset | user-provided input | competition use only | Never committed. |
| Python dependencies (numpy, pandas, pyarrow, numba, lightgbm, torch) | installed via pip | their own licenses | Not vendored. |

## 3. This repository

The repository has no root license file: the choice of license needs a decision by the rights holders. Any license chosen
later must stay compatible with the GPL-3.0-or-later obligation of `lz_policy.py` (section 1), and does not change the
terms of the external weights and data (section 2).
