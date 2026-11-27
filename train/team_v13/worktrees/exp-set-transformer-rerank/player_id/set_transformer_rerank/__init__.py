"""Modular Top-30 Cross-Candidate Set-Transformer & Smooth Neural Reranking Engine.

Designed for strict zero-leakage 5-fold player-disjoint OOF training and direct reuse
in downstream backbones (e.g. v12_ultra).
"""
from .models import (
    ContextGatedBilinearRanker,
    ResidContextMLP,
    ResidLinearListNet,
    SetTransformerPairBiasReranker,
    SetTransformerReranker,
    build_rerank_model,
    verify_permutation_equivariance,
)
from .trainer import fit_base_temp, top30_mrr, train_rerank_family
from .simplex_blend import (
    compute_residual_corr_matrix,
    fit_simplex_nll_weights,
    project_to_simplex,
)

__all__ = [
    "SetTransformerReranker",
    "SetTransformerPairBiasReranker",
    "ContextGatedBilinearRanker",
    "ResidLinearListNet",
    "ResidContextMLP",
    "build_rerank_model",
    "verify_permutation_equivariance",
    "fit_base_temp",
    "top30_mrr",
    "train_rerank_family",
    "compute_residual_corr_matrix",
    "fit_simplex_nll_weights",
    "project_to_simplex",
]
