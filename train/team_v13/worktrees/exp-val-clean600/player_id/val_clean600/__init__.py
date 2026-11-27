"""val_clean600: Zero-overlap, real-geometry (400q x 600c / high-singleton) validation benchmark & post-processing suite."""
from .postproc import (
    zK,
    zrow_f32,
    l2norm_f32,
    add_topK_delta_v2,
    add_dual_topK_delta_v2,
    apply_stage2_recipe,
    apply_post_hubness,
    apply_dual_softmax_hub,
    apply_cap_sinkhorn,
    apply_loo_soft_em_core,
    apply_qq_gated_em,
    apply_stage3_postproc,
    distribution_health_audit,
)
from .benchmark import (
    CACHE_DIR,
    REPO_ROOT,
    assert_zero_overlap,
    compute_v8_fingerprints,
    build_or_load_layer1,
    build_or_load_layer2,
)
from .evaluator import ValClean600Evaluator

__all__ = [
    "CACHE_DIR",
    "REPO_ROOT",
    "zK",
    "zrow_f32",
    "l2norm_f32",
    "add_topK_delta_v2",
    "add_dual_topK_delta_v2",
    "apply_stage2_recipe",
    "apply_post_hubness",
    "apply_dual_softmax_hub",
    "apply_cap_sinkhorn",
    "apply_loo_soft_em_core",
    "apply_qq_gated_em",
    "apply_stage3_postproc",
    "distribution_health_audit",
    "assert_zero_overlap",
    "compute_v8_fingerprints",
    "build_or_load_layer1",
    "build_or_load_layer2",
    "ValClean600Evaluator",
]
