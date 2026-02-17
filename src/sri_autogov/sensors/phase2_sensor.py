from __future__ import annotations

"""BPIC-AF Phase-2 sensor wrapper.

BPIC-AF is treated as an **external, orthogonal module** (installed separately)
to preserve scientific validity: the generator (TwinSynth) never depends on
the sensor, and AutoGov uses the sensor as a black-box measurement device.
"""

from typing import Any, Dict, List, Optional

import pandas as pd

try:
    from bpic_af.phase2.metrics import (
        compute_phase2_metrics_v20,
        empirical_variant_probabilities,
        embeddings_from_log_hash,
        Phase2Weights,
    )
except Exception as e:  # pragma: no cover
    compute_phase2_metrics_v20 = None  # type: ignore
    empirical_variant_probabilities = None  # type: ignore
    embeddings_from_log_hash = None  # type: ignore
    Phase2Weights = None  # type: ignore
    _BPIC_IMPORT_ERROR = e


def phase2_prepare(
    df_t: pd.DataFrame,
    *,
    dim: int = 32,
) -> Dict[str, Any]:
    """Pre-compute Phase-2 quantities for a single window.

    Motivation (v22): in streaming control, the baseline window (t1) is reused
    across multiple counterfactual evaluations (θ_before vs θ_proposed, and
    across MC replicates). Recomputing variant probabilities and embeddings for
    the same df_t1 dominates runtime. This helper makes caching explicit.

    Returns a small dict with opaque objects (as provided by BPIC-AF) that can be
    passed back into :func:`phase2_compare` via ``pre_t1``.
    """
    if compute_phase2_metrics_v20 is None:  # pragma: no cover
        raise RuntimeError(
            "BPIC-AF is not available. Install it as an external module (orthogonal sensor) and retry.\n"
            "Expected: pip install -e path/to/bpic-af-v91 (package name: bpic-af-q1)."
        )

    base = empirical_variant_probabilities(df_t)
    emb = embeddings_from_log_hash(df_t, dim=int(dim))
    return {"base_p": base, "embeddings": emb, "dim": int(dim)}


def phase2_compare(
    df_t1: pd.DataFrame,
    df_t2: pd.DataFrame,
    *,
    dim: int = 32,
    weights: Optional[Dict[str, float]] = None,
    enable_novelty: bool = True,
    enable_structural: bool = True,
    enable_smi: bool = True,
    smi_mode: str = "resources",
    pre_t1: Optional[Dict[str, Any]] = None,
    pre_t2: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """Compute BPIC-AF Phase-2 metrics for a counterfactual pair (t1 baseline vs t2 perturbed).

    This aligns with the MAPE-K "Analyze" phase: compare the system state before/after applying Δθ.
    """
    if compute_phase2_metrics_v20 is None:  # pragma: no cover
        raise RuntimeError(
            "BPIC-AF is not available. Install it as an external module (orthogonal sensor) and retry.\n"
            "Expected: pip install -e path/to/bpic-af-v91 (package name: bpic-af-q1)."
        )

    # Default orthogonal weights (freq/sem/struct/coupling)
    if weights is None:
        w = Phase2Weights(w_freq=0.25, w_sem=0.25, w_struct=0.25, w_coupling=0.25, alpha_svar=0.5, beta_smi=0.5)
    else:
        w = Phase2Weights(
            w_freq=float(weights.get("w_freq", 0.25)),
            w_sem=float(weights.get("w_sem", 0.25)),
            w_struct=float(weights.get("w_struct", 0.25)),
            w_coupling=float(weights.get("w_coupling", 0.25)),
            alpha_svar=float(weights.get("alpha_svar", 0.5)),
            beta_smi=float(weights.get("beta_smi", 0.5)),
        )

    # v22 performance path: allow cached precomputations for the baseline window.
    if pre_t1 is not None and int(pre_t1.get("dim", dim)) == int(dim):
        base1 = pre_t1.get("base_p")
        emb1 = pre_t1.get("embeddings")
    else:
        base1 = empirical_variant_probabilities(df_t1)
        emb1 = embeddings_from_log_hash(df_t1, dim=int(dim))

    if pre_t2 is not None and int(pre_t2.get("dim", dim)) == int(dim):
        base2 = pre_t2.get("base_p")
        emb2 = pre_t2.get("embeddings")
    else:
        base2 = empirical_variant_probabilities(df_t2)
        emb2 = embeddings_from_log_hash(df_t2, dim=int(dim))

    m = compute_phase2_metrics_v20(
        df_t1,
        df_t2,
        weights=w,
        base_p_t1=base1,
        base_p_t2=base2,
        embeddings_t1=emb1,
        embeddings_t2=emb2,
        enable_novelty=bool(enable_novelty),
        enable_structural=bool(enable_structural),
        enable_smi=bool(enable_smi),
        smi_mode=str(smi_mode),
    )
    return {str(k): float(v) for k, v in m.items()}


def scalarize_objective(
    metrics: Dict[str, float],
    *,
    primary: str = "phi",
    secondary: Optional[List[str]] = None,
    eps: float = 1e-3,
) -> Dict[str, float]:
    """Lexicographic scalarization to produce a single reward signal."""
    secondary = secondary or []
    res: Dict[str, float] = {}
    if primary not in metrics:
        return {"objective": float("-inf")}

    res[primary] = float(metrics.get(primary, float("nan")))
    for k in secondary:
        if k in metrics:
            res[k] = float(metrics[k])

    obj = float(res[primary])
    sec_sum = 0.0
    for k in secondary:
        v = res.get(k)
        if v is None or pd.isna(v):
            continue
        sec_sum += float(v)
    res["objective"] = float(obj + float(eps) * sec_sum)
    return res
