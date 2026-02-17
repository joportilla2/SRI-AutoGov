"""Local identifiability diagnostics for counterfactual policy search.

v24 rationale
------------
The controller (MAPE-K) searches over policy parameters θ. For this to be scientifically
meaningful (and practically learnable), the map θ ↦ ψ(θ) must be locally identifiable:

  - small perturbations in θ induce detectable, non-collinear changes in measured responses ψ
  - the local Jacobian has adequate rank and conditioning

This module computes a finite-difference Jacobian around θ0 using CRN-style evaluation
(same seed schedule) and reports rank/conditioning diagnostics.

Important: this does NOT use any generator-internal sensor feedback. It only evaluates
policies by running the generator and computing external Phase-2 metrics (BPIC-AF).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import json
import numpy as np
import pandas as pd

from ..config import RootCfg, ThetaCfg
from ..sensors.phase2_sensor import phase2_compare, scalarize_objective


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, float(x))))


def _theta_keys(theta: ThetaCfg) -> List[str]:
    return list(theta.as_dict().keys())


def _perturb(theta0: ThetaCfg, key: str, delta: float) -> Tuple[ThetaCfg, ThetaCfg, float, float]:
    """Return (theta_plus, theta_minus, delta_plus, delta_minus).

    If clipping causes one side to collapse, the returned effective delta is adjusted.
    """
    base = float(getattr(theta0, key))
    p = _clip01(base + delta)
    m = _clip01(base - delta)
    # Effective deltas
    dp = float(p - base)
    dm = float(base - m)
    theta_plus = theta0.model_copy(update={key: float(p)})
    theta_minus = theta0.model_copy(update={key: float(m)})
    return theta_plus, theta_minus, dp, dm


def run_identifiability(
    *,
    cfg: RootCfg,
    priors: Dict[str, Any],
    arrivals_series: Optional[pd.Series],
    t_start: pd.Timestamp,
    target_department_code: Optional[int],
    seed: int,
) -> Dict[str, Any]:
    """Compute local Jacobian diagnostics around θ0.

    Returns a JSON-serializable dict.
    """

    # Import generator lazily to keep sri-autogov usable without sri-twinsynth installed.
    try:
        from sri_synth.generate.generator import generate_operational_df as gen_fn  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Could not import sri_synth.generate.generator.generate_operational_df. "
            "Install sri-twinsynth>=0.21.0,<0.22.0."
        ) from e

    theta0 = cfg.controller.theta_init
    keys = _theta_keys(theta0)
    d = len(keys)

    delta = float(getattr(cfg.controller, "identifiability_delta", 0.05) or 0.05)
    mc_reps = int(getattr(cfg.controller, "mc_replicates", 3) or 3)

    arrivals_mode = str(getattr(cfg.twin, "arrivals_mode", "observed"))
    horizon_days = int(cfg.twin.horizon_days)
    case_rate_scale = float(getattr(cfg.twin, "case_rate_scale", 1.0) or 1.0)
    eval_mode = str(getattr(cfg.twin, "eval_mode", "cohort"))
    warm_state_json = getattr(cfg.twin, "warm_state_json", None)

    # Storage: per-key finite differences of Phase-2 metrics
    metric_keys: List[str] = []
    grads: Dict[str, Dict[str, float]] = {k: {} for k in keys}
    objective_grad: Dict[str, float] = {}
    effective_deltas: Dict[str, Dict[str, float]] = {}

    # Helper to simulate one theta given a baseline df
    def _simulate(theta: ThetaCfg, seed_iter: int) -> pd.DataFrame:
        return gen_fn(
            priors=priors,
            theta=theta,
            seed=int(seed_iter),
            t_start=t_start,
            horizon_days=horizon_days,
            case_rate_scale=case_rate_scale,
            target_department_code=target_department_code,
            arrivals_mode=arrivals_mode,
            arrivals_series=arrivals_series,
            eval_mode=eval_mode,
            warm_state_json=warm_state_json,
        )

    # Monte-Carlo evaluation loop (CRN: same seed_iter for baseline/perturbed)
    met_acc_plus: Dict[str, List[Dict[str, float]]] = {k: [] for k in keys}
    met_acc_minus: Dict[str, List[Dict[str, float]]] = {k: [] for k in keys}
    obj_acc_plus: Dict[str, List[float]] = {k: [] for k in keys}
    obj_acc_minus: Dict[str, List[float]] = {k: [] for k in keys}

    for rep in range(int(mc_reps)):
        seed_iter = int(seed) + int(rep)
        df0 = _simulate(theta0, seed_iter)

        for k in keys:
            th_p, th_m, dp, dm = _perturb(theta0, k, delta)
            effective_deltas[k] = {"delta_plus": float(dp), "delta_minus": float(dm)}

            df_p = _simulate(th_p, seed_iter)
            df_m = _simulate(th_m, seed_iter)

            met_p = phase2_compare(
                df0,
                df_p,
                dim=int(cfg.sensor.dim),
                weights=cfg.sensor.weights,
                enable_novelty=cfg.sensor.enable_novelty,
                enable_structural=cfg.sensor.enable_structural,
                enable_smi=cfg.sensor.enable_smi,
                smi_mode=cfg.sensor.smi_mode,
            )
            met_m = phase2_compare(
                df0,
                df_m,
                dim=int(cfg.sensor.dim),
                weights=cfg.sensor.weights,
                enable_novelty=cfg.sensor.enable_novelty,
                enable_structural=cfg.sensor.enable_structural,
                enable_smi=cfg.sensor.enable_smi,
                smi_mode=cfg.sensor.smi_mode,
            )

            met_acc_plus[k].append({kk: float(vv) for kk, vv in met_p.items() if isinstance(vv, (int, float))})
            met_acc_minus[k].append({kk: float(vv) for kk, vv in met_m.items() if isinstance(vv, (int, float))})

            obj_p = float(
                scalarize_objective(
                    met_p,
                    primary=cfg.objectives.primary,
                    secondary=cfg.objectives.secondary,
                    eps=float(cfg.objectives.eps),
                ).get("objective", float("nan"))
            )
            obj_m = float(
                scalarize_objective(
                    met_m,
                    primary=cfg.objectives.primary,
                    secondary=cfg.objectives.secondary,
                    eps=float(cfg.objectives.eps),
                ).get("objective", float("nan"))
            )
            obj_acc_plus[k].append(obj_p)
            obj_acc_minus[k].append(obj_m)

            if not metric_keys:
                metric_keys = sorted(list(met_p.keys()))

    if not metric_keys:
        raise RuntimeError("No Phase-2 metrics were produced; cannot compute identifiability Jacobian.")

    # Aggregate (mean across reps) and compute finite differences
    J = np.zeros((len(metric_keys), d), dtype=float)
    for j, k in enumerate(keys):
        mp = {mk: float(np.mean([m.get(mk, float("nan")) for m in met_acc_plus[k]])) for mk in metric_keys}
        mm = {mk: float(np.mean([m.get(mk, float("nan")) for m in met_acc_minus[k]])) for mk in metric_keys}

        dp = float(effective_deltas.get(k, {}).get("delta_plus", delta))
        dm = float(effective_deltas.get(k, {}).get("delta_minus", delta))
        denom = float(dp + dm) if (dp + dm) > 0 else float("nan")

        for i, mk in enumerate(metric_keys):
            a = mp.get(mk, float("nan"))
            b = mm.get(mk, float("nan"))
            if denom > 0 and np.isfinite(a) and np.isfinite(b):
                J[i, j] = float((a - b) / denom)
            else:
                J[i, j] = float("nan")

        # Objective gradient
        op = float(np.mean(obj_acc_plus[k])) if obj_acc_plus[k] else float("nan")
        om = float(np.mean(obj_acc_minus[k])) if obj_acc_minus[k] else float("nan")
        if denom > 0 and np.isfinite(op) and np.isfinite(om):
            objective_grad[k] = float((op - om) / denom)
        else:
            objective_grad[k] = float("nan")

        grads[k] = {metric_keys[i]: float(J[i, j]) for i in range(len(metric_keys))}

    # SVD diagnostics (ignore NaNs by replacing with 0; report if any NaNs exist)
    has_nans = bool(np.isnan(J).any())
    J_f = np.nan_to_num(J, nan=0.0, posinf=0.0, neginf=0.0)
    try:
        _, s, _ = np.linalg.svd(J_f, full_matrices=False)
        s = np.asarray(s, dtype=float)
    except Exception:
        s = np.array([], dtype=float)

    # Rank with a relative tolerance
    rank = 0
    cond = float("inf")
    if s.size:
        tol = float(max(s) * 1e-8)
        rank = int(np.sum(s > tol))
        s_nonzero = s[s > tol]
        if s_nonzero.size:
            cond = float(s_nonzero.max() / s_nonzero.min())

    report: Dict[str, Any] = {
        "meta": {
            "module": "sri_autogov.control.identifiability",
            "version": "0.24.0",
            "mc_reps": int(mc_reps),
            "delta": float(delta),
            "seed": int(seed),
            "arrivals_mode": arrivals_mode,
            "horizon_days": int(horizon_days),
            "eval_mode": str(eval_mode),
        },
        "theta0": theta0.as_dict(),
        "theta_keys": keys,
        "metric_keys": metric_keys,
        "effective_deltas": effective_deltas,
        "jacobian": {
            "matrix": J.tolist(),
            "has_nans": has_nans,
            "singular_values": s.tolist() if s.size else [],
            "rank": int(rank),
            "condition_number": float(cond),
        },
        "objective_gradient": objective_grad,
        "metric_gradients": grads,
    }

    return report
