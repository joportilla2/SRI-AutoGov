from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import json
import math
import time
import numpy as np
import pandas as pd

from ..config import RootCfg, ThetaCfg
from ..sensors.phase2_sensor import phase2_compare, phase2_prepare, scalarize_objective

try:  # optional dependency (v22: sequential MC stopping can use Student-t)
    from scipy.stats import t as _student_t  # type: ignore
except Exception:  # pragma: no cover
    _student_t = None


# -----------------------------
# Generator interface
# -----------------------------
def _load_priors(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def _discover_validation_report(priors_path: Path) -> Optional[Path]:
    """Best-effort discovery of TwinSynth validation_report.json.

    Expected layout:
      <twinsynth_out>/priors/priors_target_XX.json
      <twinsynth_out>/validation_report.json
      <twinsynth_out>/reports/validation_report.json
    """

    priors_path = priors_path.resolve()
    candidates: List[Path] = []

    # Same folder as priors
    candidates.append(priors_path.parent / "validation_report.json")

    # One level up (common TwinSynth out_dir)
    if priors_path.parent.parent != priors_path.parent:
        candidates.append(priors_path.parent.parent / "validation_report.json")
        candidates.append(priors_path.parent.parent / "reports" / "validation_report.json")
        candidates.append(priors_path.parent.parent / "report" / "validation_report.json")

    for c in candidates:
        if c.exists() and c.is_file():
            return c

    # Shallow recursive search (depth<=2) as a fallback
    root = priors_path.parent.parent if priors_path.parent.parent.exists() else priors_path.parent
    try:
        for p in root.rglob("validation_report.json"):
            # avoid deep/unbounded walks
            if len(p.relative_to(root).parts) <= 3 and p.is_file():
                return p
    except Exception:
        pass

    return None


def _env_fingerprint() -> Dict[str, Any]:
    """Environment fingerprint for reproducibility."""

    import platform
    import sys
    from importlib import metadata

    pkgs: List[str] = []
    try:
        for dist in metadata.distributions():
            name = dist.metadata.get("Name") or dist.metadata.get("Summary")
            ver = dist.version
            if name:
                pkgs.append(f"{name}=={ver}")
    except Exception:
        pkgs = []

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": sorted(set(pkgs)),
    }


def _try_import_generator():
    try:
        # v13: operational wrapper (supports warm-start in event_time mode)
        from sri_synth.generate.generator import generate_operational_df  # type: ignore

        return generate_operational_df
    except Exception:
        return None


def _try_import_streaming():
    """Import TwinSynth streaming API (stateful incremental generation)."""
    try:
        from sri_synth.generate.streaming import (  # type: ignore
            init_stream_state,
            generate_stream_step,
            clone_stream_state,
        )

        return init_stream_state, generate_stream_step, clone_stream_state
    except Exception:
        return None


# -----------------------------
# Thompson sampling on discrete actions
# -----------------------------
@dataclass
class ArmState:
    mu: float
    var: float
    n: int = 0


def _enumerate_actions(theta: ThetaCfg, step: float) -> List[Tuple[str, float]]:
    keys = list(theta.as_dict().keys())
    actions: List[Tuple[str, float]] = []
    for k in keys:
        actions.append((k, +float(step)))
        actions.append((k, -float(step)))
    return actions


def _apply_action(theta: ThetaCfg, action: Tuple[str, float]) -> ThetaCfg:
    k, delta = action
    d = theta.as_dict()
    d[k] = float(np.clip(float(d[k]) + float(delta), 0.0, 1.0))
    return ThetaCfg.model_validate(d)


def _init_bandit(actions: List[Tuple[str, float]], mu0: float, var0: float) -> Dict[str, ArmState]:
    st: Dict[str, ArmState] = {}
    for a in actions:
        aid = f"{a[0]}:{a[1]:+.3f}"
        st[aid] = ArmState(mu=float(mu0), var=float(var0), n=0)
    return st


def _thompson_select(rng: np.random.Generator, bandit: Dict[str, ArmState]) -> str:
    best_id = None
    best_sample = float("-inf")
    for aid, s in bandit.items():
        samp = float(rng.normal(loc=s.mu, scale=float(np.sqrt(max(s.var, 1e-12)))))
        if samp > best_sample:
            best_sample = samp
            best_id = aid
    assert best_id is not None
    return best_id


def _bayes_update_normal_known_var(state: ArmState, reward: float, noise_var: float) -> ArmState:
    """Conjugate update for Normal mean with known observation noise variance."""
    noise_var = float(max(noise_var, 1e-9))
    prior_mu, prior_var = float(state.mu), float(max(state.var, 1e-12))
    post_var = 1.0 / (1.0 / prior_var + 1.0 / noise_var)
    post_mu = post_var * (prior_mu / prior_var + float(reward) / noise_var)
    return ArmState(mu=float(post_mu), var=float(post_var), n=int(state.n) + 1)


# -----------------------------
# Streaming helpers
# -----------------------------
def _ensure_eventlog_schema(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    """Defensive schema normalization (timestamps, dtypes).

    v22: allow ``copy=False`` for performance in tight control loops.
    """
    if df is None or df.empty:
        return pd.DataFrame(
            columns=["case_id", "process_id", "variant_id", "event_idx", "activity", "timestamp", "resource"]
        )

    d = df.copy() if copy else df

    # Timestamp: normalize to UTC only when needed.
    ts = d.get("timestamp")
    if ts is None:
        raise KeyError("eventlog missing required column: 'timestamp'")

    if not pd.api.types.is_datetime64_any_dtype(ts):
        d["timestamp"] = pd.to_datetime(ts, utc=True, errors="coerce")
    else:
        # Ensure tz-aware UTC where possible.
        try:
            if getattr(ts.dt, "tz", None) is None:
                d["timestamp"] = ts.dt.tz_localize("UTC")
            else:
                d["timestamp"] = ts.dt.tz_convert("UTC")
        except Exception:
            d["timestamp"] = pd.to_datetime(ts, utc=True, errors="coerce")

    d = d.dropna(subset=["case_id", "process_id", "variant_id", "event_idx", "activity", "timestamp", "resource"])

    # Cast identifiers (assumes generator already provides clean types).
    d["process_id"] = d["process_id"].astype(int)
    d["variant_id"] = d["variant_id"].astype(int)
    d["event_idx"] = d["event_idx"].astype(int)
    return d


def _window_slice(df: pd.DataFrame, *, end: pd.Timestamp, window_days: int) -> pd.DataFrame:
    end = pd.to_datetime(end, utc=True)
    start = end - pd.Timedelta(days=int(window_days))
    d = _ensure_eventlog_schema(df)
    if d.empty:
        return d
    return d[(d["timestamp"] >= start) & (d["timestamp"] < end)].copy()


def _trim_log_to_window(df: pd.DataFrame, *, end: pd.Timestamp, window_days: int) -> pd.DataFrame:
    """Trim an event-log to a rolling window (v22).

    v21 keeps an unbounded in-memory log in streaming mode. Each counterfactual
    evaluation performs O(|log|) slicing/concatenation, which yields O(T^2)
    behaviour over T control steps.

    v22 maintains a bounded in-memory window, making downstream operations
    O(window_size) per control step.
    """
    if df is None or df.empty:
        return df
    end = pd.to_datetime(end, utc=True)
    cutoff = end - pd.Timedelta(days=int(window_days))
    return df.loc[df["timestamp"] >= cutoff].reset_index(drop=True)


def _paired_mean_ci(diffs: List[float], *, alpha: float = 0.05) -> Dict[str, float]:
    """Mean and (1-α) CI for paired differences.

    Uses Student-t when SciPy is available; otherwise falls back to Normal.
    """
    n = int(len(diffs))
    if n <= 0:
        return {"n": 0.0, "mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}

    mean = float(np.mean(diffs))
    if n == 1:
        return {"n": float(n), "mean": mean, "ci_lo": float("-inf"), "ci_hi": float("inf")}

    s = float(np.std(diffs, ddof=1))
    se = s / math.sqrt(n) if s > 0 else 0.0
    if se == 0.0:
        return {"n": float(n), "mean": mean, "ci_lo": mean, "ci_hi": mean}

    if _student_t is not None:
        tcrit = float(_student_t.ppf(1.0 - alpha / 2.0, df=n - 1))
    else:  # pragma: no cover
        # Normal approximation.
        tcrit = 1.96

    half = tcrit * se
    return {"n": float(n), "mean": mean, "ci_lo": mean - half, "ci_hi": mean + half}


# -----------------------------
# MAPE-K loop (counterfactual)
# -----------------------------
def run_mape_k_batch(cfg: RootCfg) -> Dict[str, str]:
    out_dir = Path(cfg.project.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    priors = _load_priors(cfg.twin.priors_target_json)
    target_dc = str(priors.get("meta", {}).get("target_department_code", "54")).zfill(2)

    # v13 guard: event_time mode requires the warm-start state file.
    if str(getattr(cfg.twin, "eval_mode", "cohort") or "cohort").strip().lower() == "event_time":
        ws = getattr(cfg.twin, "warm_state_json", None)
        if not ws or not Path(str(ws)).exists():
            raise ValueError("twin.eval_mode='event_time' requires twin.warm_state_json (warm_start_traces.json)")

    rng = np.random.default_rng(int(cfg.project.seed))

    # v18: Monte Carlo replicates (batch) with common random numbers (CRN)
    mc_reps = int(max(1, getattr(cfg.controller, "mc_replicates", 1) or 1))
    ci_alpha = float(getattr(cfg.controller, "ci_alpha", 0.05) or 0.05)

    arrivals_mode = str(getattr(cfg.twin, "arrivals_mode", "model"))
    arrivals_series = None
    if arrivals_mode == "observed":
        if not getattr(cfg.twin, "arrivals_series_csv", None):
            raise ValueError(
                "twin.arrivals_mode=observed requires twin.arrivals_series_csv in sri-autogov (batch mode). "
                "Autogov calls the generator directly and cannot infer arrivals from real logs."
            )
        adf = pd.read_csv(cfg.twin.arrivals_series_csv)
        # expected schema: week_start, arrivals
        if "week_start" not in adf.columns:
            # tolerate alternative column naming
            for cand in ["week", "week_start_utc", "date"]:
                if cand in adf.columns:
                    adf = adf.rename(columns={cand: "week_start"})
                    break
        if "arrivals" not in adf.columns:
            for cand in ["n_cases", "count"]:
                if cand in adf.columns:
                    adf = adf.rename(columns={cand: "arrivals"})
                    break
        if "week_start" not in adf.columns or "arrivals" not in adf.columns:
            raise ValueError("arrivals_series_csv must contain columns week_start and arrivals")
        adf["week_start"] = pd.to_datetime(adf["week_start"], utc=True, errors="coerce")
        adf = adf.dropna(subset=["week_start"]).sort_values("week_start")
        arrivals_series = pd.Series(adf["arrivals"].astype(float).values, index=adf["week_start"])


    gen_fn = None
    if cfg.twin.mode == "import":
        gen_fn = _try_import_generator()
        if gen_fn is None:
            raise RuntimeError(
                "mode=import requires sri-twinsynth installed in the same environment "
                "(pip install -e path/to/sri-twinsynth-q1v21)."
            )

    theta_current = cfg.controller.theta_init
    actions = _enumerate_actions(theta_current, step=float(cfg.controller.step_size))
    bandit = _init_bandit(actions, mu0=cfg.controller.bandit.prior_mean, var0=cfg.controller.bandit.prior_var)

    best_theta = theta_current
    best_obj = float("-inf")
    best_metrics: Dict[str, float] = {}

    records: List[Dict[str, Any]] = []

    for it in range(int(cfg.controller.iterations)):
        # Snapshot θ before proposing Δθ
        theta_before = ThetaCfg.model_validate(theta_current.as_dict())

        # ---------------- Plan (Δθ) via Thompson Sampling
        chosen_arm = _thompson_select(rng, bandit)
        k, delta = chosen_arm.split(":")
        delta_f = float(delta)
        theta_proposed = _apply_action(theta_current, (k, delta_f))

        # ---------------- Monitor/Execute/Analyze with Monte Carlo replicates (CRN)
        obj_reps: List[float] = []
        metrics_reps: List[Dict[str, float]] = []
        seed_anchor = int(rng.integers(0, 2**31 - 1))

        if cfg.twin.mode == "files":
            # For file mode, we cannot generate counterfactual t2.
            mc_reps_eff = 1
        else:
            mc_reps_eff = mc_reps

        for rep in range(int(mc_reps_eff)):
            seed_iter = int((seed_anchor + 1000003 * rep) % (2**31 - 1))
            if cfg.twin.mode == "files":
                if not cfg.twin.event_log_csv:
                    raise ValueError("mode=files requires twin.event_log_csv")
                df_t1 = pd.read_csv(cfg.twin.event_log_csv)
                df_t1["timestamp"] = pd.to_datetime(df_t1["timestamp"], utc=True, errors="coerce")
                df_t2 = df_t1.copy()
            else:
                t_start = pd.to_datetime(cfg.twin.holdout_start, utc=True)
                df_t1 = gen_fn(
                    priors=priors,
                    theta=theta_current,
                    seed=seed_iter,
                    t_start=t_start,
                    horizon_days=int(cfg.twin.horizon_days),
                    case_rate_scale=float(cfg.twin.case_rate_scale),
                    target_department_code=target_dc,
                    arrivals_mode=arrivals_mode,
                    arrivals_series=arrivals_series,
                    eval_mode=str(getattr(cfg.twin, "eval_mode", "cohort") or "cohort"),
                    warm_state_json=getattr(cfg.twin, "warm_state_json", None),
                )

                df_t2 = gen_fn(
                    priors=priors,
                    theta=theta_proposed,
                    seed=seed_iter,  # CRN within replicate
                    t_start=t_start,
                    horizon_days=int(cfg.twin.horizon_days),
                    case_rate_scale=float(cfg.twin.case_rate_scale),
                    target_department_code=target_dc,
                    arrivals_mode=arrivals_mode,
                    arrivals_series=arrivals_series,
                    eval_mode=str(getattr(cfg.twin, "eval_mode", "cohort") or "cohort"),
                    warm_state_json=getattr(cfg.twin, "warm_state_json", None),
                )

            met = phase2_compare(
                df_t1,
                df_t2,
                dim=int(cfg.sensor.dim),
                weights=cfg.sensor.weights,
                enable_novelty=cfg.sensor.enable_novelty,
                enable_structural=cfg.sensor.enable_structural,
                enable_smi=cfg.sensor.enable_smi,
                smi_mode=cfg.sensor.smi_mode,
            )
            obj_pack = scalarize_objective(met, primary=cfg.objectives.primary, secondary=cfg.objectives.secondary, eps=float(cfg.objectives.eps))
            obj_reps.append(float(obj_pack.get("objective", float("-inf"))))
            metrics_reps.append({k: float(v) for k, v in met.items()})

        # Aggregate
        obj_arr = np.asarray(obj_reps, dtype=float)
        obj_mean = float(np.nanmean(obj_arr)) if len(obj_arr) else float("-inf")
        obj_std = float(np.nanstd(obj_arr, ddof=1)) if len(obj_arr) > 1 else 0.0
        if len(obj_arr) > 1:
            from statistics import NormalDist

            z = float(NormalDist().inv_cdf(1.0 - ci_alpha / 2.0))
            se = float(obj_std / float(np.sqrt(len(obj_arr))))
            obj_ci_low = float(obj_mean - z * se)
            obj_ci_high = float(obj_mean + z * se)
        else:
            obj_ci_low = float(obj_mean)
            obj_ci_high = float(obj_mean)

        # Mean metrics
        metrics: Dict[str, float] = {}
        if metrics_reps:
            keys = sorted(set().union(*[m.keys() for m in metrics_reps]))
            for kk in keys:
                vals = [float(m.get(kk, float("nan"))) for m in metrics_reps]
                metrics[kk] = float(np.nanmean(np.asarray(vals, dtype=float)))

        # ---------------- Knowledge (posterior update)
        # Update posterior using mean reward. Variance of the mean is reduced by mc_reps.
        noise_eff = float(cfg.controller.bandit.reward_noise_var) / float(max(1, len(obj_arr)))
        bandit[chosen_arm] = _bayes_update_normal_known_var(bandit[chosen_arm], reward=obj_mean, noise_var=noise_eff)

        accepted = False
        if bool(getattr(cfg.controller, "accept_if_ci_positive", False)) and len(obj_arr) > 1:
            # Conservative: accept only if CI lower bound is positive.
            if obj_ci_low > 0.0:
                theta_current = theta_proposed
                accepted = True
        else:
            if bool(cfg.controller.accept_if_positive):
                if obj_mean > 0.0:
                    theta_current = theta_proposed
                    accepted = True
            else:
                # greedy accept if it improves the best objective
                if obj_mean > best_obj:
                    theta_current = theta_proposed
                    accepted = True

        if obj_mean > best_obj:
            best_obj = obj_mean
            best_theta = theta_proposed
            best_metrics = metrics

        records.append(
            {
                "iteration": int(it),
                "seed_iter": int(seed_anchor),
                "arm": chosen_arm,
                "accepted": bool(accepted),
                "objective_mean": float(obj_mean),
                "objective_std": float(obj_std),
                "objective_ci_low": float(obj_ci_low),
                "objective_ci_high": float(obj_ci_high),
                **{f"theta_before_{k}": float(v) for k, v in theta_before.as_dict().items()},
                **{f"theta_current_{k}": float(v) for k, v in theta_current.as_dict().items()},
                **{f"theta_prop_{k}": float(v) for k, v in theta_proposed.as_dict().items()},
                **{f"metric_{k}": float(v) for k, v in metrics.items()},
            }
        )

    df_rec = pd.DataFrame(records)
    it_path = out_dir / "iterations.csv"
    df_rec.to_csv(it_path, index=False)

    best_path = out_dir / "best_theta.json"
    with open(best_path, "w", encoding="utf-8") as f:
        json.dump(
            {"theta": best_theta.as_dict(), "best_objective": best_obj, "metrics": best_metrics},
            f,
            ensure_ascii=False,
            indent=2,
        )

    # bandit posterior state
    bandit_path = out_dir / "bandit_state.json"
    with open(bandit_path, "w", encoding="utf-8") as f:
        json.dump({k: {"mu": v.mu, "var": v.var, "n": v.n} for k, v in bandit.items()}, f, ensure_ascii=False, indent=2)

    know_path = out_dir / "knowledge.jsonl"
    with open(know_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "0.24.0",
                "priors_target_json": cfg.twin.priors_target_json,
                "target_department_code": target_dc,
                "iterations": int(cfg.controller.iterations),
                "step_size": float(cfg.controller.step_size),
                "accept_if_positive": bool(cfg.controller.accept_if_positive),
                "mc_replicates": int(mc_reps),
                "accept_if_ci_positive": bool(getattr(cfg.controller, "accept_if_ci_positive", False)),
                "ci_alpha": float(ci_alpha),
                "sensor": cfg.sensor.model_dump(),
                "objectives": cfg.objectives.model_dump(),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Persist audit meta + canonical trace copies
    if audit_enabled and audit_dir is not None:
        import shutil

        run_finished_ts = time.time()
        run_meta = {
            "controller_version": "0.24.0",
            "started_unix": float(run_started_ts),
            "finished_unix": float(run_finished_ts),
            "wallclock_seconds": float(run_finished_ts - run_started_ts),
            "out_dir": str(out_dir),
            "audit_dir": str(audit_dir),
            "twin_priors": str(Path(cfg.twin.priors_target_json).resolve()),
            "twin_validation_status": twin_status,
            "twin_validation_source": str(twin_validation_path) if twin_validation_path else None,
            "artifacts": {
                "stream_event_log_csv": str(log_path),
                "stream_iterations_csv": str(it_path),
                "best_theta_json": str(best_path),
                "bandit_state_json": str(bandit_path),
                "manifest_json": str(manifest_path),
            },
        }
        _write_json(audit_dir / "run_meta.json", run_meta)

        if bool(getattr(audit_cfg, "save_trace_csv", True)):
            for p in [log_path, it_path, best_path, bandit_path, manifest_path]:
                try:
                    shutil.copy2(p, audit_dir / Path(p).name)
                except Exception:
                    pass

    return {
        "iterations_csv": str(it_path),
        "best_theta_json": str(best_path),
        "bandit_state_json": str(bandit_path),
        "knowledge_jsonl": str(know_path),
        "manifest_json": str(manifest_path),
    }


def run_mape_k_stream(cfg: RootCfg) -> Dict[str, str]:
    """Streaming MAPE-K controller.

    The controller advances the TwinSynth simulation in *steps* (streamingCfg.step_days).
    Each step compares a rolling window (streamingCfg.window_days) before/after the step
    using the external BPIC-AF sensor, and uses Thompson Sampling to learn which Δθ actions
    increase the chosen objective.
    """

    if cfg.twin.mode != "import":
        raise RuntimeError("streaming mode requires twin.mode=import (needs sri-twinsynth installed).")

    stream_api = _try_import_streaming()
    if stream_api is None:
        raise RuntimeError(
            "streaming requires sri-twinsynth installed in the same environment "
            "(pip install -e path/to/sri-twinsynth-q1v21)."
        )
    init_stream_state, generate_stream_step, clone_stream_state = stream_api

    out_dir = Path(cfg.project.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------
    # Audit bundle (Q1 reproducibility)
    # ------------------------------------------------------------
    audit_cfg = getattr(cfg, "audit", None)
    audit_enabled = bool(getattr(audit_cfg, "enable", False))
    audit_dir: Optional[Path] = None
    twin_validation_path: Optional[Path] = None
    twin_validation: Optional[Dict[str, Any]] = None
    twin_status: Optional[str] = None
    run_started_ts = time.time()

    if audit_enabled:
        audit_dir = (out_dir / str(getattr(audit_cfg, "dir_name", "audit"))).resolve()
        audit_dir.mkdir(parents=True, exist_ok=True)

        if bool(getattr(audit_cfg, "save_resolved_config", True)):
            _write_json(audit_dir / "config_resolved.json", cfg.model_dump())

        if bool(getattr(audit_cfg, "save_environment", True)):
            _write_json(audit_dir / "environment.json", _env_fingerprint())

        # TwinSynth validation report discovery (optional but strongly recommended)
        gate = str(getattr(audit_cfg, "twin_gate", "warn") or "warn").strip().lower()
        explicit_vr = getattr(audit_cfg, "twin_validation_report_json", None)
        if explicit_vr:
            twin_validation_path = Path(str(explicit_vr)).expanduser().resolve()
        else:
            twin_validation_path = _discover_validation_report(Path(cfg.twin.priors_target_json))

        if gate != "off":
            if twin_validation_path and twin_validation_path.exists():
                try:
                    with open(twin_validation_path, "r", encoding="utf-8") as f:
                        twin_validation = json.load(f)
                    twin_status = (
                        str(
                            (twin_validation.get("decision", {}) or {}).get("digital_twin_status")
                            or twin_validation.get("digital_twin_status")
                            or "UNKNOWN"
                        )
                        .strip()
                        .upper()
                    )

                    # Persist the exact report snapshot used in this run.
                    _write_json(audit_dir / "twin_validation_report.json", twin_validation)

                    if gate == "fail" and twin_status not in {"PASS", "OK"}:
                        raise RuntimeError(
                            f"Digital twin validation gate FAILED (status={twin_status}). "
                            f"See: {twin_validation_path}"
                        )
                except Exception as e:
                    if gate == "fail":
                        raise
                    # warn-only mode: carry on but record the failure
                    twin_status = "UNREADABLE"
                    _write_json(
                        audit_dir / "twin_validation_error.json",
                        {
                            "path": str(twin_validation_path) if twin_validation_path else None,
                            "error": repr(e),
                        },
                    )
            else:
                if gate == "fail":
                    raise FileNotFoundError(
                        "twin_gate='fail' but no validation_report.json was found. "
                        "Provide audit.twin_validation_report_json explicitly or place the report next to priors_target_json."
                    )

    # Expose the twin validation status in the console for traceability
    if twin_status:
        print(f"[dim]Twin validation status: {twin_status}[/dim]")

    priors = _load_priors(cfg.twin.priors_target_json)
    target_dc = str(priors.get("meta", {}).get("target_department_code", "54")).zfill(2)

    rng = np.random.default_rng(int(cfg.project.seed))

    # Bandit on discrete Δθ arms
    theta_current = cfg.controller.theta_init
    actions = _enumerate_actions(theta_current, step=float(cfg.controller.step_size))
    bandit = _init_bandit(actions, mu0=cfg.controller.bandit.prior_mean, var0=cfg.controller.bandit.prior_var)

    step_days = int(cfg.streaming.step_days)
    window_days = int(cfg.streaming.window_days)
    warmup_steps = int(cfg.streaming.warmup_steps)
    max_steps = int(cfg.streaming.max_steps)
    mc_reps = int(max(1, cfg.streaming.mc_replicates))

    t0 = pd.to_datetime(cfg.twin.holdout_start, utc=True)
    state = init_stream_state(seed_master=int(cfg.project.seed), t_start=t0)

    # v22 performance: keep only a bounded rolling window in memory. Full logs
    # remain persisted to disk via append-only CSV.
    log_df = pd.DataFrame(
        columns=["case_id", "process_id", "variant_id", "event_idx", "activity", "timestamp", "resource"]
    )
    log_path = out_dir / "stream_event_log.csv"

    def _append_step(df_step: pd.DataFrame):
        nonlocal log_df
        # No-copy path is safe: df_step is generated by the twin per-step.
        df_step = _ensure_eventlog_schema(df_step, copy=False)
        if df_step.empty:
            return
        log_df = pd.concat([log_df, df_step], ignore_index=True)
        # Bound memory: keep only the last window_days.
        try:
            end_t = pd.to_datetime(state.t_current, utc=True)
        except Exception:
            end_t = pd.Timestamp.utcnow().tz_localize("UTC")
        log_df = _trim_log_to_window(log_df, end=end_t, window_days=window_days)
        # append to disk for long runs
        header = not log_path.exists()
        df_step.to_csv(log_path, mode="a", header=header, index=False)

    # Warmup: advance the simulator without learning to populate the window
    for _ in range(int(warmup_steps)):
        df_step, state = generate_stream_step(
            priors=priors,
            theta=theta_current,
            state=state,
            step_days=step_days,
            case_rate_scale=float(cfg.twin.case_rate_scale),
            target_department_code=target_dc,
        )
        _append_step(df_step)

    records: List[Dict[str, Any]] = []

    cache_t1 = bool(getattr(cfg.streaming, "cache_t1", True))
    use_sequential_mc = bool(getattr(cfg.streaming, "use_sequential_mc", True))
    mc_min_reps = int(getattr(cfg.streaming, "mc_min_replicates", 2))
    mc_alpha = float(getattr(cfg.streaming, "mc_alpha", 0.05))
    mc_margin = float(getattr(cfg.streaming, "mc_margin", 0.0))

    def _evaluate_theta(
        theta_eval: ThetaCfg,
        *,
        state_base,
        w1: pd.DataFrame,
        pre_t1: Optional[Dict[str, Any]] = None,
        w1_tail_hint: Optional[pd.DataFrame] = None,
    ) -> Tuple[Dict[str, float], float, "pd.DataFrame", Any]:
        """Advance one counterfactual step and score it.

        v22 avoids concatenating the full log: it composes the candidate window
        from the already-trimmed baseline window (w1) plus the synthetic step.
        """
        df_step_cf, st2 = generate_stream_step(
            priors=priors,
            theta=theta_eval,
            state=state_base,
            step_days=step_days,
            case_rate_scale=float(cfg.twin.case_rate_scale),
            target_department_code=target_dc,
        )
        df_step_cf = _ensure_eventlog_schema(df_step_cf, copy=False)

        # Window ends
        t2_end = pd.to_datetime(st2.t_current, utc=True)
        cutoff2 = t2_end - pd.Timedelta(days=int(window_days))

        # Candidate window
        # Optimization: allow caller to pass the (w1 >= cutoff2) slice once per decision step.
        w1_tail = w1_tail_hint if w1_tail_hint is not None else w1.loc[w1["timestamp"] >= cutoff2]
        w2 = pd.concat([w1_tail, df_step_cf], ignore_index=True)
        w2 = w2[(w2["timestamp"] >= cutoff2) & (w2["timestamp"] < t2_end)].copy()
        if not w2.empty and not w2["timestamp"].is_monotonic_increasing:
            w2 = w2.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

        if w1.empty or w2.empty:
            return {}, 0.0, df_step_cf, st2

        metrics = phase2_compare(
            w1,
            w2,
            dim=int(cfg.sensor.dim),
            weights=cfg.sensor.weights,
            enable_novelty=cfg.sensor.enable_novelty,
            enable_structural=cfg.sensor.enable_structural,
            enable_smi=cfg.sensor.enable_smi,
            smi_mode=cfg.sensor.smi_mode,
            pre_t1=pre_t1,
        )
        obj_pack = scalarize_objective(
            metrics,
            primary=cfg.objectives.primary,
            secondary=cfg.objectives.secondary,
            eps=float(cfg.objectives.eps),
        )
        return metrics, float(obj_pack.get("objective", float("-inf"))), df_step_cf, st2

    n_decisions = 1 if cfg.run.mode == "stream_eval" else int(max_steps)

    for it in range(int(n_decisions)):
        t_it0 = time.perf_counter()

        theta_before = ThetaCfg.model_validate(theta_current.as_dict())

        # Baseline window (already bounded in-memory) + optional cache.
        w1 = log_df
        pre_t1: Optional[Dict[str, Any]] = None
        if cache_t1 and not w1.empty:
            try:
                pre_t1 = phase2_prepare(w1, dim=int(cfg.sensor.dim))
            except Exception:
                pre_t1 = None

        # Optimization: (w1 >= cutoff2) is the same slice for all theta evaluations
        # within this decision step because t2_end = t_current + step_days is fixed.
        # We precompute it once to reduce pandas slicing overhead inside _evaluate_theta.
        try:
            t2_end_pred = pd.to_datetime(state.t_current, utc=True) + pd.Timedelta(days=int(step_days))
        except Exception:
            t2_end_pred = pd.to_datetime(state.t_current) + pd.Timedelta(days=int(step_days))
        cutoff2_pred = t2_end_pred - pd.Timedelta(days=int(window_days))
        w1_tail_hint = w1.loc[w1["timestamp"] >= cutoff2_pred] if not w1.empty else w1

        # Plan: sample an arm
        chosen_arm = _thompson_select(rng, bandit)
        k, delta = chosen_arm.split(":")
        theta_proposed = _apply_action(theta_current, (k, float(delta)))

        # Analyze via Monte Carlo replicates (CRN per replicate)
        obj_base_list: List[float] = []
        obj_prop_list: List[float] = []
        reward_samples: List[float] = []
        m_base_acc: Dict[str, float] = {}
        m_prop_acc: Dict[str, float] = {}
        stop_reason = "max_reps"
        reps_used = 0

        # Store replicate-0 realized transitions so the environment update is
        # deterministic w.r.t. the master seed (avoid executing the last MC rep).
        df_b0 = st_b0 = df_p0 = st_p0 = None

        for rep in range(int(mc_reps)):
            # Use the same seed_master offset for both policies to couple randomness.
            st_rep = clone_stream_state(state)
            st_rep.seed_master = int(getattr(st_rep, "seed_master", cfg.project.seed)) + 100_000 * int(rep)

            # baseline
            m_b, o_b, df_b, st_b = _evaluate_theta(
                theta_before,
                state_base=clone_stream_state(st_rep),
                w1=w1,
                pre_t1=pre_t1,
                w1_tail_hint=w1_tail_hint,
            )
            # proposed
            m_p, o_p, df_p, st_p = _evaluate_theta(
                theta_proposed,
                state_base=clone_stream_state(st_rep),
                w1=w1,
                pre_t1=pre_t1,
                w1_tail_hint=w1_tail_hint,
            )

            o_b = float(o_b)
            o_p = float(o_p)
            obj_base_list.append(o_b)
            obj_prop_list.append(o_p)
            reward_samples.append(float(o_p - o_b))

            if rep == 0:
                m_base_acc = m_b
                m_prop_acc = m_p
                df_b0, st_b0 = df_b, st_b
                df_p0, st_p0 = df_p, st_p

            reps_used = rep + 1
            if use_sequential_mc and reps_used >= max(2, mc_min_reps):
                ci = _paired_mean_ci(reward_samples, alpha=mc_alpha)
                if ci["ci_lo"] > mc_margin:
                    stop_reason = "early_ci_positive"
                    break
                if ci["ci_hi"] < -mc_margin:
                    stop_reason = "early_ci_negative"
                    break

        obj_base = float(np.mean(obj_base_list)) if obj_base_list else float("-inf")
        obj_prop = float(np.mean(obj_prop_list)) if obj_prop_list else float("-inf")
        diff_stats = _paired_mean_ci(reward_samples, alpha=mc_alpha)
        reward = float(diff_stats["mean"])

        # Knowledge update (learn Δobjective over baseline)
        bandit[chosen_arm] = _bayes_update_normal_known_var(
            bandit[chosen_arm], reward=reward, noise_var=cfg.controller.bandit.reward_noise_var
        )

        accepted = False
        if bool(cfg.controller.accept_if_positive):
            accepted = bool(reward > mc_margin)
            if use_sequential_mc and reps_used >= max(2, mc_min_reps):
                if stop_reason == "early_ci_positive":
                    accepted = True
                elif stop_reason == "early_ci_negative":
                    accepted = False
        else:
            # greedy accept if it improves the objective vs baseline
            accepted = bool(obj_prop > obj_base)

        if accepted:
            theta_current = theta_proposed

        # Execute: reuse the *replicate-0* already-simulated step corresponding to the
        # accepted policy to avoid an extra TwinSynth call and keep the environment
        # transition deterministic w.r.t. the master seed.
        if accepted:
            df_step, state = (df_p0 if df_p0 is not None else df_p), (st_p0 if st_p0 is not None else st_p)
        else:
            df_step, state = (df_b0 if df_b0 is not None else df_b), (st_b0 if st_b0 is not None else st_b)
        _append_step(df_step)

        records.append(
            {
                "step": int(it),
                "t_current": str(state.t_current),
                "arm": chosen_arm,
                "accepted": bool(accepted),
                "objective_baseline": float(obj_base),
                "objective_proposed": float(obj_prop),
                "reward_delta": float(reward),
                "reward_ci_lo": float(diff_stats.get("ci_lo", float("nan"))),
                "reward_ci_hi": float(diff_stats.get("ci_hi", float("nan"))),
                "mc_reps_used": int(reps_used),
                "mc_stop_reason": str(stop_reason),
                "step_wallclock_s": float(time.perf_counter() - t_it0),
                **{f"theta_before_{kk}": float(vv) for kk, vv in theta_before.as_dict().items()},
                **{f"theta_current_{kk}": float(vv) for kk, vv in theta_current.as_dict().items()},
                **{f"theta_prop_{kk}": float(vv) for kk, vv in theta_proposed.as_dict().items()},
                **{f"metric_base_{mk}": float(mv) for mk, mv in (m_base_acc or {}).items()},
                **{f"metric_prop_{mk}": float(mv) for mk, mv in (m_prop_acc or {}).items()},
            }
        )

    df_rec = pd.DataFrame(records)
    it_path = out_dir / "stream_iterations.csv"
    df_rec.to_csv(it_path, index=False)

    best_path = out_dir / "best_theta.json"
    with open(best_path, "w", encoding="utf-8") as f:
        json.dump({"theta": theta_current.as_dict()}, f, ensure_ascii=False, indent=2)

    bandit_path = out_dir / "bandit_state.json"
    with open(bandit_path, "w", encoding="utf-8") as f:
        json.dump({k: {"mu": v.mu, "var": v.var, "n": v.n} for k, v in bandit.items()}, f, ensure_ascii=False, indent=2)

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "0.24.0",
                "mode": cfg.run.mode,
                "priors_target_json": cfg.twin.priors_target_json,
                "target_department_code": target_dc,
                "step_days": step_days,
                "window_days": window_days,
                "warmup_steps": warmup_steps,
                "n_decisions": int(n_decisions),
                "mc_replicates": int(mc_reps),
                "sensor": cfg.sensor.model_dump(),
                "objectives": cfg.objectives.model_dump(),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return {
        "stream_event_log_csv": str(log_path),
        "stream_iterations_csv": str(it_path),
        "best_theta_json": str(best_path),
        "bandit_state_json": str(bandit_path),
        "manifest_json": str(manifest_path),
    }




# -----------------------------
# Q1-grade evaluation harness (Fast-train / Rigorous-eval)
# -----------------------------
def _paired_ttest(diffs: List[float], *, mu0: float = 0.0) -> Dict[str, float]:
    """Paired t-test p-values against H0: mean == mu0.

    Returns both two-sided and one-sided (greater) p-values.
    """
    n = int(len(diffs))
    if n < 2:
        return {"n": float(n), "t": float("nan"), "p_two_sided": float("nan"), "p_greater": float("nan")}

    x = np.asarray(diffs, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 2:
        return {"n": float(n), "t": float("nan"), "p_two_sided": float("nan"), "p_greater": float("nan")}

    mean = float(np.mean(x))
    s = float(np.std(x, ddof=1))
    se = s / math.sqrt(n) if s > 0 else 0.0
    if se == 0.0:
        # Degenerate: all diffs equal.
        if mean > float(mu0):
            return {"n": float(n), "t": float("inf"), "p_two_sided": 0.0, "p_greater": 0.0}
        if mean < float(mu0):
            return {"n": float(n), "t": float("-inf"), "p_two_sided": 0.0, "p_greater": 1.0}
        return {"n": float(n), "t": 0.0, "p_two_sided": 1.0, "p_greater": 0.5}

    t = float((mean - float(mu0)) / se)
    if _student_t is not None:
        p_two = float(2.0 * (1.0 - _student_t.cdf(abs(t), df=n - 1)))
        p_gt = float(1.0 - _student_t.cdf(t, df=n - 1))
    else:  # pragma: no cover
        from statistics import NormalDist

        p_two = float(2.0 * (1.0 - NormalDist().cdf(abs(t))))
        p_gt = float(1.0 - NormalDist().cdf(t))

    return {"n": float(n), "t": float(t), "p_two_sided": p_two, "p_greater": p_gt}


def _load_arrivals_series_if_needed(cfg: RootCfg) -> Tuple[str, Optional[pd.Series]]:
    """Shared arrivals boundary-condition loader (batch + eval).

    Returns (arrivals_mode, arrivals_series).
    """
    arrivals_mode = str(getattr(cfg.twin, "arrivals_mode", "model") or "model").strip().lower()
    if arrivals_mode != "observed":
        return arrivals_mode, None

    csv_path = getattr(cfg.twin, "arrivals_series_csv", None)
    if not csv_path:
        raise ValueError("twin.arrivals_mode=observed requires twin.arrivals_series_csv")

    adf = pd.read_csv(csv_path)
    if "week_start" not in adf.columns:
        for cand in ["week", "week_start_utc", "date"]:
            if cand in adf.columns:
                adf = adf.rename(columns={cand: "week_start"})
                break

    if "arrivals" not in adf.columns:
        for cand in ["n_cases", "count"]:
            if cand in adf.columns:
                adf = adf.rename(columns={cand: "arrivals"})
                break

    if "week_start" not in adf.columns or "arrivals" not in adf.columns:
        raise ValueError("arrivals_series_csv must contain columns week_start and arrivals (or n_cases)")

    adf["week_start"] = pd.to_datetime(adf["week_start"], utc=True, errors="coerce")
    adf = adf.dropna(subset=["week_start"]).sort_values("week_start")
    s = pd.Series(adf["arrivals"].astype(float).values, index=adf["week_start"])
    return arrivals_mode, s


def run_rigorous_eval(cfg: RootCfg, *, theta_policy: ThetaCfg) -> Dict[str, str]:
    """Rigorous out-of-sample evaluation (Q1 harness).

    Paired design:
      - baseline: θ = cfg.controller.theta_init
      - policy:   θ = theta_policy (typically learned in stream_train)
      - common random numbers: same seed for baseline/policy simulations
      - effect statistic: objective_effect = objective( baseline_log, policy_log ) - objective( baseline_log, baseline_log )

    Reports mean/CI and p-values across seeds, optionally across multiple holdout starts.
    """

    rigor = getattr(cfg, "rigorous_eval", None)
    if rigor is None or not bool(getattr(rigor, "enable", True)):
        return {}

    if cfg.twin.mode != "import":
        raise RuntimeError("rigorous_eval requires twin.mode='import' (needs TwinSynth generator).")

    gen_fn = _try_import_generator()
    if gen_fn is None:
        raise RuntimeError(
            "rigorous_eval requires sri-twinsynth installed in the same environment "
            "(pip install -e path/to/sri-twinsynth-q1v21)."
        )

    out_dir = Path(cfg.project.out_dir).resolve()
    ev_dir = (out_dir / "rigorous_eval").resolve()
    ev_dir.mkdir(parents=True, exist_ok=True)

    priors = _load_priors(cfg.twin.priors_target_json)
    tdc_raw = (priors.get("meta") or {}).get("target_department_code", None)
    try:
        target_dc = int(str(tdc_raw))
    except Exception:
        target_dc = tdc_raw

    arrivals_mode, arrivals_series = _load_arrivals_series_if_needed(cfg)

    eval_mode = str(getattr(cfg.twin, "eval_mode", "cohort") or "cohort")
    warm_state_json = getattr(cfg.twin, "warm_state_json", None)

    # Holdout starts (temporal robustness)
    holdout_starts = list(getattr(rigor, "holdout_starts", []) or [])
    if not holdout_starts:
        holdout_starts = [str(cfg.twin.holdout_start)]

    # Seeds
    n_seeds = int(getattr(rigor, "n_seeds", 24) or 24)
    seed_start = int(getattr(rigor, "seed_start", 10_000) or 10_000)
    seed_stride = int(getattr(rigor, "seed_stride", 1) or 1)
    seeds = [int(seed_start + i * seed_stride) for i in range(n_seeds)]

    # Overrides (optional)
    horizon_days = int(getattr(rigor, "horizon_days", None) or cfg.twin.horizon_days)
    case_rate_scale = float(getattr(rigor, "case_rate_scale", None) or cfg.twin.case_rate_scale)

    rows: List[Dict[str, Any]] = []
    save_logs = bool(getattr(rigor, "save_event_logs", False))

    for hs in holdout_starts:
        t_start = pd.to_datetime(str(hs), utc=True)

        for seed in seeds:
            df_base = gen_fn(
                priors=priors,
                theta=cfg.controller.theta_init,
                seed=int(seed),
                t_start=t_start,
                horizon_days=horizon_days,
                case_rate_scale=case_rate_scale,
                target_department_code=target_dc,
                arrivals_mode=arrivals_mode,
                arrivals_series=arrivals_series,
                eval_mode=eval_mode,
                warm_state_json=warm_state_json,
            )
            df_pol = gen_fn(
                priors=priors,
                theta=theta_policy,
                seed=int(seed),
                t_start=t_start,
                horizon_days=horizon_days,
                case_rate_scale=case_rate_scale,
                target_department_code=target_dc,
                arrivals_mode=arrivals_mode,
                arrivals_series=arrivals_series,
                eval_mode=eval_mode,
                warm_state_json=warm_state_json,
            )

            # Optional logging (can be huge)
            if save_logs:
                try:
                    df_base.to_csv(ev_dir / f"event_log_baseline_seed{seed}_start{str(hs)[:10]}.csv", index=False)
                    df_pol.to_csv(ev_dir / f"event_log_policy_seed{seed}_start{str(hs)[:10]}.csv", index=False)
                except Exception:
                    pass

            met_null = phase2_compare(
                df_base,
                df_base,
                dim=int(cfg.sensor.dim),
                weights=cfg.sensor.weights,
                enable_novelty=cfg.sensor.enable_novelty,
                enable_structural=cfg.sensor.enable_structural,
                enable_smi=cfg.sensor.enable_smi,
                smi_mode=cfg.sensor.smi_mode,
            )
            met_pol = phase2_compare(
                df_base,
                df_pol,
                dim=int(cfg.sensor.dim),
                weights=cfg.sensor.weights,
                enable_novelty=cfg.sensor.enable_novelty,
                enable_structural=cfg.sensor.enable_structural,
                enable_smi=cfg.sensor.enable_smi,
                smi_mode=cfg.sensor.smi_mode,
            )

            obj_null = float(
                scalarize_objective(
                    met_null,
                    primary=cfg.objectives.primary,
                    secondary=cfg.objectives.secondary,
                    eps=float(cfg.objectives.eps),
                ).get("objective", float("nan"))
            )
            obj_pol = float(
                scalarize_objective(
                    met_pol,
                    primary=cfg.objectives.primary,
                    secondary=cfg.objectives.secondary,
                    eps=float(cfg.objectives.eps),
                ).get("objective", float("nan"))
            )
            obj_eff = float(obj_pol - obj_null)

            rec: Dict[str, Any] = {
                "holdout_start": str(hs),
                "seed": int(seed),
                "objective_null": float(obj_null),
                "objective_policy": float(obj_pol),
                "objective_effect": float(obj_eff),
            }

            # Metric effects for the metrics that matter to the thesis (primary + secondary)
            keys_of_interest = [str(cfg.objectives.primary)] + [str(k) for k in (cfg.objectives.secondary or [])]
            for mk in keys_of_interest:
                if mk in met_pol and mk in met_null:
                    rec[f"{mk}_null"] = float(met_null.get(mk))
                    rec[f"{mk}_policy"] = float(met_pol.get(mk))
                    rec[f"{mk}_effect"] = float(float(met_pol.get(mk)) - float(met_null.get(mk)))

            rows.append(rec)

    df = pd.DataFrame(rows)
    csv_path = ev_dir / "rigorous_eval.csv"
    df.to_csv(csv_path, index=False)

    # Summary statistics (overall + per holdout_start)
    alpha = float(getattr(rigor, "alpha", 0.05) or 0.05)
    margin = float(getattr(rigor, "margin", 0.0) or 0.0)

    def _summarize(sub: pd.DataFrame) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        diffs = [float(x) for x in sub.get("objective_effect", pd.Series([], dtype=float)).dropna().tolist()]
        out["objective_effect"] = {
            **_paired_mean_ci(diffs, alpha=alpha),
            **_paired_ttest(diffs, mu0=float(margin)),
            "margin": float(margin),
            "positive_rate": float(np.mean([1.0 if d > margin else 0.0 for d in diffs])) if diffs else float("nan"),
        }
        # Primary + secondary effects if present
        keys_of_interest = [str(cfg.objectives.primary)] + [str(k) for k in (cfg.objectives.secondary or [])]
        for mk in keys_of_interest:
            col = f"{mk}_effect"
            if col in sub.columns:
                dd = [float(x) for x in sub[col].dropna().tolist()]
                out[col] = {**_paired_mean_ci(dd, alpha=alpha), **_paired_ttest(dd, mu0=0.0)}
        return out

    by_start: Dict[str, Any] = {}
    for hs, sub in df.groupby("holdout_start"):
        by_start[str(hs)] = _summarize(sub)

    summary = {
        "overall": _summarize(df),
        "by_holdout_start": by_start,
    }

    report = {
        "meta": {
            "controller_version": "0.24.0",
            "protocol": "paired CRN (baseline vs policy) with null-offset subtraction",
            "n_rows": int(len(df)),
            "n_seeds": int(n_seeds),
            "holdout_starts": holdout_starts,
            "horizon_days": int(horizon_days),
            "case_rate_scale": float(case_rate_scale),
            "arrivals_mode": arrivals_mode,
        },
        "theta_baseline": cfg.controller.theta_init.as_dict(),
        "theta_policy": theta_policy.as_dict(),
        "objectives": cfg.objectives.model_dump(),
        "sensor": cfg.sensor.model_dump(),
        "rigorous_eval": cfg.rigorous_eval.model_dump() if hasattr(cfg, "rigorous_eval") else {},
        "summary": summary,
    }

    report_path = ev_dir / "rigorous_eval_report.json"
    _write_json(report_path, report)

    return {"rigorous_eval_csv": str(csv_path), "rigorous_eval_report_json": str(report_path)}


def run_mape_k_train_eval(cfg: RootCfg) -> Dict[str, str]:
    """Recommended pipeline: Fast-train (streaming) / Rigorous-eval (batch)."""

    # Train stage (stream_train)
    cfg_train = cfg.model_copy(deep=True)
    cfg_train.run.mode = "stream_train"
    train_out = run_mape_k_stream(cfg_train)

    # Load learned θ (best_theta.json)
    best_path = Path(train_out["best_theta_json"]).expanduser().resolve()
    with open(best_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if "theta" not in obj:
        raise ValueError(f"best_theta.json missing key 'theta': {best_path}")
    theta_policy = ThetaCfg.model_validate(obj["theta"])

    # Eval stage
    eval_out = run_rigorous_eval(cfg, theta_policy=theta_policy)

    # Pipeline manifest
    out_dir = Path(cfg.project.out_dir).resolve()
    manifest = {
        "version": "0.24.0",
        "mode": "train_eval",
        "train": train_out,
        "eval": eval_out,
        "theta_policy": theta_policy.as_dict(),
    }
    train_eval_manifest = out_dir / "train_eval_manifest.json"
    _write_json(train_eval_manifest, manifest)

    out = dict(train_out)
    out.update(eval_out)
    out["train_eval_manifest_json"] = str(train_eval_manifest)
    return out


def run_mape_k(cfg: RootCfg) -> Dict[str, str]:
    """Dispatch between batch and streaming modes."""

    # event_time operational twins require warm-start continuation generation.
    # That path is implemented in the *batch* simulator (generate_operational_df).
    # Streaming mode remains cohort-only in v13.
    if str(getattr(cfg.twin, "eval_mode", "cohort") or "cohort").strip().lower() == "event_time":
        mode0 = str(getattr(cfg.run, "mode", "batch"))
        if mode0 in {"stream_eval", "stream_train", "train_eval"}:
            raise ValueError("twin.eval_mode='event_time' is supported only in batch mode (run.mode='batch').")

    mode = str(getattr(cfg.run, "mode", "batch")).strip()
    if mode == "train_eval":
        return run_mape_k_train_eval(cfg)
    if mode in {"stream_eval", "stream_train"}:
        return run_mape_k_stream(cfg)
    return run_mape_k_batch(cfg)
