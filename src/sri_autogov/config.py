from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# -----------------------------
# YAML loading (strict)
# -----------------------------
class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML loader that fails on duplicate keys (deep)."""


def _construct_mapping(loader: yaml.SafeLoader, node: yaml.nodes.MappingNode, deep: bool = False):
    mapping: Dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate key in YAML mapping: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(  # type: ignore[arg-type]
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,
)


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        d = yaml.load(f, Loader=_UniqueKeyLoader)  # noqa: S506
    return d or {}


def _expand_path_str(s: str) -> str:
    """Expand env vars + user home in a path string (Unix + Windows styles)."""
    return os.path.expanduser(os.path.expandvars(str(s)))


_WIN_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")
_UNC_RE = re.compile(r"^[\\/]{2}[^\\/]+")


def _is_absolute_like(s: str) -> bool:
    """Return True if *s* looks like an absolute path (POSIX or Windows).

    On POSIX, pathlib does not consider ``C:\\...`` absolute; we handle this explicitly to
    avoid incorrectly resolving Windows paths relative to the YAML file.
    """
    ss = str(s)
    try:
        if Path(ss).is_absolute():
            return True
    except Exception:
        pass
    if _WIN_ABS_RE.match(ss):
        return True
    if _UNC_RE.match(ss):
        return True
    if ss.startswith("//"):
        return True
    return False


def _resolve_path(base_dir: Path, s: str) -> str:
    ss = _expand_path_str(str(s))
    if _is_absolute_like(ss):
        # Only call Path(...).resolve() when pathlib recognizes it as absolute on this OS.
        try:
            p = Path(ss)
            if p.is_absolute():
                return str(p.expanduser().resolve())
        except Exception:
            pass
        return ss
    return str((base_dir / Path(ss)).expanduser().resolve())


# -----------------------------
# Pydantic config models (strict keys)
# -----------------------------
class StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectCfg(StrictBaseModel):
    seed: int = 7
    out_dir: str = "out_sri_autogov_q1v24"


class RunCfg(StrictBaseModel):
    """Execution mode for AutoGov.

    - batch: counterfactual optimization over a fixed horizon
    - stream_eval: one-step streaming evaluation (warmup -> decision -> report)
    - stream_train: multi-step streaming training (warmup -> N decisions)
    - train_eval: Fast-train / Rigorous-eval pipeline (recommended for Q1)
    """

    mode: str = Field(default="batch", description="batch|stream_eval|stream_train|train_eval")

    @field_validator("mode")
    @classmethod
    def _check_mode(cls, v: str) -> str:
        vv = str(v).strip()
        allowed = {"batch", "stream_eval", "stream_train", "train_eval"}
        if vv not in allowed:
            raise ValueError(f"run.mode must be one of {sorted(allowed)} (got {vv!r})")
        return vv


class ThetaCfg(StrictBaseModel):
    theta_invest_cti: float = 0.55
    theta_procurement: float = 0.45
    theta_training: float = 0.50
    theta_articulation: float = 0.50
    theta_pi: float = 0.40
    theta_balance_uig: float = 0.50

    @field_validator("*")
    @classmethod
    def _check01(cls, v: float) -> float:
        x = float(v)
        if x < 0.0 or x > 1.0:
            raise ValueError(f"theta parameters must be in [0,1] (got {x})")
        return x

    def as_dict(self) -> Dict[str, float]:
        return self.model_dump()


class TwinCfg(StrictBaseModel):
    """Digital-twin interface: either import the generator or read a pre-generated log."""
    mode: str = Field(default="import", description="import|files")
    priors_target_json: str
    holdout_start: str = "2023-01-01"
    horizon_days: int = 365
    case_rate_scale: float = 1.0

    # v11: arrival boundary condition (optional)
    arrivals_mode: str = Field(default="model", description="model|observed")
    arrivals_series_csv: Optional[str] = None

    # v13: cohort vs event-time operational twin
    eval_mode: str = Field(
        default="cohort",
        description="cohort|event_time (event_time requires warm-start state for ongoing traces)",
    )
    warm_state_json: Optional[str] = None

    # mode=files
    event_log_csv: Optional[str] = None

    @field_validator("mode")
    @classmethod
    def _check_mode(cls, v: str) -> str:
        vv = str(v).strip().lower()
        if vv not in {"import", "files"}:
            raise ValueError("twin.mode must be 'import' or 'files'")
        return vv

    @field_validator("arrivals_mode")
    @classmethod
    def _check_arrivals(cls, v: str) -> str:
        vv = str(v).strip().lower()
        if vv not in {"model", "observed"}:
            raise ValueError("twin.arrivals_mode must be 'model' or 'observed'")
        return vv

    @field_validator("eval_mode")
    @classmethod
    def _check_eval_mode(cls, v: str) -> str:
        vv = str(v).strip().lower()
        if vv not in {"cohort", "event_time"}:
            raise ValueError("twin.eval_mode must be 'cohort' or 'event_time'")
        return vv


class SensorCfg(StrictBaseModel):
    """BPIC-AF Phase-2 sensor configuration."""
    dim: int = 32
    weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "w_freq": 0.25,
            "w_sem": 0.25,
            "w_struct": 0.25,
            "w_coupling": 0.25,
            "alpha_svar": 0.5,
            "beta_smi": 0.5,
        }
    )
    enable_novelty: bool = True
    enable_structural: bool = True
    enable_smi: bool = True
    smi_mode: str = "resources"

    @field_validator("dim")
    @classmethod
    def _check_dim(cls, v: int) -> int:
        vv = int(v)
        if vv <= 0:
            raise ValueError("sensor.dim must be > 0")
        if vv % 2 != 0:
            raise ValueError("sensor.dim must be even (Phase2 embeddings dimension)")
        return vv

    @field_validator("weights")
    @classmethod
    def _check_weights(cls, v: Dict[str, Any]) -> Dict[str, float]:
        req = ["w_freq", "w_sem", "w_struct", "w_coupling", "alpha_svar", "beta_smi"]
        if v is None:
            raise ValueError("sensor.weights cannot be null")
        out: Dict[str, float] = {}
        for k in req:
            if k not in v:
                raise ValueError(f"sensor.weights missing required key: {k}")
            out[k] = float(v[k])
            if not (0.0 <= out[k] <= 1.0):
                raise ValueError(f"sensor.weights[{k}] must be in [0,1] (got {out[k]})")

        s = out["w_freq"] + out["w_sem"] + out["w_struct"] + out["w_coupling"]
        if abs(s - 1.0) > 1e-3:
            raise ValueError(
                f"sensor.weights must satisfy w_freq+w_sem+w_struct+w_coupling≈1 (got {s})"
            )
        return out


class BanditCfg(StrictBaseModel):
    """Gaussian Thompson Sampling for discrete Δθ actions."""
    prior_mean: float = 0.0
    prior_var: float = 1.0
    reward_noise_var: float = 0.25

    @field_validator("prior_var", "reward_noise_var")
    @classmethod
    def _check_pos(cls, v: float) -> float:
        x = float(v)
        if x <= 0.0:
            raise ValueError("bandit variances must be > 0")
        return x


class ControllerCfg(StrictBaseModel):
    iterations: int = 50
    step_size: float = 0.05
    identifiability_delta: float = 0.05
    accept_if_positive: bool = True

    # v18: Monte Carlo replicates per iteration (batch mode).
    mc_replicates: int = 10

    # v18: optional more conservative acceptance: require CI lower bound > 0.
    accept_if_ci_positive: bool = False
    ci_alpha: float = 0.05

    theta_init: ThetaCfg = Field(default_factory=ThetaCfg)
    bandit: BanditCfg = Field(default_factory=BanditCfg)

    @field_validator("iterations", "mc_replicates")
    @classmethod
    def _check_int_pos(cls, v: int) -> int:
        vv = int(v)
        if vv <= 0:
            raise ValueError("controller.iterations and controller.mc_replicates must be > 0")
        return vv

    @field_validator("step_size", "identifiability_delta")
    @classmethod
    def _check_step(cls, v: float) -> float:
        x = float(v)
        if x <= 0.0:
            raise ValueError("controller.step_size and controller.identifiability_delta must be > 0")
        if x > 0.25:
            raise ValueError("controller.step_size too large (>0.25) — would break local-search assumptions")
        return x

    @field_validator("ci_alpha")
    @classmethod
    def _check_alpha(cls, v: float) -> float:
        a = float(v)
        if not (0.0 < a < 1.0):
            raise ValueError("controller.ci_alpha must be in (0,1)")
        return a


class StreamingCfg(StrictBaseModel):
    """Parameters for incremental, continuous (streaming) control loops."""

    # Simulation cadence
    step_days: int = 30
    # Window size for phase2 metrics (rolling comparison)
    window_days: int = 90
    # Warmup to avoid empty windows
    warmup_steps: int = 3
    # Training horizon
    max_steps: int = 50
    # Monte Carlo replicates per decision (reduces noise, increases cost)
    mc_replicates: int = 2

    # v22 performance + rigor knobs
    cache_t1: bool = True
    # Sequential paired-diff stopping (CI-based). When mc_replicates <= 1 this
    # has no effect.
    use_sequential_mc: bool = True
    mc_min_replicates: int = 2
    mc_alpha: float = 0.05
    # Optional practical margin (δ) for "meaningful" improvement.
    mc_margin: float = 0.0

    @field_validator("step_days", "window_days", "warmup_steps", "max_steps", "mc_replicates", "mc_min_replicates")
    @classmethod
    def _check_pos_int(cls, v: int) -> int:
        vv = int(v)
        if vv <= 0:
            raise ValueError("streaming numeric parameters must be > 0")
        return vv

    @field_validator("mc_alpha")
    @classmethod
    def _check_mc_alpha(cls, v: float) -> float:
        a = float(v)
        if not (0.0 < a < 1.0):
            raise ValueError("streaming.mc_alpha must be in (0,1)")
        return a

    @model_validator(mode="after")
    def _check_consistency(self) -> "StreamingCfg":
        if self.window_days < self.step_days:
            raise ValueError("streaming.window_days must be >= streaming.step_days")
        if self.use_sequential_mc:
            if self.mc_replicates < self.mc_min_replicates:
                raise ValueError(
                    "streaming.use_sequential_mc=true requires streaming.mc_replicates >= streaming.mc_min_replicates"
                )
            if self.mc_min_replicates < 2:
                raise ValueError("streaming.mc_min_replicates must be >= 2 when use_sequential_mc=true")
        return self


class ObjectivesCfg(StrictBaseModel):
    primary: str = "phi"
    secondary: List[str] = Field(default_factory=lambda: ["Sglobal_2", "C_2", "delta_xi"])
    # Scalarization weight for the secondary terms.
    eps: float = 0.1

    @field_validator("eps")
    @classmethod
    def _check_eps(cls, v: float) -> float:
        x = float(v)
        if x < 0.0:
            raise ValueError("objectives.eps must be >= 0")
        if x > 1.0:
            raise ValueError("objectives.eps unusually large (>1). Use small eps for lexicographic scalarization.")
        return x


class AuditCfg(StrictBaseModel):
    """Audit/trace configuration for Q1-grade reproducibility."""

    enable: bool = True
    dir_name: str = "audit"

    # What to persist
    save_resolved_config: bool = True
    save_environment: bool = True
    save_trace_csv: bool = True

    # Optional: explicit path to the TwinSynth validation report.
    # If null, the controller will try to discover it next to priors_target_json.
    twin_validation_report_json: Optional[str] = None

    # Quality gate policy for the digital-twin certificate.
    # - "off": do not read/validate
    # - "warn": log the status and continue
    # - "fail": abort if the twin is not PASS
    twin_gate: str = "warn"

    @field_validator("twin_gate")
    @classmethod
    def _check_gate(cls, v: str) -> str:
        vv = str(v).strip().lower()
        if vv not in {"off", "warn", "fail"}:
            raise ValueError("audit.twin_gate must be one of: off|warn|fail")
        return vv


class RigorEvalCfg(StrictBaseModel):
    """Out-of-sample, Q1-grade evaluation harness.

    Designed for the recommended pipeline: Fast-train (streaming) + Rigorous-eval (batch).
    """

    enable: bool = True

    # Evaluation protocol
    n_seeds: int = 24
    seed_start: int = 10_000
    seed_stride: int = 1

    # Statistical reporting
    alpha: float = 0.05
    margin: float = 0.0  # practical significance threshold for objective

    # Robustness: multiple holdout starts (temporal stress test).
    holdout_starts: List[str] = Field(default_factory=list)

    # Optional overrides (if null, uses twin.* values)
    horizon_days: Optional[int] = None
    case_rate_scale: Optional[float] = None

    # Save per-seed evaluation logs (can be huge; keep off for Q1 unless required)
    save_event_logs: bool = False

    @field_validator("n_seeds", "seed_stride")
    @classmethod
    def _check_pos_int(cls, v: int) -> int:
        vv = int(v)
        if vv <= 0:
            raise ValueError("rigorous_eval.n_seeds and seed_stride must be > 0")
        return vv

    @field_validator("alpha")
    @classmethod
    def _check_alpha(cls, v: float) -> float:
        a = float(v)
        if not (0.0 < a < 1.0):
            raise ValueError("rigorous_eval.alpha must be in (0,1)")
        return a


class RootCfg(StrictBaseModel):
    run: RunCfg = Field(default_factory=RunCfg)
    project: ProjectCfg = Field(default_factory=ProjectCfg)
    twin: TwinCfg
    sensor: SensorCfg = Field(default_factory=SensorCfg)
    controller: ControllerCfg = Field(default_factory=ControllerCfg)
    objectives: ObjectivesCfg = Field(default_factory=ObjectivesCfg)
    streaming: StreamingCfg = Field(default_factory=StreamingCfg)
    audit: AuditCfg = Field(default_factory=AuditCfg)
    rigorous_eval: RigorEvalCfg = Field(default_factory=RigorEvalCfg)

    @model_validator(mode="after")
    def _check_cross(self) -> "RootCfg":
        mode = str(self.run.mode)

        if mode in {"stream_eval", "stream_train", "train_eval"} and self.twin.mode != "import":
            raise ValueError(f"run.mode={mode!r} requires twin.mode='import' (streaming needs TwinSynth API).")

        if self.twin.arrivals_mode == "observed" and not self.twin.arrivals_series_csv:
            raise ValueError("twin.arrivals_mode='observed' requires twin.arrivals_series_csv")

        if self.twin.eval_mode == "event_time" and not self.twin.warm_state_json:
            raise ValueError("twin.eval_mode='event_time' requires twin.warm_state_json (warm_start_traces.json)")

        # Soft-but-important: ensure warmup covers the full rolling window.
        # For Q1 we keep this as a hard constraint only in evaluation pipeline.
        if mode == "train_eval":
            if int(self.streaming.warmup_steps) * int(self.streaming.step_days) < int(self.streaming.window_days):
                raise ValueError(
                    "For run.mode='train_eval' (Q1 pipeline), require warmup_steps*step_days >= window_days "
                    "to avoid partial windows during training."
                )

        return self


# -----------------------------
# Deep validation (files + schemas)
# -----------------------------
def _discover_validation_report(priors_path: Path) -> Optional[Path]:
    """Best-effort discovery of TwinSynth validation_report.json next to priors."""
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

    # Shallow recursive search (depth<=2)
    root = priors_path.parent.parent if priors_path.parent.parent.exists() else priors_path.parent
    try:
        for p in root.rglob("validation_report.json"):
            if len(p.relative_to(root).parts) <= 3 and p.is_file():
                return p
    except Exception:
        pass

    return None


def deep_validate_config(cfg: RootCfg, *, cfg_path: Path) -> None:
    """Fail-fast validation for Q1-grade runs.

    This checks:
      - required files exist
      - priors JSON is readable and has minimal expected schema
      - arrivals CSV schema is compatible when arrivals_mode=observed
      - optional TwinSynth validation certificate gate (audit.twin_gate)
    """
    base_dir = cfg_path.parent.resolve()

    # --- priors
    priors_p = Path(str(cfg.twin.priors_target_json)).expanduser()
    if not priors_p.exists():
        raise FileNotFoundError(
            f"twin.priors_target_json not found: {priors_p}\n"
            "Expected: <twinsynth_out>/priors/priors_target_XX.json"
        )
    try:
        with open(priors_p, "r", encoding="utf-8") as f:
            priors = json.load(f)
    except Exception as e:
        raise ValueError(f"Could not parse priors_target_json as JSON: {priors_p} ({e})") from e

    meta = priors.get("meta") if isinstance(priors, dict) else None
    if not isinstance(meta, dict) or "target_department_code" not in meta:
        raise ValueError(
            f"priors_target_json missing meta.target_department_code: {priors_p}\n"
            "This file must be generated by TwinSynth."
        )

    # --- arrivals (observed boundary condition)
    if str(cfg.twin.arrivals_mode).lower() == "observed":
        if not cfg.twin.arrivals_series_csv:
            raise ValueError("arrivals_mode=observed requires twin.arrivals_series_csv")
        arr_p = Path(str(cfg.twin.arrivals_series_csv)).expanduser()
        if not arr_p.exists():
            raise FileNotFoundError(
                f"twin.arrivals_series_csv not found: {arr_p}\n"
                "Expected: <twinsynth_out>/synthetic/arrivals_observed.csv"
            )
        # schema check (lightweight)
        try:
            import pandas as _pd  # local import

            df = _pd.read_csv(arr_p, nrows=25)
        except Exception as e:
            raise ValueError(f"Could not read arrivals_series_csv: {arr_p} ({e})") from e

        cols = set([str(c) for c in df.columns])
        ok = ({"week_start", "n_cases"} <= cols) or ({"week_start", "arrivals"} <= cols)
        if not ok:
            raise ValueError(
                "arrivals_series_csv must contain columns: "
                "(week_start,n_cases) or (week_start,arrivals). "
                f"Got columns: {sorted(cols)}"
            )

    # --- audit gate: TwinSynth validation certificate
    gate = str(getattr(cfg.audit, "twin_gate", "warn") or "warn").strip().lower()
    if gate != "off":
        vr = getattr(cfg.audit, "twin_validation_report_json", None)
        if vr:
            vr_p = Path(str(vr)).expanduser()
        else:
            vr_p = _discover_validation_report(priors_p) or Path("")
        if not vr_p or not str(vr_p):
            if gate == "fail":
                raise FileNotFoundError(
                    "audit.twin_gate='fail' but no validation_report.json was found. "
                    "Provide audit.twin_validation_report_json explicitly, or place the report next to priors_target_json."
                )
        else:
            if not vr_p.exists():
                if gate == "fail":
                    raise FileNotFoundError(f"TwinSynth validation_report.json not found: {vr_p}")
            else:
                try:
                    with open(vr_p, "r", encoding="utf-8") as f:
                        rep = json.load(f)
                    status = (
                        str(
                            (rep.get("decision", {}) or {}).get("digital_twin_status")
                            or rep.get("digital_twin_status")
                            or "UNKNOWN"
                        )
                        .strip()
                        .upper()
                    )
                    if gate == "fail" and status not in {"PASS", "OK"}:
                        raise RuntimeError(
                            f"Digital twin validation gate FAILED (status={status}). "
                            f"See: {vr_p}"
                        )
                except Exception as e:
                    if gate == "fail":
                        raise
                    # warn-only: tolerate but keep fail-fast clean.
                    _ = e  # no-op


# -----------------------------
# Config loader
# -----------------------------
def load_config(path: str | Path, *, deep: bool = True) -> RootCfg:
    p = Path(path).expanduser().resolve()
    d = load_yaml(p)

    # Resolve relative paths (expand env vars too)
    if not isinstance(d, dict):
        raise ValueError("Config YAML must define a mapping at top-level.")

    twin = d.get("twin", {}) if isinstance(d.get("twin", {}), dict) else {}
    audit = d.get("audit", {}) if isinstance(d.get("audit", {}), dict) else {}

    base_dir = p.parent

    if "priors_target_json" in twin:
        twin["priors_target_json"] = _resolve_path(base_dir, str(twin["priors_target_json"]))
    if "event_log_csv" in twin and twin.get("event_log_csv"):
        twin["event_log_csv"] = _resolve_path(base_dir, str(twin["event_log_csv"]))
    if "arrivals_series_csv" in twin and twin.get("arrivals_series_csv"):
        twin["arrivals_series_csv"] = _resolve_path(base_dir, str(twin["arrivals_series_csv"]))
    if "warm_state_json" in twin and twin.get("warm_state_json"):
        twin["warm_state_json"] = _resolve_path(base_dir, str(twin["warm_state_json"]))

    if "twin_validation_report_json" in audit and audit.get("twin_validation_report_json"):
        audit["twin_validation_report_json"] = _resolve_path(base_dir, str(audit["twin_validation_report_json"]))

    d["twin"] = twin
    d["audit"] = audit

    cfg = RootCfg.model_validate(d)

    if deep:
        deep_validate_config(cfg, cfg_path=p)

    return cfg
