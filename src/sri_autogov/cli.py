from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer
from rich import print

from .config import ThetaCfg, load_config
from .control.controller import _load_priors, run_mape_k, run_rigorous_eval
from .control.identifiability import run_identifiability

app = typer.Typer(add_completion=False, help="SRI-AutoGov: MAPE-K autonomous governance over an SRI digital twin.")


@app.command("run")
def run_cmd(config: str = typer.Option(..., "--config", "-c", help="YAML config path")):
    """Run AutoGov according to run.mode in the YAML."""
    cfg = load_config(config, deep=True)
    print("[bold]Running SRI-AutoGov[/bold]")
    out = run_mape_k(cfg)
    for k, v in out.items():
        print(f"  {k}: {v}")


@app.command("doctor")
def doctor_cmd(
    config: str = typer.Option(..., "--config", "-c", help="YAML config path"),
    deep: bool = typer.Option(True, "--deep/--no-deep", help="Deep file/schema validation (recommended)."),
):
    """Config + dependency sanity check (no simulation)."""
    cfg = load_config(config, deep=deep)

    out_dir = Path(cfg.project.out_dir).expanduser().resolve()

    print("[bold]SRI-AutoGov doctor (v0.24.0)[/bold]")
    print(f"out_dir: {out_dir}")
    print(f"run.mode: {cfg.run.mode} | twin.eval_mode: {cfg.twin.eval_mode}")
    print(f"twin.mode: {cfg.twin.mode} | arrivals_mode: {cfg.twin.arrivals_mode}")
    print(f"priors_target_json: {cfg.twin.priors_target_json}")
    if cfg.twin.arrivals_series_csv:
        print(f"arrivals_series_csv: {cfg.twin.arrivals_series_csv}")
    if cfg.twin.warm_state_json:
        print(f"warm_state_json: {cfg.twin.warm_state_json}")
    if cfg.audit.enable:
        print(f"audit.enable: {cfg.audit.enable} | twin_gate: {cfg.audit.twin_gate}")

    missing = []

    # Dependency: BPIC-AF (sensor)
    try:
        from bpic_af.phase2.metrics import compute_phase2_metrics_v20  # noqa: F401
    except Exception as e:
        missing.append(("python_import:bpic_af", repr(e)))

    # Dependency: sri-twinsynth (generator) when twin.mode=import
    if cfg.twin.mode == "import":
        try:
            from sri_synth.generate.generator import generate_operational_df  # noqa: F401
            from sri_synth.generate.streaming import init_stream_state  # noqa: F401
        except Exception as e:
            missing.append(("python_import:sri_synth", repr(e)))

    # Soft warning: warmup coverage
    if int(cfg.streaming.warmup_steps) * int(cfg.streaming.step_days) < int(cfg.streaming.window_days):
        print(
            "[yellow]⚠ warmup_steps*step_days < window_days — the first decision windows will be partial. "
            "For Q1, prefer warmup_steps*step_days >= window_days.[/yellow]"
        )

    if missing:
        print("[red]Missing requirements:[/red]")
        for k, v in missing:
            print(f" - {k}: {v}")
        raise RuntimeError("AutoGov is not runnable on this machine (missing deps).")

    print("[green]✔ doctor OK[/green]")


@app.command("identifiability")
def identifiability_cmd(
    config: str = typer.Option(..., "--config", "-c", help="YAML config path"),
    out_json: str = typer.Option("", help="Optional output path for identifiability report JSON"),
):
    """Run local Jacobian-based identifiability diagnostics around θ0 (theta_init)."""

    cfg = load_config(config, deep=True)
    priors = _load_priors(cfg.twin.priors_target_json)

    # Target department code
    tdc_raw = (priors.get("meta") or {}).get("target_department_code", None)
    try:
        target_dc = int(str(tdc_raw))
    except Exception:
        target_dc = None

    arrivals_series = None
    if str(cfg.twin.arrivals_mode).strip().lower() == "observed":
        if not cfg.twin.arrivals_series_csv:
            raise ValueError("arrivals_mode=observed requires twin.arrivals_series_csv")
        df_arr = pd.read_csv(cfg.twin.arrivals_series_csv)
        if "week_start" not in df_arr.columns:
            raise ValueError("arrivals_series_csv must contain column: week_start")
        if "n_cases" in df_arr.columns:
            val_col = "n_cases"
        elif "arrivals" in df_arr.columns:
            val_col = "arrivals"
        else:
            raise ValueError("arrivals_series_csv must contain column: n_cases or arrivals")
        df_arr["week_start"] = pd.to_datetime(df_arr["week_start"], utc=True, errors="coerce")
        df_arr = df_arr.dropna(subset=["week_start"])
        arrivals_series = df_arr.set_index("week_start")[val_col].astype(float)

    t_start = pd.to_datetime(cfg.twin.holdout_start, utc=True)
    seed = int(getattr(cfg.project, "seed", 1337) or 1337)

    report = run_identifiability(
        cfg=cfg,
        priors=priors,
        arrivals_series=arrivals_series,
        t_start=t_start,
        target_department_code=target_dc,
        seed=seed,
    )

    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[green]Wrote identifiability report:[/green] {out_json}")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))


@app.command("rigorous-eval")
def rigorous_eval_cmd(
    config: str = typer.Option(..., "--config", "-c", help="YAML config path"),
    best_theta_json: str = typer.Option(
        "", help="Optional override path to best_theta.json (defaults to <out_dir>/best_theta.json)"
    ),
):
    """Run Q1-grade out-of-sample evaluation (without retraining)."""

    cfg = load_config(config, deep=True)
    out_dir = Path(cfg.project.out_dir).expanduser().resolve()
    p = Path(best_theta_json).expanduser().resolve() if best_theta_json else (out_dir / "best_theta.json")

    if not p.exists():
        raise FileNotFoundError(f"best_theta.json not found: {p}")

    with open(p, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if "theta" not in obj:
        raise ValueError("best_theta.json must contain a top-level key: 'theta'")
    theta = ThetaCfg.model_validate(obj["theta"])

    out = run_rigorous_eval(cfg, theta_policy=theta)
    for k, v in out.items():
        print(f"  {k}: {v}")


@app.command("version")
def version_cmd():
    """Print the package version."""
    try:
        from importlib.metadata import version
        print(version("sri-autogov"))
    except Exception:
        print("0.24.0")


if __name__ == "__main__":
    app()
