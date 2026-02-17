# SRI‑AutoGov (MAPE‑K + Thompson Sampling) — v0.24.0

Control autonomico para un **Sistema Regional de Innovacion (SRI)** con ciclo **MAPE‑K** (IBM 2001) y sensor matematico **BPIC‑AF Phase‑2**.

Este proyecto **no genera datos**: consume los logs sinteticos producidos por **SRI‑TwinSynth** (event log case-centric compatible) y usa el sensor **BPIC‑AF Phase‑2** como observador externo para aprender una politica.

Desde v0.22.0 soporta dos modos de ejecucion:

- **batch**: optimizacion contra-factual sobre un horizonte fijo (como en v4)
- **stream_eval / stream_train**: ciclo continuo por ventanas (streaming) para experimentacion/autonomia.

### Novedades v0.24.0 (controlador)

- **Fast‑train / Rigorous‑eval (recomendado)**: pipeline reproducible para entrenar rapido en streaming y evaluar rigurosamente out‑of‑sample (seeds + múltiples `holdout_start`) sin "hardcode".
- **Validación estricta de YAML (profunda)**: error por llaves duplicadas y por llaves desconocidas; validación cruzada de archivos (priors, arrivals, warm_state).
- **Fix científico**: `objectives.eps` ahora se aplica también en modo batch (antes se ignoraba).
- **Fix funcional**: módulo `identifiability` corregido (θ0 correcto + scalarización consistente) para diagnósticos de rango/condicionamiento.

### Novedades v0.23.0 (controlador)

- **Audit bundle Q1 (opcional)**: snapshot de configuracion, fingerprint del entorno, copia canónica de trazas, y lectura (con gate) del `validation_report.json` del gemelo.
- **Semántica correcta del "mundo" simulado**: en MC secuencial la transición del entorno se ejecuta siempre con el **replicate‑0** (semilla maestra), no con el último replicate.

### Novedades v0.22.0 (controlador)

- **Complejidad O(T)** en streaming: el log en memoria se mantiene como ventana rodante (no crece sin cota), evitando el costo O(T^2) por `concat`/slicing sobre historiales completos.
- **Cache del baseline (t1)**: precomputo de probabilidades de variantes y embeddings del sensor para la ventana base, reutilizado en comparaciones contrafactuales.
- **MC secuencial (opcional)**: detencion temprana por IC de diferencias pareadas (paired differences), con trazabilidad (`reward_ci_*`, `mc_stop_reason`).

## Arquitectura (alineada con MAPE‑K)

- **Monitor**: solicita al gemelo (TwinSynth) un estado del sistema bajo politica `theta`.
- **Analyze**: ejecuta BPIC‑AF Phase‑2 sobre el log y obtiene metricas de complejidad/antifragilidad (p.ej. `phi`, `C`, `Sglobal`, `delta_xi`).
- **Plan**: propone una perturbacion pequena `Δtheta`.
- **Execute**: genera un nuevo log con `theta+Δtheta` y re-evalua.
- **Knowledge**: actualiza creencias mediante **Thompson Sampling** (bandit) para preferir politicas con mejor recompensa.

## Quickstart

### 1) Crear y activar venv

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
```

### 2) Instalar dependencias

```bash
pip install -e .
```

### 3) Instalar BPIC‑AF (modulo externo, no vendorizado)

```bash
pip install -e ../bpic-af-v91
```

### 4) Asegurar que TwinSynth (v21) esta instalado en el mismo venv

```bash
pip install -e ../sri-twinsynth-q1v21
```

### 5) Ejecutar AutoGov

```bash
sri-autogov run --config configs/autogov.yaml
```

Salidas:

- `best_theta.json`: politica encontrada
- `iterations.csv` o `stream_iterations.csv`: historial por iteracion/paso (theta, recompensa, metricas)

Para cambiar modo:

- en `configs/autogov.yaml` cambiar `run.mode` a `batch`, `stream_eval`, `stream_train` o `train_eval`.

Para evaluación rigurosa sin re-entrenar:

```bash
sri-autogov rigorous-eval --config configs/autogov_fast_train_rigorous_eval.yaml
```

## No circularidad / no tautologia

- TwinSynth calibra y genera sin importar BPIC‑AF.
- AutoGov importa BPIC‑AF como sensor externo.
- La validacion de TwinSynth incluye placebo/ablations y escaneo estatico de leakage.

