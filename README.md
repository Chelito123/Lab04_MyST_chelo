# Laboratorio 04: agente de RL semi-Markov para BTCUSDT

Microestructuras y Sistemas de Trading (ITESO). Entorno Gymnasium semi-Markov para BTCUSDT horario (2017-08-17 a 2026-04-26),
entrenado con Stable-Baselines3 (DQN principal, PPO como segundo algoritmo) y evaluado con validación hacia adelante de 4 folds
y costos de 0.125% por lado.

## Autor

- Adrián Marcelo Ballesteros Herrera

Entrega individual.

## Nivel de alcance

Completo: secciones 3.1–3.11 y preguntas 1–7.

## Instalación

Requiere Python 3.12.

```
pip install -r requirements.txt
```

En Windows ARM64 `torch` no sale del índice por defecto; instálalo antes con:

```
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`statsmodels` no se usa (no tiene wheel para ARM64): ADF y KPSS están implementados en numpy (`code/eda.py`, `code/adfvalues.py`).

## Cómo correrlo

| Comando | Qué hace | Tiempo |
|---|---|---|
| `python main.py` | Pipeline completo: datos, EDA, líneas base, rejilla de entrenamiento (16 configuraciones, DQN y PPO), prueba, sensibilidad y análisis. Semillas fijas (0, 1, 2). Los modelos y resultados ya están versionados en `artifacts/runs/`: en un clon **no reentrena**, reutiliza la caché. | ~4 h con 7 procesos si se entrena desde cero; reanudable por la caché de cada corrida |
| `python main.py --quick` | Prueba de humo (1 fold, 2 configuraciones, 1 semilla, pocos pasos). Escribe en `artifacts/quick/`, nunca sobre los artefactos reales. | ~6 min |
| `python -m pytest -q` | Pruebas (las 4 obligatorias y las de apoyo). | segundos |
| `python docs/build_docs.py` | Genera `docs/reporte.pdf`, `docs/walkthrough.pdf` y `docs/presentacion.pdf` con las cifras de `artifacts/`. | segundos |

Procedencia de la caché: cada `artifacts/runs/**/result.json` guarda una firma del trabajo y de la versión de `code/{data,env,reward,evaluate,train}.py`
(sin diferencias CRLF/LF); si algo cambia, se reentrena. Las corridas se entrenaron antes de crear el repositorio, por eso
`artifacts/run_metadata.csv` dice `git = sin git`. Después del entrenamiento solo cambió `evaluate._alpha` (cálculo del alfa, que no
interviene en el entrenamiento), y la versión de la caché se volvió a sellar de `f176b55eef82` a `a7acd1d820e1`; las métricas se recalculan al correr `main.py`.

## Estructura

```
README.md  requirements.txt  .gitignore  main.py
code/       data.py  env.py  reward.py  train.py  evaluate.py  plots.py   (extras: eda.py, analysis.py, adfvalues.py)
artifacts/  CSV, PNG y PDF generados por main.py; artifacts/runs/ guarda modelos y resultados (versionado)
tests/      pruebas de pytest
docs/       reporte.pdf  walkthrough.pdf  presentacion.pdf  build_docs.py
data/       Binance_BTCUSDT_1h.csv (Canvas) y spx_daily.csv (solo benchmark)
```

`code/` no lleva `__init__.py` a propósito: un paquete llamado `code` taparía el módulo `code` de la biblioteca estándar.

## Artefactos que genera `main.py`

`btcusdt_eda.pdf`, `feature_analysis_fold_{1..4}.csv`, `training_curves_fold_{1..4}.png`, `validation_results_fold_{1..4}.csv`,
`equity_curves_test_fold_{1..4}.png`, `trade_log_fold_{1..4}.csv`, `metrics_summary.csv`; y para el reporte: `data_quality.csv`,
`regimes_train.csv`, `baselines.csv`, `selected_configs.json`, `control_experiment.csv`, `ablation.csv`, `sensitivity.csv`,
`worst_trades.csv`, `correlation.csv`, `capacity.csv`, `feature_drift.csv`, `regime_performance.csv`, `regime_stress.csv`,
`selection_audit.csv` (auditoría del sesgo de selección con el Deflated Sharpe Ratio), `structural_cost.csv` (costo estructural del gestor), `decision_space_comparison.csv`, `exit_reasons.csv`, `normalizer_fold_k.csv`, `kalman_q.csv`, `run_metadata.csv` (versiones de SB3, Gymnasium y torch de cada corrida) y figuras auxiliares.

## Supuestos principales

El detalle y la justificación están en la sección 5 y en el Apéndice A de `docs/reporte.pdf`. Resumen:

- Cuatro acciones (plano/mantener, largo, corto, cerrar): con posición el agente revisa cada 1 o 6 barras (lo elige la validación); además el gestor cierra por horizonte, stop o take-profit. Tamaño fijo del 100% del capital, sin apalancamiento ni *funding*. El diseño de 3 acciones se compara y queda como alternativa rechazada.
- Decisión al cierre de t y entrada al open de t+1. Si stop y take-profit caen en la misma barra, gana el stop (parámetro para el supuesto contrario; se reporta el % afectado).
- Contribución terminal con costos de 0.125% por lado y castigo a la pérdida flotante máxima; descuento γ<sup>τ</sup> con τ en horas de reloj.
- Huecos del CSV (falta la barra de 00:00 desde abril de 2025 y hay huecos largos): no se inventan precios; una operación puede cruzar un hueco de una hora, no uno mayor; para abrir, el simulador mira si viene un hueco largo en las H barras siguientes (información futura; su efecto, de signo ambiguo, se mide en el escenario «sin conocer huecos» de `sensitivity.csv` y `gap_knowledge.csv`).
- Normalización y parámetro q del Kalman solo con el train de cada fold; la prueba se toca una sola vez, con la selección congelada.
- El S&P 500 (`^GSPC` diario) se usa únicamente como benchmark, nunca en el estado.
- PPO (obligatorio) recorre la misma rejilla de 16 configuraciones que DQN; la ablación es una sensibilidad del entorno diseñado (familias de variables, estado físico, stop y take-profit, cierre, λ) en validación.
- El CSV de Canvas se usa tal cual (confirmado por el profesor), con las reglas propias de limpieza y huecos.

## Uso de asistencia de IA

Se usó asistencia de IA (Claude) en estas partes: diseño de la formulación, código de los módulos y de las pruebas, revisión adversarial
del código y redacción de los documentos. El autor revisó cada línea y puede explicarla.
