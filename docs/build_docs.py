"""Genera docs/reporte.pdf, docs/walkthrough.pdf y docs/presentacion.pdf a partir de artifacts/.

Uso:
    python docs/build_docs.py                          # lee artifacts/ y escribe en docs/
    python docs/build_docs.py --art artifacts/quick --out <carpeta>    # desarrollo con la corrida rápida

Todas las cifras salen de los CSV de artifacts/ (y, para tres figuras de datos, de data/); lo único
escrito a mano son las explicaciones de diseño. Los párrafos que dependen de los resultados viven en
el diccionario INTERP: mientras empiecen con "[INTERPRETACIÓN" se dibujan como bloque pendiente.
"""
import argparse
import json
import sys
import tempfile
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.dates
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import data  # noqa: E402
import eda  # noqa: E402
from env import CAPITAL, COST, WINDOW  # noqa: E402

SP = "S&amp;P 500"
MIN_TRADES = 20  # shortcut: copia de train.MIN_TRADES_SELECT (no importar torch); si cambia, actualizar aquí
GAMMA = 0.9986  # shortcut: copia de train.GAMMA para no importar torch/SB3 al generar PDF; si cambia, actualizar aquí
TEAM = ["Adrián Marcelo Ballesteros Herrera"]
NAMES = ["metrics_summary", "data_quality", "regimes_train", "control_experiment", "control_train_stats", "ablation",
         "sensitivity", "worst_trades", "correlation", "capacity", "feature_drift", "regime_performance",
         "regime_stress", "kalman_q", "run_metadata", "baselines", "decision_space_comparison", "exit_reasons",
         "gap_knowledge", "sharpe_significance", "structural_cost", "selection_audit"]
STRATS = [("dqn", "DQN"), ("ppo", "PPO"), ("random", "Aleatorio"), ("always_long", "Siempre largo"),
          ("always_flat", "Siempre plano"), ("btc_bh", "BTC comprar y mantener"), ("spx_bh", f"{SP} comprar y mantener")]
DARK, GREY, ACCENT = colors.HexColor("#1f2d3d"), colors.HexColor("#e8ecf1"), colors.HexColor("#1b6ca8")

# Párrafos que dependen de los resultados de la corrida completa; cifras tomadas de los CSV de artifacts/.
INTERP = {
    "resumen": "En prueba, DQN promedia un retorno total de +1.8% (anualizado 2.9%; Sharpe 0.01 ± 0.82 entre folds) y PPO −18.4% "
               "(Sharpe −0.61), contra +64.6% de comprar y mantener BTC y +16.9% del S&P 500, ambos con costos. <b>Ningún agente supera a BTC "
               "ni al S&P en promedio</b>: DQN solo queda por encima de BTC en los folds bajistas (2025: +2.4% contra −6.6%; 2026: −4.5% contra "
               "−10.6%) y no supera al S&P en ningún fold. El aleatorio con costos pierde −69.7%, como debe. El resultado mide sobre todo cuánto "
               "tiempo se queda el agente fuera del mercado (94% plano en 2023 y 97% en 2025) y la dependencia del régimen, no una ventaja predictiva.",
    "regimenes": "Los 11 tramos alternan alcistas y bajistas. Los alcistas suben entre +66% (feb–mar 2018) y +1,224% (mar 2020–abr 2021); "
                 "los bajistas caen entre −53% y −77% y son más rápidos y volátiles: dic 2017–feb 2018 pierde −64% en 51 días con volatilidad "
                 "anualizada de 142%. La volatilidad de los tramos baja con el tiempo: el último alcista (nov 2022–dic 2024, +493%) tiene 48%, la "
                 "menor de la tabla. El bajista de mar–dic 2018 (−72%, volatilidad 69%, 286 días) y el de nov 2021–nov 2022 (−77%, 67%, 378 días) "
                 "tienen casi el mismo perfil: 2022, que es la validación del fold 1, es el análogo de 2018 para la pregunta de cambio de régimen.",
    "estado": "La tabla respalda las variables del estado: el log-precio no es estacionario (ADF p de 0.51 a 0.84; KPSS p = 0.01 en los 4 trains) "
              "y el retorno sí (ADF p = 0.00; KPSS p = 0.10), así que el estado usa retornos y distancias, no niveles. El retorno horario casi no "
              "tiene memoria lineal (ACF(1) de −0.052 a −0.044) y |r| sí (ACF(1) ≈ 0.30 y ACF(24) ≈ 0.21: agrupamiento de volatilidad y ciclo "
              "diario), lo que justifica las familias de volatilidad y calendario. La variable con más información mutua con el retorno a 24 h es "
              "log_rv_168 en los 4 folds (MI de 0.125 a 0.170), seguida de log_rv_24, log_gk_24 y kf_logsd (≈ 0.07 a 0.10); su correlación con el "
              "objetivo es casi nula (|Pearson| ≤ 0.04 en todas), así que informan la magnitud del movimiento, no su dirección.",
    "seleccion": "DQN eligió una configuración distinta en cada fold (H, stop/objetivo, λ y k<sub>review</sub> cambian de un fold a otro): "
                 "ningún parámetro es estable, señal de que las diferencias entre configuraciones están dentro del ruido. PPO es más estable: H = 72 "
                 "en los 4 folds y (1.0, 1.5) en 3 de 4. La dispersión entre semillas es grande: la elegida de DQN en el fold 1 tiene Sharpe de "
                 "validación 1.30, 1.00 y −0.45 (esta con 3 operaciones, contada como 0), y en prueba la desviación del Sharpe entre semillas llega "
                 "a 1.81 (fold 1) y 2.80 (fold 4). La mediana de validación de las elegidas de DQN, con la regla de 20 operaciones (1.00, 1.79, 1.16 y 0.49; "
                 "sin la regla el fold 3 daría 1.51), cae en prueba a −1.21, 0.51, 0.30 y 0.45: la validación sobreestima, como se declaró en D24; la auditoría con el Deflated Sharpe Ratio, "
                 "a continuación, cuantifica ese sesgo de selección. <b>Espacio de decisión:</b> la evidencia propia no favorece al "
                 "diseño de 4 acciones: en la validación del fold 1 el de 3 acciones promedia Sharpe 0.29 contra −0.69 (k<sub>review</sub> = 1) y "
                 "−0.15 (k<sub>review</sub> = 6). La elección se apoya en la lógica del modelo (con 3 acciones el estado físico no entra en "
                 "ninguna decisión y no existe la opción de cerrar), en que el profesor validó k<sub>review</sub> como hiperparámetro y, como indicio, en "
                 "la ablación del estado físico (con el sesgo de referencia de la pregunta 7). La comparación es débil en ambos sentidos: un solo fold, 3 "
                 "semillas con desviación de hasta 1.8 y corridas de 3 acciones de la versión anterior del código (<font name='DV-I'>data/reference/</font>).",
    "resultados": "Media entre folds en prueba: DQN +1.8% de retorno total, Sharpe 0.01 ± 0.82, drawdown máximo −20.3% y 72 operaciones por fold; "
                  "PPO −18.4%, Sharpe −0.61 ± 0.54 y drawdown −40.9%. BTC comprar y mantener: +64.6%, Sharpe 0.94, drawdown −28.3%; S&P 500: "
                  "+16.9%, Sharpe 1.33, drawdown −11.7%. El alfa anualizado de DQN es −56.8% contra BTC y −16.5% contra el S&P (PPO: −77.2% y "
                  "−36.9%). Las líneas base se comportan como se espera: el aleatorio pierde −69.7% (Sharpe −5.96) y «siempre largo» con el mismo "
                  "gestor −10.0%, porque paga 0.25% en cada una de sus 248 operaciones por fold. DQN cierra por decisión propia 64% de sus "
                  "operaciones (PPO 32%) y casi nunca llega al take-profit (1.6%). La única ventaja de DQN es de riesgo: su drawdown medio (−20.3%) "
                  "es menor que el de BTC (−28.3%) porque pasa la mayor parte del tiempo plano.",
    "folds": "El fold más débil de DQN es el 1 (2023: Sharpe −1.21, −9.5%). Su validación fue 2022, el año bajista de −77%, y la configuración y "
             "el checkpoint elegidos ahí aprendieron a quedarse fuera: en 2023 BTC subió +155% y el agente estuvo 94% del tiempo plano, con hit "
             "rate de 46% y costos (4,143 USDT entre las 3 semillas) mayores que su P&L bruto (1,303 USDT). El fold 2 (2024) es el único con "
             "retorno claro (+18.7%), pero lo aporta una semilla: +59.3% contra +2.1% y −5.4% de las otras dos. El fold 4 es el menos confiable: "
             "dura 115 días, le faltan 299 horas, 74.8% de las operaciones de «siempre largo» cruzan una hora faltante y la desviación del Sharpe "
             "entre semillas es 2.80. Los folds 3 y 4, los únicos donde DQN supera a BTC, son años en que BTC cayó. En el fold 4 el Sharpe de DQN "
             "(+0.44) es positivo con retorno total −4.5%: es la media de los Sharpe de las semillas, no el de la curva media, y anualiza 115 días; "
             "la cifra relevante es el retorno.",
    "trade1": "<b>Lectura.</b> Largo el 2-ago-2024 a 63,158 USDT, salida por stop el 5-ago a 52,723 (−16.5% en 59 h). Al decidir, la cuenta ya "
              "estaba en drawdown de −32% y BTC venía cayendo (ret_24h −1.2%, ret_168h −6.4%, 5.5% bajo su media de 168 h, RSI 37.5) con volumen "
              "muy alto (vlm_z 2.4) y volatilidad alta (log_rv_24 = −4.64, σ̂ ≈ 1% por hora): el agente compró una caída. La pérdida es tan grande "
              "porque el stop está a 2σ̂√72 ≈ 16% y el tamaño es el 100% del capital; con k<sub>review</sub> = 6 tuvo varias revisiones y mantuvo. "
              "<b>Qué cambiar:</b> en gestión de riesgo, dimensionar la posición para que la distancia al stop arriesgue una fracción fija del "
              "capital y no abrir con un drawdown mayor a un umbral; en la recompensa, λ mayor que 0 (el fold 2 eligió λ = 0, así que la pérdida "
              "flotante no se castigó).",
    "trade2": "<b>Lectura.</b> Decidió el 4-mar-2024 a las 23:00 y entró largo a las 00:00 a 68,246 USDT; salida por stop 20 h después a 61,233 (−10.3%). Al decidir, BTC llevaba "
              "+7.8% en 24 h y +22.5% en una semana, estaba 10.6% sobre su media de 168 h, con RSI 85 y kf_z 2.25, y la cuenta estaba en su máximo "
              "(drawdown 0): el agente persiguió el momentum en un extremo de sobrecompra. <b>Qué cambiar:</b> en el estado, medir la "
              "sobreextensión en unidades de σ̂ (distancia a la media / volatilidad) y no solo en %; en riesgo, el mismo dimensionamiento por "
              "distancia al stop.",
    "trade3": "<b>Lectura.</b> Mismo episodio con otra semilla: decidió el 5-mar-2024 a las 02:00 y entró largo a las 03:00 a 68,138 USDT y stop el mismo día a 61,258 (−10.1%). "
              "El estado es casi igual al de la operación 2 (ret_168h +19.1%, 10.1% sobre la media de 168 h, RSI 76, kf_z 1.73). Que dos semillas "
              "tomen la misma operación a la misma hora indica un sesgo aprendido de la política (comprar fuerza), no ruido de una semilla, y que "
              "promediar semillas no diversifica ese riesgo. <b>Patrón común:</b> las tres peores son largos del fold 2 cerrados por stop que "
              "pierden casi exactamente la distancia al stop: la falla es sobre todo de gestión de riesgo (stop ancho con H = 72 y 100% del "
              "capital), más que de una variable faltante.",
    "drawdown": "El mayor drawdown de la semilla de Sharpe mediano (DQN, fold 2, semilla 0: −32%) va de enero a julio de 2024: BTC cae de "
                "≈47,000 a ≈39,000, sube a ≈73,000 en marzo y luego oscila entre ≈57,000 y ≈72,000. El agente no se queda fuera: hace 91 "
                "operaciones en esos seis meses (57% largas; 50 cerradas por él, 35 por horizonte y 6 por stop) y su capital baja de 10,713 a "
                "7,462 USDT. De esa pérdida de 3,250 USDT, 2,037 son costos y 1,214 P&L bruto: en un mercado lateral la política rota y los "
                "costos explican casi dos tercios del drawdown.",
    "correlacion": "La correlación la explica la exposición, no una habilidad. En el fold 2 DQN está 79% del tiempo en largo, con correlación "
                   "diaria de 0.89 y beta de 0.68: es un largo de BTC filtrado, no apalancado (beta menor que 1 y tamaño ≤ 100%). En los folds 1 y "
                   "3 está 94% y 97% del tiempo plano y la correlación cae a 0.05 y 0.33; en el fold 4 (60% plano, 37% largo) es 0.80 con beta 0.32. "
                   "Los cortos son marginales (≤ 8% del tiempo). PPO está más expuesto (46% a 73% largo; correlación diaria de 0.63 a 0.82) y por "
                   "eso sufre más las caídas. En la práctica el agente es un interruptor entre estar plano y estar largo en BTC.",
    "ejecucion": "Con 1 MUSD por operación (100 veces el capital simulado) la orden es 1.5% a 2.2% del volumen horario mediano y el impacto estimado "
                 "es de 6 a 8 pb por lado, la mitad del costo cobrado (12.5 pb). Eso basta para borrar el margen: el costo de equilibrio de DQN "
                 "es de 3.9 a 17.5 pb por lado según el fold, y con solo +5 pb el retorno medio pasa de +1.8% a −7.4%. Con 10 MUSD la participación "
                 "sube a 15%–22% y el impacto a 20–26 pb. Llenar al open de t+1 sin deslizamiento es, después de los costos, la principal fuente de "
                 "optimismo del simulador.",
    "latencia": "Retrasar los datos una barra baja el Sharpe medio de DQN de 0.01 a −0.36 y su retorno de +1.8% a −5.2%; empeora en 3 de 4 folds "
                "(fold 2: de +18.7% a +2.8%) y solo mejora en el fold 1, donde casi no opera (de −9.5% a −7.6%). Con ACF(1) del retorno ≈ −0.05, una "
                "señal robusta no debería depender tanto de una hora; que dependa indica que lo aprendido está atado al momento exacto de la "
                "entrada. En PPO el retraso no empeora (Sharpe de −0.61 a −0.52), coherente con que no tiene señal que perder. El retraso es parcial: "
                "retrasa la observación y σ̂, no el estado físico ni el llenado (D27). Los 2 s de inferencia son irrelevantes frente a una barra de una hora.",
    "capacidad": "La ventaja no sobrevive a 50 fondos con la misma señal: 50 × 1 MUSD equivale a 77%–108% del volumen horario mediano (inviable "
                 "en los folds 1 y 4) con un impacto de 45 a 58 pb por lado, de 3 a 4 veces el costo cobrado y muy por encima del costo de "
                 "equilibrio. Del otro lado están sobre todo los creadores de mercado y las mesas de alta frecuencia que proveen liquidez y "
                 "cobran el diferencial, y quienes toman utilidades o rebalancean. Operan con esta orden porque es flujo no informado: "
                 "la señal sale de OHLCV horario público y no se demostró que prediga la dirección; 50 copias la harían más predecible y fácil de "
                 "anticipar.",
    "regimen_prod": "Si los próximos 12 meses se parecen a 2022 (o a 2018, su análogo en el train), lo más cercano observado es la prueba de 2025 "
                    "y 2026: DQN pierde menos que BTC porque se queda plano, y en los subperiodos bajistas de los folds 1, 3 y 4 va de +2.7% a −8.7% "
                    "mientras BTC cae de −17% a −29%; en 2024, en cambio, estando 79% largo, sufre los bajistas como BTC (−23.2% contra −20.6%). "
                    "Ante un régimen nuevo (prueba espejo) DQN tiene Sharpe negativo en los 4 folds: pierde −17.1% y −45.6% donde el espejo es "
                    "bajista (BTC −61.0% y −54.9%) y también pierde donde es alcista (−5.2% y −11.4% contra +6.5% y +11.4%). Las variables que más se "
                    "desplazan entre train y prueba son las de volatilidad (KS medio: log_rv_168 0.42, log_gk_24 0.35, kf_logsd 0.32, log_rv_24 0.29), "
                    "justo las de mayor información mutua: el train es mucho más volátil que la prueba y serían las primeras en degradarse.",
    "p1": "Alcistas: 6 tramos, de +66% a +1,224%, con volatilidad de 48% a 108% y drawdown interno de −14% a −34%. Bajistas: 5 tramos, de −53% a "
          "−77%, con volatilidad de 67% a 142%. El contraste más fuerte es de velocidad y volatilidad: el bajista de dic 2017–feb 2018 cae −64% en "
          "51 días con 142%, mientras el último alcista (nov 2022–dic 2024) sube +493% con 48%. Además, la volatilidad de los regímenes baja con el "
          "tiempo, lo que reaparece como deriva de las variables de volatilidad en la prueba (sección 9).",
    "p2": "Las variables de volatilidad son persistentes: ACF(1) ≈ 0.99 y, en la serie diaria, ADF rechaza la raíz unitaria (p ≤ 0.001) pero KPSS "
          "rechaza la estacionariedad (p de 0.01 a 0.03); por eso se normalizan con el train de cada fold y se recortan a ±5. log_rv_168 tiene la "
          "mayor información mutua en los 4 folds (0.125 a 0.170) y las de momentum son bajas (ret_1h 0.027, rsi_14 0.015). <b>Lo que no se "
          "demuestra:</b> en la ablación, quitar la familia de volatilidad no baja el Sharpe de validación (1.06 contra 1.04): una MI alta con el "
          "retorno futuro no se tradujo en utilidad para la política. La alternativa rechazada (30 retornos crudos, como en S18) se descartó con la "
          "ACF, no con un experimento propio.",
    "p3": "La contribución por paso indujo rotación: el control barra por barra hizo 149 operaciones por semilla, rotación de 321 y de 4,256 a "
          "5,173 USDT en costos (media 4,563), contra 3 a 47 operaciones y de 75 a 1,416 USDT (media 685) de la terminal; Sharpe medio 0.27 contra "
          "0.62, con una semilla del control en +56% y las otras dos en −30% y −22%. La causa está en el train: la mediana de |r| horario (0.31%) "
          "apenas supera el costo de ida y vuelta (0.25%), así que una recompensa hora a hora premia cambiar de posición por movimientos del tamaño "
          "del costo; y el 99.4% de las operaciones ganadoras de «siempre largo» pasó antes por una pérdida flotante, que la recompensa por paso "
          "castiga aunque la operación termine ganando. La terminal asigna el crédito a la operación completa. Salvedades: la referencia terminal es "
          "la configuración elegida con esa misma validación (sesgo a su favor), así que lo robusto es la diferencia de costos y rotación, no la de "
          "Sharpe; el control llena al close de t (D28, lo favorece) y sus pasos son horas (D36); es un solo fold con 3 semillas.",
    "p4": "La variación es grande y sigue al régimen: el Sharpe de DQN va de −1.21 a 0.51 (desviación 0.82 entre folds) mientras el de BTC va de "
          "2.34 a −0.39. El fold más débil (1, 2023) es el de mayor contraste entre validación y prueba: un año bajista para elegir (2022) y uno "
          "alcista para probar; el agente aprendió a estar fuera (94% plano) y se perdió el +155% de BTC. La desviación entre semillas dentro de un "
          "fold (1.81 en el fold 1 y 2.80 en el fold 4) es del mismo orden que la diferencia entre folds: con 3 semillas no se puede separar el "
          "efecto del régimen del de la semilla.",
    "p5": "<b>No.</b> Después de costos, DQN (+1.8% de retorno total medio, Sharpe 0.01) no supera a BTC (+64.6%) ni al S&P (+16.9%) en promedio; "
          "por fold, supera a BTC solo en 2025 y 2026, cuando BTC cae, y nunca al S&P. PPO es peor (−18.4%) y pierde en los 4 folds. El resultado "
          "mide entonces dos cosas: (1) un <b>filtro de exposición</b>: el agente casi siempre está plano o largo (fold 1: 94% plano, correlación "
          "diaria 0.05; fold 2: 79% largo, correlación 0.89, beta 0.68) y gana o pierde frente a BTC según si estar fuera fue bueno ese año; y "
          "(2) la <b>dependencia del régimen</b> con que se eligió en validación. No hay evidencia de una ventaja predictiva: el único fold con "
          "retorno claro (2024, +18.7%) depende de una semilla, baja a +2.8% con un retraso de una barra y a −9.9% con +5 pb de costo. Tampoco es estadísticamente "
          "distinguible: ningún intervalo de confianza del Sharpe de DQN excluye el 0, DQN rinde significativamente menos que BTC en los folds 1 y 2, y "
          "donde le gana (folds 3 y 4) la diferencia no se distingue de cero (sección 7).",
    "p6": "La resolución intrabarra no cambia nada: 0% de operaciones ambiguas en los 4 folds y en ambos algoritmos, porque stop y objetivo están "
          "a por lo menos 1σ̂√H (varios % del precio) y casi nunca caen en el rango de una misma barra horaria; «take-profit primero» da "
          "exactamente las mismas cifras. El conocimiento de los huecos futuros se mide aparte en la sección 9. El retraso de una barra sí importa: el Sharpe medio de DQN pasa de 0.01 a −0.36 (retorno de +1.8% a "
          "−5.2%). Los costos importan más: +5, +10 y +25 pb por lado llevan el retorno medio de DQN a −7.4%, −16.1% y −28.2%. Su costo de "
          "equilibrio por lado es 3.9, 17.5, 17.1 y 4.1 pb en los folds 1 a 4: menor que los 12.5 pb cobrados en los folds 1 y 4. PPO tiene 8.4 y "
          "10.1 pb en los folds 1 y 2 y pierde aun sin costos en los folds 3 y 4. En el fold 2 el equilibrio de DQN (17.5 pb) lo carga una semilla "
          "(27 pb contra 13 y 11 pb de las otras dos).",
    "p7": "<b>Ablación</b> (validación, 4 folds × 3 semillas, DQN con la configuración elegida): lo que más importa es el <b>estado físico</b> "
          "(Sharpe medio de 1.04 a −0.08; sin él el agente no sabe si está en posición y en el fold 1 pasa de 23 a 412 operaciones) y "
          "<b>λ</b> (de 1.04 a −0.11: quitarlo en los folds 1 y 3, donde λ = 0.5, lleva el Sharpe a −2.71 y −0.24; agregarlo en los folds 2 y 4 "
          "sube el Sharpe, pero con 15 y 1 operaciones, cifras sin valor). Las familias de variables aportan poco (sin momentum 0.90, sin "
          "volatilidad 1.06, sin volumen 1.03, sin calendario 0.95, sin creencia 0.81), igual que el stop/take-profit (0.85) y la acción de cerrar "
          "(0.93). <b>Sesgo declarado:</b> la referencia «ninguno» es la configuración elegida con esa misma validación (la máxima entre 16), así "
          "que toda variante ablacionada parte en desventaja por regresión a la media; las diferencias de 0.1 a 0.2 no son concluyentes, solo las "
          "dos grandes. <b>Segundo algoritmo:</b> PPO recorrió la misma rejilla con el mismo criterio y en prueba es peor que DQN (Sharpe −0.61 "
          "contra 0.01; −18.4% contra +1.8%; 126 contra 72 operaciones por fold), pese a medianas de validación altas (1.89 en el fold 2 y 1.55 en "
          "el 3): sobreajusta más a la validación.",
    "advertencia": "<b>Conclusión:</b> el resultado simulado ya es casi nulo (DQN +1.8%, Sharpe 0.01) y todas las fricciones que el simulador omite "
                   "lo empujan hacia abajo: un retraso de una barra lo lleva a −5.2%, 5 pb extra por lado a −7.4% y 10 pb a −16.1%; el impacto "
                   "estimado con solo 1 MUSD (6 a 8 pb por lado) ya supera el margen de los folds 2 y 3 (unos 5 pb sobre el costo), y con 50 fondos "
                   "(45 a 58 pb) es inviable. La cifra de prueba debe leerse como una cota superior de lo que se obtendría operando de verdad, no "
                   "como una estimación.",
    "s1": "No: DQN rinde 2.9% anual (Sharpe 0.01) contra 59.7% de BTC y 19.4% del S&P; solo supera a BTC en los años bajistas.",
    "s3": "Los bajistas son más rápidos y volátiles: −64% en 51 días con 142% (2017-18) contra +493% con 48% (2022-24).",
    "s4": "log_rv_168 informa la magnitud del movimiento, no la dirección (Pearson ≈ 0.01).",
    "s7": "Por paso rota por movimientos del tamaño del costo: |r| mediano 0.31% contra 0.25% de ida y vuelta.",
    "s9": "En 2026 pierde menos que BTC porque estuvo 60% plano: mide un filtro de exposición y el régimen, no una ventaja.",
    "s10": "Fold 1 (2023) es el más débil: eligió en 2022 bajista y quedó 94% plano. El fold 2 lo sostiene una semilla.",
    "s11": "Con este gestor, ni «siempre largo» iguala a comprar y mantener en ningún fold, y el margen bruto por operación de DQN no cubre el costo.",
    "s12": "Con solo +5 pb por lado el retorno medio de DQN ya es negativo.",
    "s13": "Importan el estado físico y λ (Sharpe 1.04 → −0.08 y −0.11); las familias, poco. Referencia con sesgo de selección.",
    "s14": "Con 1 MUSD el impacto (6–8 pb) ya borra el margen; con 50 fondos es inviable. El resultado es una cota superior.",
    "cierre": "(1) Demuestra un simulador causal, semi-Markov y con costos: el aleatorio pierde −70%. (2) No demuestra ventaja: DQN no supera a BTC "
              "ni al S&P, ningún IC de su Sharpe excluye 0 y lo positivo depende de una semilla, del régimen y de fricciones nulas. (3) Importan el estado físico y λ; las familias, poco. (4) La selección no se distingue del azar (DSR) y, en promedio, el gestor cuesta más que el margen por operación.",
    "significancia": "<b>Ningún resultado de los agentes es distinguible de cero a favor.</b> El error estándar del Sharpe anual es ≈ 1.0 con un año "
                     "de datos (≈ 1.8 en el fold 4, de 115 días), así que ningún intervalo del Sharpe de DQN ni de PPO excluye el 0; el único que lo "
                     "excluye es el de BTC en 2023 (2.34, IC 0.37 a 4.31). Las únicas diferencias significativas van en contra de los agentes: DQN "
                     "rinde menos que BTC en los folds 1 (−113% anualizado, IC −209% a −25%) y 2 (−67%, IC −103% a −28%) y menos que el S&P en el "
                     "fold 1 (−32%, IC −60% a −3%); en los folds 3 y 4, donde DQN supera a BTC en retorno, la diferencia no se distingue de cero "
                     "(fold 3: +2%, IC −67% a +82%; fold 4: +11%, IC −82% a +143%). PPO rinde significativamente menos que BTC en los folds 1 y 2 y "
                     "que el S&P en el fold 3. Este Sharpe es el de la curva media de las semillas (fold 1 de DQN: −1.73) y no la media de los Sharpe "
                     "por semilla (−1.21).",
    "huecos": "Conocer los huecos futuros solo cambia algo en el fold 4 (y en PPO del fold 3), donde hay más horas faltantes, y el efecto no tiene "
              "signo fijo: en prueba favorece a DQN (sin ese conocimiento pasa de −4.5% a −7.5%) y perjudica a PPO (de −15.5% a −8.4%); en la "
              "validación del fold 4 favorece a ambos (DQN de +5.5% a +0.7%; PPO de +15.7% a +8.4%), así que infla esa validación. No es un "
              "supuesto «ligeramente favorable» sino uno de signo ambiguo y no despreciable en el fold con más huecos; la conclusión (sin ventaja "
              "frente a BTC ni al S&P) no cambia. El escenario sin conocimiento tampoco es la regla causal ideal: deja cruzar huecos largos con "
              "stop y objetivo fijados de antemano.",
}


# ---------------------------------------------------------------- utilidades de formato y carga

def setup_fonts():
    """Registra DejaVu Sans (viene con matplotlib) para tener griego, flechas y símbolos matemáticos."""
    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, fn in (("DV", "DejaVuSans"), ("DV-B", "DejaVuSans-Bold"), ("DV-I", "DejaVuSans-Oblique"),
                     ("DV-BI", "DejaVuSans-BoldOblique")):
        pdfmetrics.registerFont(TTFont(name, str(d / f"{fn}.ttf")))
    pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.grid": True, "grid.alpha": 0.3})


def read_csv(path):
    """CSV como DataFrame; vacío si el archivo no existe (un fold o artefacto faltante no rompe el PDF)."""
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame()


def load_art(art):
    """Carga los CSV de artifacts/ en un dict; agrega validation_results_fold_k y feature_analysis_fold_k por fold."""
    A = {n: read_csv(art / f"{n}.csv") for n in NAMES}
    for k in range(1, 5):
        A[f"val{k}"] = read_csv(art / f"validation_results_fold_{k}.csv")
        A[f"fa{k}"] = read_csv(art / f"feature_analysis_fold_{k}.csv")
    A["selected"] = json.loads((art / "selected_configs.json").read_text()) if (art / "selected_configs.json").exists() else {}
    if not A["metrics_summary"].empty:
        A["metrics_summary"]["fold"] = A["metrics_summary"]["fold"].astype(str)
    return A


def esc(t):
    """Escapa el & de «S&P» en texto con marcado de reportlab."""
    return t.replace("S&P", "S&amp;P")


def nm(x, d=2):
    """Número con separador de miles; 'n/d' si no está definido."""
    return "n/d" if x is None or pd.isna(x) else f"{x:,.{d}f}"


def pc(x, d=1):
    """Fracción como porcentaje; 'n/d' si no está definido."""
    return "n/d" if x is None or pd.isna(x) else f"{100 * x:,.{d}f} %"


def pm(m, s, d=2, pct=False):
    """'media ± desviación' (solo la media si la desviación no está definida)."""
    fn = pc if pct else nm
    return fn(m, d) if pd.isna(s) else f"{fn(m, d)} ± {fn(s, d)}"


def rng(x, d=2):
    """'a a b' si hay un rango y solo el valor si min y max coinciden (por ejemplo, con un solo fold)."""
    lo, hi = nm(x.min(), d), nm(x.max(), d)
    return lo if lo == hi else f"{lo} a {hi}"


def mval(MS, strat, col, fold="mean"):
    """Valor de metrics_summary para una estrategia, columna y fold ('1'..'4', 'mean' o 'std')."""
    if MS.empty:
        return float("nan")
    r = MS[(MS["fold"] == str(fold)) & (MS["strategy"] == strat)]
    return float(r[col].iloc[0]) if len(r) and col in r else float("nan")


def folds_of(A):
    """Folds con resultados de validación disponibles."""
    return [k for k in range(1, 5) if not A[f"val{k}"].empty]


def sens(A, algo, scenario, col):
    """Media entre folds de una columna de sensitivity.csv para un algoritmo y escenario."""
    S = A["sensitivity"]
    if S.empty:
        return float("nan")
    r = S[(S["algo"] == algo) & (S["scenario"] == scenario)][col]
    return float(r.mean()) if len(r.dropna()) else float("nan")


def break_even_bp(A, algo):
    """Costo de equilibrio por lado (pb), mediana entre folds donde existe cruce con 0; NaN si en ningún fold."""
    S = A["sensitivity"]
    if S.empty:
        return float("nan")
    v = S[(S["algo"] == algo) & (S["scenario"] == "costo_de_equilibrio")]["break_even_cost"].dropna()
    return float(v.median() * 1e4) if len(v) else float("nan")


def be_short(A, algo):
    """Costo de equilibrio en texto: mediana en pb; «pierde aun sin costos» si ningún fold cruza y la nota lo dice; si no, n/d."""
    bp = break_even_bp(A, algo)
    if pd.notna(bp):
        return nm(bp, 1)
    S = A["sensitivity"]
    notes = S[(S["algo"] == algo) & (S["scenario"] == "costo_de_equilibrio")]["note"].dropna() if "note" in S else []
    return "pierde aun sin costos" if any("pierde" in str(n) for n in notes) else "n/d"


def be_by_fold(A, algo):
    """Costo de equilibrio por fold (D38): pb si cruza, la nota si no, n/d si falta."""
    S = A["sensitivity"]
    if S.empty:
        return "n/d"
    r = S[(S["algo"] == algo) & (S["scenario"] == "costo_de_equilibrio")]
    out = []
    for x in r.itertuples():
        note = getattr(x, "note", None)
        out.append(f"fold {x.fold}: " + (f"{x.break_even_cost * 1e4:.1f} pb" if pd.notna(x.break_even_cost) else (str(note) if pd.notna(note) else "n/d")))
    return "; ".join(out) or "n/d"


def gap_txt(A):
    """Efecto de conocer los huecos futuros, por fold y algoritmo, desde sensitivity.csv (solo filas que cambian)."""
    S = A["sensitivity"]
    if S.empty or not (S["scenario"] == "sin_conocer_huecos").any():
        return "escenario «sin conocer huecos» no disponible en esta corrida"
    out = []
    for (k, a), g in S[S["scenario"].isin(["base", "sin_conocer_huecos"])].groupby(["fold", "algo"]):
        r = g.set_index("scenario")["total_return"]
        if "sin_conocer_huecos" in r and abs(r["sin_conocer_huecos"] - r["base"]) > 1e-9:
            out.append(f"fold {k} {a.upper()}: {pc(r['base'])} → {pc(r['sin_conocer_huecos'])}")
    return ("sin ese conocimiento, en prueba " + "; ".join(out)) if out else "sin ese conocimiento la prueba no cambia"


def gap_table(d, A):
    """Huecos futuros: barras y episodios bloqueados (suma de semillas) y retorno con y sin conocer los huecos, solo donde hubo bloqueos."""
    Gk, S = A["gap_knowledge"], A["sensitivity"]
    if Gk.empty or S.empty:
        return
    g = Gk.groupby(["fold", "segment", "algo"])[["blocked_bars", "blocked_episodes"]].sum().reset_index()
    g = g[g["blocked_bars"] > 0]
    sc = {"test": ("base", "sin_conocer_huecos"), "val": ("base_val", "sin_conocer_huecos_val")}
    get = lambda r, k: sens_fold(S, r.fold, r.algo, sc[r.segment][k])
    rows = [["Fold", "Segmento", "Algoritmo", "Barras bloqueadas", "Episodios bloqueados", "Retorno con la regla", "Retorno sin conocer huecos"]]
    rows += [[int(r.fold), "prueba" if r.segment == "test" else "validación", r.algo.upper(), int(r.blocked_bars), int(r.blocked_episodes),
              pc(get(r, 0)), pc(get(r, 1))] for r in g.itertuples()]
    d.table(rows, [1.1 * cm, 2.2 * cm, 2 * cm, 2.6 * cm, 2.8 * cm, 3 * cm, 3.3 * cm], 7)
    d.p("Fuente: <font name='DV-I'>gap_knowledge.csv</font> y <font name='DV-I'>sensitivity.csv</font> (media de 3 semillas). Barras = veces que el agente "
        "pidió abrir y la regla lo bloqueó; episodios = tramos seguidos de bloqueo (cuentan eventos distintos). Los folds y segmentos que no aparecen no "
        "tuvieron bloqueos y dan cifras idénticas.", "small")
    d.interp("huecos")


def sens_fold(S, k, algo, scenario, col="total_return"):
    """Valor de sensitivity.csv para un fold, algoritmo y escenario."""
    r = S[(S["fold"] == k) & (S["algo"] == algo) & (S["scenario"] == scenario)][col]
    return float(r.iloc[0]) if len(r) else float("nan")


def sig_table(d, A):
    """Significancia en prueba (sharpe_significance.csv): Sharpe de la curva media con IC de Lo (2002) y diferencia contra BTC y S&P (bootstrap)."""
    G = A["sharpe_significance"]
    if G.empty:
        return
    ci = lambda r, a, b, f: f"[{f(r[a])}, {f(r[b])}]" if pd.notna(r[a]) else "—"
    rows = [["Fold", "Estrategia", "Sharpe (IC 95%)", "Dif. anual. vs BTC (IC 95%)", "Dif. anual. vs S&P (IC 95%)"]]
    for _, r in G.iterrows():
        rows.append([int(r["fold"]), r["strategy"], f"{nm(r['sharpe'])} {ci(r, 'ci_low', 'ci_high', nm)}",
                     f"{pc(r['diff_vs_btc_bh_mean_ann'], 0)} {ci(r, 'diff_vs_btc_bh_ci_low', 'diff_vs_btc_bh_ci_high', lambda v: pc(v, 0))}" if pd.notna(r["diff_vs_btc_bh_mean_ann"]) else "—",
                     f"{pc(r['diff_vs_spx_bh_mean_ann'], 0)} {ci(r, 'diff_vs_spx_bh_ci_low', 'diff_vs_spx_bh_ci_high', lambda v: pc(v, 0))}" if pd.notna(r["diff_vs_spx_bh_mean_ann"]) else "—"])
    d.table(rows, [1.1 * cm, 2.1 * cm, 4.2 * cm, 4.8 * cm, 4.8 * cm], 7)
    d.p("Fuente: <font name='DV-I'>sharpe_significance.csv</font>. Sharpe anualizado de la curva media de las 3 semillas con error estándar de Lo (2002); "
        "diferencia = media anualizada del rendimiento diario del agente menos el del benchmark, con IC por bootstrap de bloques de 7 días. "
        "Este Sharpe es el de la curva media y difiere de la media de los Sharpe por semilla de las tablas anteriores.", "small")
    d.interp("significancia")


def val_median(A, k, algo="dqn"):
    """Mediana del Sharpe de validación de la config elegida, con la regla de selección (menos de MIN_TRADES operaciones o sin Sharpe = 0)."""
    V, sel = A[f"val{k}"], A["selected"].get(str(k), {}).get(algo, {})
    x = V[(V["algo"] == algo) & (V["config"] == sel.get("config"))] if not V.empty and sel else pd.DataFrame()
    return float(np.median(np.where(x["n_trades"] >= MIN_TRADES, x["sharpe"].fillna(0), 0))) if len(x) else float("nan")


def cell(A, name, fold, algo, col):
    """Valor de una fila (fold, algo) de structural_cost / selection_audit; fold 'mean' es la fila de promedio. NaN si falta."""
    D = A[name]
    r = D[(D["fold"].astype(str) == str(fold)) & (D["algo"] == algo)] if not D.empty else D
    return float(r[col].iloc[0]) if len(r) else float("nan")


def dsr_max(A):
    """Mayor DSR (N=16 o N=96) entre los folds y algoritmos."""
    D = A["selection_audit"]
    D = D[D["fold"].astype(str) != "mean"] if not D.empty else D
    return float(D[["dsr_vs_emax_configs", "dsr_vs_emax_corridas"]].max().max()) if len(D) else float("nan")


def summary_cost(A):
    """Hallazgo del costo estructural del gestor, con cifras leídas de structural_cost.csv."""
    c = lambda k, a, col: cell(A, "structural_cost", k, a, col)
    return (f"<b>Costo estructural del gestor.</b> Estar siempre largo a través del gestor (que cierra al llegar a H o al tocar stop u objetivo, y reentra) rinde "
            f"{pc(c('mean', 'dqn', 'always_long_return'))} de media en prueba contra {pc(c('mean', 'dqn', 'bh_return'))} de comprar y mantener "
            f"(fold 1: {pc(c(1, 'dqn', 'always_long_return'))} contra {pc(c(1, 'dqn', 'bh_return'))}). El gestor pierde en promedio "
            f"{nm(100 * c('mean', 'dqn', 'costo_reentrada_siempre_largo'), 1)} puntos porcentuales por cerrar a la fuerza y volver a entrar, pagando "
            f"{nm(c('mean', 'dqn', 'cost_bp_per_trade'), 0)} pb por ida y vuelta. El margen bruto medio por operación es de "
            f"{nm(c('mean', 'dqn', 'gross_bp_per_trade'), 1)} pb en DQN y {nm(c('mean', 'ppo', 'gross_bp_per_trade'), 1)} pb en PPO, contra "
            f"{nm(c('mean', 'dqn', 'cost_bp_per_trade'), 0)} pb de costo. Con este gestor, ni estar siempre largo iguala a comprar y mantener en ningún fold: "
            "el cierre y la reentrada explican buena parte de la brecha con BTC (pregunta 5), y además el margen bruto medio por operación no cubre el costo.")


def summary_dsr(A):
    """Hallazgo de la auditoría de selección (DSR), con cifras leídas de selection_audit.csv."""
    c = lambda a, col: cell(A, "selection_audit", "mean", a, col)
    return (f"<b>Auditoría del sesgo de selección.</b> El Sharpe de validación de la configuración elegida es en promedio {nm(c('dqn', 'val_sharpe_seleccionada'))} (DQN) y "
            f"{nm(c('ppo', 'val_sharpe_seleccionada'))} (PPO); el máximo esperado por puro azar es {nm(c('dqn', 'emax_null_configs'))} con N = "
            f"{nm(c('dqn', 'n_pruebas_configs'), 0)} configuraciones y {nm(c('dqn', 'emax_null_corridas'))} con N = {nm(c('dqn', 'n_pruebas_corridas'), 0)} corridas. "
            f"El Deflated Sharpe Ratio medio es {nm(c('dqn', 'dsr_vs_emax_configs'))} (DQN) y {nm(c('ppo', 'dsr_vs_emax_configs'))} (PPO) con N = "
            f"{nm(c('dqn', 'n_pruebas_configs'), 0)}, y {nm(c('dqn', 'dsr_vs_emax_corridas'))} y {nm(c('ppo', 'dsr_vs_emax_corridas'))} con N = "
            f"{nm(c('dqn', 'n_pruebas_corridas'), 0)}; ningún fold pasa de {nm(dsr_max(A))}, contra el umbral habitual de 0.95. En prueba el Sharpe medio por semilla es "
            f"{nm(c('dqn', 'test_sharpe'))} (DQN) y {nm(c('ppo', 'test_sharpe'))} (PPO).")


def fig_groups(cats, series, title, ylabel, path, hlines=(), logy=False):
    """Barras agrupadas con letra grande para diapositiva; hlines = [(y, etiqueta)]."""
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    w = 0.8 / len(series)
    x = np.arange(len(cats))
    for i, (name, vals) in enumerate(series.items()):
        ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=name)
    for y, lab in hlines:
        ax.axhline(y, color="black", ls="--", lw=1)
        ax.text(len(cats) - 0.5, y, lab, ha="right", va="bottom", fontsize=12)
    ax.axhline(0, color="black", lw=0.8)
    if logy:
        ax.set_yscale("log")
    ax.set_xticks(x, cats)
    ax.set(title=title, ylabel=ylabel)
    ax.title.set_size(15)
    ax.tick_params(labelsize=13)
    ax.yaxis.label.set_size(14)
    ax.legend(fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_cost(A, path):
    """Retorno total medio en prueba contra el costo adicional por lado (DQN y PPO), con la línea de cero."""
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    xs = [0, 5, 10, 25]
    for a in ("dqn", "ppo"):
        ys = [100 * sens(A, a, s, "total_return") for s in ("base", "costo_+5pb", "costo_+10pb", "costo_+25pb")]
        ax.plot(xs, ys, marker="o", lw=2, label=a.upper())
    ax.axhline(0, color="black", ls="--", lw=1)
    ax.set(title="Prueba: retorno contra costo extra", xlabel="costo adicional por lado (pb; base 12.5)", ylabel="retorno total medio (%)")
    ax.title.set_size(15)
    ax.tick_params(labelsize=13)
    ax.xaxis.label.set_size(14)
    ax.yaxis.label.set_size(14)
    ax.legend(fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- figuras de datos (matplotlib)

def fig_missing(df, path):
    """Barras de horas faltantes por año calendario (el CSV limpio, sin inventar precios)."""
    first, last = df.index[0], df.index[-1]
    years = range(first.year, last.year + 1)
    miss = []
    for y in years:
        a, b = max(first, pd.Timestamp(y, 1, 1)), min(last, pd.Timestamp(y, 12, 31, 23))
        miss.append(int((b - a) / pd.Timedelta(hours=1)) + 1 - int(((df.index >= a) & (df.index <= b)).sum()))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar([str(y) for y in years], miss, color=ACCENT.hexval().replace("0x", "#"))
    for i, v in enumerate(miss):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=11)
    ax.set(ylabel="horas faltantes", xlabel="año", title="Horas faltantes por año tras limpiar el CSV")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return dict(zip(years, miss))


def fig_regimes(close_d, reg, path):
    """Precio de cierre diario (escala log) con los tramos alcistas/bajistas sombreados."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.semilogy(close_d.index, close_d.values, color="black", lw=0.8)
    for r in reg.itertuples():
        ax.axvspan(r.start, r.end, color="tab:green" if r.kind == "bull" else "tab:red", alpha=0.2)
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(base=1 if len(close_d) < 3000 else 2))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    ax.set(ylabel="BTCUSDT, cierre diario (USDT, log)", title="Regímenes del train (verde: alcista, rojo: bajista)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_acf(r, path, nlags=48):
    """ACF del retorno horario y de su valor absoluto (rezagos 1 a nlags)."""
    fig, axs = plt.subplots(1, 2, figsize=(7, 3.2), sharey=True)
    for ax, x, name in zip(axs, (r, r.abs()), ("retorno r", "|r|")):
        ax.bar(range(1, nlags + 1), eda.acf(x, nlags)[1:], color=ACCENT.hexval().replace("0x", "#"))
        ax.set(title=f"ACF de {name}", xlabel="rezago (h)")
    axs[0].set_ylabel("autocorrelación")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_hbars(df, col, by, names, title, xlabel, path):
    """Barras horizontales grandes para una diapositiva: media ± desviación de `col` por grupo (letra legible al proyectar)."""
    g = df.groupby(by)[col].agg(["mean", "std"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(g) + 1.6))
    ax.barh([names.get(i, i) for i in g.index], g["mean"], xerr=g["std"], color=ACCENT.hexval().replace("0x", "#"), capsize=4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(title=title, xlabel=xlabel)
    ax.title.set_size(15)
    ax.tick_params(labelsize=14)
    ax.xaxis.label.set_size(14)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train_tests(df, k):
    """Autocorrelación y estacionariedad del train del fold k: ACF(1) de r y |r|, ACF(24) de |r|, ADF/KPSS del log-precio y de r."""
    tr = data.segment(df, k, "train")
    r = np.log(tr["close"]).diff().dropna()
    lp = np.log(tr["close"].resample("D").last().dropna())
    rd = lp.diff().dropna()
    return {"fold": k, "acf1_r": eda.acf(r, 1)[1], "acf1_abs": eda.acf(r.abs(), 1)[1], "acf24_abs": eda.acf(r.abs(), 24)[24],
            "adf_p_logp": eda.adf(lp)[1], "kpss_p_logp": eda.kpss(lp)[1], "adf_p_r": eda.adf(rd)[1], "kpss_p_r": eda.kpss(rd)[1]}


# ---------------------------------------------------------------- bloques de reportlab (reporte y walkthrough)

def make_styles():
    """Estilos de párrafo del reporte y del walkthrough."""
    b = dict(fontName="DV", fontSize=9, leading=13.5, spaceAfter=5, textColor=DARK)
    return {"body": ParagraphStyle("body", **b), "small": ParagraphStyle("small", **{**b, "fontSize": 7.5, "leading": 10}),
            "h1": ParagraphStyle("h1", **{**b, "fontName": "DV-B", "fontSize": 14, "leading": 18, "spaceBefore": 10, "textColor": ACCENT}),
            "h2": ParagraphStyle("h2", **{**b, "fontName": "DV-B", "fontSize": 10.5, "leading": 14, "spaceBefore": 6}),
            "title": ParagraphStyle("title", **{**b, "fontName": "DV-B", "fontSize": 22, "leading": 27, "spaceAfter": 10}),
            "todo": ParagraphStyle("todo", **{**b, "backColor": colors.HexColor("#fff3cd"), "borderColor": colors.HexColor("#d4a017"),
                                              "borderWidth": 0.8, "borderPadding": 5, "spaceBefore": 4, "spaceAfter": 9}),
            "cap": ParagraphStyle("cap", **{**b, "fontSize": 7.5, "leading": 9.5, "textColor": colors.grey}),
            "bul": ParagraphStyle("bul", **{**b, "leftIndent": 12, "bulletIndent": 2, "spaceAfter": 2})}


class Doc:
    """Acumula los flowables de un PDF platypus con los helpers de redacción."""

    def __init__(self):
        self.st, self.S = [], make_styles()

    def h1(self, t):
        self.st += [CondPageBreak(4 * cm), Paragraph(t, self.S["h1"])]

    def h2(self, t):
        self.st += [CondPageBreak(3 * cm), Paragraph(t, self.S["h2"])]

    def p(self, t, style="body"):
        self.st.append(Paragraph(esc(t), self.S[style]))

    def bullets(self, items):
        self.st += [Paragraph(esc(t), self.S["bul"], bulletText="•") for t in items]
        self.st.append(Spacer(1, 4))

    def interp(self, key):
        """Interpretación pendiente (bloque amarillo) o texto final si ya se escribió en INTERP."""
        self.p(INTERP[key], "todo" if INTERP[key].startswith("[INTERPRETACIÓN") else "body")

    def table(self, rows, widths=None, fs=7.5):
        """Tabla con encabezado; las celdas son párrafos (admiten marcado)."""
        cell = ParagraphStyle("c", fontName="DV", fontSize=fs, leading=fs + 2, textColor=DARK)
        head = ParagraphStyle("h", parent=cell, fontName="DV-B")
        body = [[Paragraph(esc(str(c)), head if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
        t = Table(body, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.25, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), GREY),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("LEFTPADDING", (0, 0), (-1, -1), 3),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
        self.st += [t, Spacer(1, 7)]

    def figure(self, path, cap, width=15 * cm):
        """Imagen con pie; si no existe en artifacts/, deja una nota en lugar de romper."""
        if not Path(path).exists():
            self.p(f"[Figura no disponible en esta corrida: {Path(path).name}]", "small")
            return
        w, h = ImageReader(str(path)).getSize()
        self.st.append(KeepTogether([Image(str(path), width, width * h / w), Paragraph(cap, self.S["cap"]), Spacer(1, 6)]))

    def grid(self, paths, cap, width=8.3 * cm):
        """Cuadrícula de dos columnas de figuras con un pie común."""
        paths = [p for p in paths if Path(p).exists()]
        if not paths:
            return
        imgs = [Image(str(p), width, width * ImageReader(str(p)).getSize()[1] / ImageReader(str(p)).getSize()[0]) for p in paths]
        rows = [imgs[i:i + 2] + [""] * (2 - len(imgs[i:i + 2])) for i in range(0, len(imgs), 2)]
        self.st += [Table(rows), Paragraph(cap, self.S["cap"]), Spacer(1, 6)]

    def build(self, path, title):
        """Escribe el PDF con número de página."""
        def foot(c, d):
            c.setFont("DV", 7.5)
            c.setFillColor(colors.grey)
            c.drawString(2 * cm, 1.1 * cm, title)
            c.drawRightString(letter[0] - 2 * cm, 1.1 * cm, f"página {d.page}")
        d = SimpleDocTemplate(str(path), pagesize=letter, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                              bottomMargin=1.8 * cm, title=title, author=", ".join(TEAM))
        d.build(self.st, onFirstPage=foot, onLaterPages=foot)
        return d.page


# ---------------------------------------------------------------- reporte: contenido

POWELL = [
    ("Índice de tiempo y épocas de decisión",
     "El tiempo físico es la hora t (cierre de la barra t). Las épocas de decisión son n = 0, 1, 2, … con t<sub>n</sub> la hora de la "
     "n-ésima decisión y t<sub>n+1</sub> = t<sub>n</sub> + τ<sub>n</sub>, donde τ<sub>n</sub> es la duración real en horas de reloj "
     "(el tiempo entre decisiones es endógeno: depende de cuándo cierra la operación, por eso el proceso es semi-Markov)."),
    ("Estado S<sub>t</sub> = (R<sub>t</sub>, I<sub>t</sub>, B<sub>t</sub>)",
     "<b>Físico</b> R<sub>t</sub> = (p<sub>t</sub> ∈ {−1, 0, +1} posición; P<super>e</super><sub>t</sub> precio de entrada; h<sub>t</sub> horas en "
     "posición; E<sub>t</sub> capital en USDT; E<super>max</super><sub>t</sub> máximo histórico del capital). El agente lo observa completo: "
     "p<sub>t</sub>, el P&amp;L flotante side · log(P<sub>t</sub>/P<super>e</super><sub>t</sub>) (escalado ×10 y recortado a ±5), el tiempo en posición "
     "h<sub>t</sub>/H ∈ [0, 1] y DD<sub>t</sub> = E<sub>t</sub> / E<super>max</super><sub>t</sub> − 1.<br/>"
     "<b>Información</b> I<sub>t</sub>: 14 variables causales calculadas con barras ≤ t en cinco familias (momentum: ret_1h, ret_24h, ret_168h, "
     "dist_sma168, rsi_14; volatilidad: log_rv_24, log_rv_168, log_gk_24, vol_ratio; volumen: vlm_z; calendario: hour_sin, hour_cos; "
     "creencia: kf_z, kf_logsd), normalizadas con la media y desviación del train de cada fold y recortadas a [−5, 5]. "
     "Con las 4 componentes físicas la observación tiene 14 + 4 = 18 dimensiones.<br/>"
     "<b>Creencia</b> B<sub>t</sub> = (μ̂<sub>t</sub>, V<sub>t</sub>, σ̂<sub>t</sub>): deriva estimada μ̂<sub>t</sub> y su varianza posterior V<sub>t</sub> (se escribe V para no confundirla con el precio P<sub>t</sub>; en la observación entran como kf_z y kf_logsd) con un filtro "
     "de Kalman de nivel local sobre el log-retorno horario (ruido de observación σ̂<super>2</super><sub>t−1</sub> de la EWMA; ruido de la "
     "deriva q estimado por máxima verosimilitud solo con el train del fold) y la volatilidad σ̂<sub>t</sub> (EWMA, λ = 0.94), que además fija "
     "stop y objetivo."),
    ("Decisión x<sub>n</sub> y acciones inválidas",
     "X = {0: plano/mantener, 1: abrir largo, 2: abrir corto, 3: cerrar}, con tamaño fijo del 100% del capital y sin apalancamiento. "
     "<b>Sin posición:</b> 0 espera una barra; 1 y 2 abren al open de t+1; 3 es inválida y se convierte en esperar. "
     "<b>Con posición:</b> 0 mantiene; 3 cierra al open de la barra siguiente (razón <i>cierre</i>, con costo de salida); 1 y 2 son inválidas y "
     "se convierten en mantener (no se invierte la posición en un paso). También es inválido abrir si la operación no cabe antes del fin del "
     "segmento o cruzaría un hueco de datos de más de una hora. Las acciones inválidas se cuentan en "
     "(<font name='DV-I'>info[\"invalid\"]</font>); ese es el tratamiento de acciones inválidas.<br/>"
     "<b>Épocas de decisión con posición:</b> cada k<sub>review</sub> barras desde la entrada (o la última revisión), salvo que antes ocurra "
     "stop, take-profit u horizonte H (H sigue siendo el tiempo máximo). k<sub>review</sub> ∈ {1, 6} lo elige la validación."),
    ("Información exógena W<sub>n+1</sub>",
     "Las barras OHLCV t<sub>n</sub>+1, …, t<sub>n+1</sub> (open, high, low, close, volumen) que ocurren entre dos épocas de decisión: una barra si el "
     "agente espera, hasta k<sub>revie​w</sub> barras si mantiene, la barra siguiente si cierra. El agente no las controla; el simulador las recorre al evaluar la transición."),
    ("Transición S<sub>n+1</sub> = S<super>M</super>(S<sub>n</sub>, x<sub>n</sub>, W<sub>n+1</sub>)",
     "<b>Una transición va de una época de decisión a la siguiente</b> (esperar una barra, un tramo de revisión de k<sub>review</sub> barras o el cierre), "
     "no de la apertura al cierre de una operación. Por componente: <b>R</b> cambia al abrir (p = ±1, P<super>e</super> = open de t+1, h = 0), al "
     "avanzar (h crece en las barras recorridas, E se marca a mercado, E<super>max</super> = max(E<super>max</super>, E)) y al cerrar (p = 0, "
     "E ← E + P&amp;L neto); <b>I</b> se recalcula con las barras ≤ t<sub>n+1</sub> y el normalizador del fold; <b>B</b> se actualiza barra a barra "
     "con el filtro de Kalman (μ̂, V) y la EWMA (σ̂).<br/>"
     "<b>Esperar (sin posición):</b> avanza a la siguiente barra disponible; R no cambia, se recalculan I y B; τ = horas de reloj transcurridas (más de 1 si "
     "hay un hueco de datos). <b>Mantener (con posición):</b> avanza hasta la siguiente época de revisión (k<sub>review</sub> barras) o hasta que "
     "ocurra stop, objetivo u horizonte; τ = horas de reloj hasta esa época. <b>Cerrar:</b> sale al open de la barra siguiente.<br/>"
     "<b>Abrir:</b> la decisión se toma al cierre de t y la entrada es al <b>open de t+1</b>. Se fijan stop L y objetivo U con "
     "σ<sub>H</sub> = σ̂<sub>t</sub>√H: en largo L = P<super>e</super>(1 − k<sub>sl</sub>σ<sub>H</sub>), U = P<super>e</super>(1 + "
     "k<sub>tp</sub>σ<sub>H</sub>); el corto es simétrico. Se recorren las barras t+1, t+2, … y la operación cierra en el <b>primero</b> de: "
     "stop (low ≤ L en largo), take-profit (high ≥ U), horizonte (close de la barra t+H). Se llena al nivel L o U; si la barra abre más allá "
     "del nivel (hueco de precio) se llena al open. Los toques dentro de la barra de entrada cuentan.<br/>"
     "<b>Ambigüedad intrabarra:</b> si L y U caen dentro del rango high–low de la misma barra, por defecto se ejecuta primero el stop "
     "(supuesto conservador). El parámetro <font name='DV-I'>tp_first</font> permite el supuesto contrario y la bitácora marca cuántas "
     "operaciones quedan afectadas (columna <font name='DV-I'>ambiguous</font>).<br/>"
     "<b>Horas faltantes:</b> no se inventan precios ni se reindexa. H se mide en <i>barras</i>; una operación puede cruzar un hueco de una "
     "sola hora (gap_h ≤ 2, como la barra de las 00:00 que falta cada día desde 2025-04-19) y no se abre si entre t+1 y t+H hay un hueco "
     "mayor (gap_h &gt; 2). τ y la duración se miden en horas de reloj, de modo que γ<super>τ</super> descuenta el tiempo real. Dentro de la "
     "hora faltante no se observan stop ni objetivo: si la barra siguiente abre más allá de un nivel se llena al open; un toque que se "
     "revirtió dentro de la hora faltante no se ve (optimista, sin cuantificar; se reporta el % de operaciones que cruzan una hora faltante). "
     "Para decidir si se puede abrir, el simulador mira si hay un hueco largo en las H barras siguientes: es información del futuro y su efecto "
     "se mide en la sección 9 (escenario «sin conocer huecos»).<br/>"
     "<b>Fin del segmento:</b> ninguna operación usa barras fuera de su segmento; abrir con t+H ≥ fin se convierte en esperar."),
    ("Contribución C(S<sub>n</sub>, x<sub>n</sub>, W) terminal",
     "Se paga al cierre: c<sub>n</sub> = 100 · [ log(E<sub>cierre</sub> / E<sub>apertura</sub>) − λ<sub>MAE</sub> · MAE<sub>n</sub> ], con "
     "c = 0 en toda época intermedia (esperar o mantener). E<sub>cierre</sub> ya descuenta 0.125% del nocional a la entrada y 0.125% del nocional a la salida. "
     "MAE<sub>n</sub> es la máxima excursión adversa durante la operación (fracción ≥ 0; incluye el extremo adverso de la barra de salida "
     "cuando sale por horizonte, take-profit o cierre, supuesto conservador). El agente aprende el valor de mantener por <i>bootstrapping</i> con γ<super>τ</super>. λ<sub>MAE</sub> ∈ {0, 0.5} se elige en validación."),
    ("Cómo se cumple la sección 3.3 (buffer semi-Markov)",
     "Cada transición guardada es (S<sub>n</sub>, x<sub>n</sub>, c<sub>n</sub>, S<sub>n+1</sub>, τ<sub>n</sub>): estado al abrir la época, acción, "
     "contribución (0 en las épocas intermedias y terminal al cerrar), estado al terminar la época y su duración real τ<sub>n</sub> en horas de reloj. "
     "Una operación que abre en la época n y cierra en la n+m deja m transiciones; su suma descontada Σ γ<super>τ</super> c es, en retorno, igual a una "
     "sola transición de apertura a cierre con γ elevado a la duración total y contribución terminal, que es lo que pide la sección 3.3. La diferencia "
     "es que el agente tiene además la opción de cerrar en cada época (con k<sub>review</sub> = H no hay revisiones y es exactamente una transición por "
     "operación). En DQN, <font name='DV-I'>SemiMarkovReplayBuffer</font> guarda τ desde <i>info</i> y entrega γ<super>τ</super>; en PPO, el GAE usa "
     "γ<super>τ</super>."),
    ("Objetivo",
     "max<sub>π</sub> E[ Σ<sub>n</sub> γ<super>(tₙ − t₀)</super> C(S<sub>n</sub>, X<super>π</super>(S<sub>n</sub>)) ] con "
     f"γ = {GAMMA} por hora (vida media ≈ 21 días); cada transición se descuenta con γ<super>τₙ</super>, es decir, en tiempo real."),
    ("Episodio y qué se pierde",
     f"<b>Entrenamiento:</b> ventana de {WINDOW} h (30 días) con inicio aleatorio dentro del train del fold; el capital reinicia en "
     f"{CAPITAL:,.0f} USDT; el episodio se trunca cuando ya no cabe una operación completa antes del fin de la ventana. "
     "<b>Validación y prueba:</b> un solo episodio continuo que cubre todo el periodo. <b>Se pierde:</b> capitalización y drawdown de más de "
     "30 días en entrenamiento, regímenes más largos que la ventana y las últimas H horas de cada segmento."),
]

ASSUMPTIONS = [
    ("D1, D3", "Cuatro acciones (plano/mantener, largo, corto, cerrar); con posición el agente revisa cada k<sub>review</sub> ∈ {1, 6} barras y el cierre se ejecuta al open de la barra siguiente; k<sub>review</sub> es un hiperparámetro (confirmado por el profesor). Tamaño fijo del 100% del capital."),
    ("Posición", "Largo y corto, sin apalancamiento (confirmado por el profesor) y sin costo de <i>funding</i>."),
    ("Transición (3.3), D7", f"Una transición va de una época de decisión a la siguiente (esperar una barra, revisión de k<sub>review</sub> barras o cierre), con contribución 0 en las épocas intermedias y terminal al cerrar; se descuenta con γ<super>τ</super>, τ en horas de reloj, γ = {GAMMA} por hora, en el buffer de DQN y en el GAE de PPO."),
    ("D2, D16, D30", "Decisión al cierre de t y entrada al open de t+1; la marca de tiempo del CSV es la apertura de la barra; toques en la barra de entrada cuentan; MAE conservador en la barra de salida."),
    ("D4, D17", "Episodio de 720 h con capital reiniciado; se deja de abrir a H horas del fin del segmento y el capital queda plano para las métricas."),
    ("D5, D6", "Stop/objetivo en múltiplos de σ̂√H; contribución terminal con λ·MAE."),
    ("D8", "Creencia: Kalman de nivel local sobre el retorno horario, con ruido de observación igual a la varianza EWMA."),
    ("D9", "PPO (<i>on-policy</i>) es el segundo algoritmo (confirmado por el profesor) y recorre la misma rejilla de 16 configuraciones que DQN, con 3 semillas, 4 folds y el mismo criterio. La ablación es una sensibilidad del entorno diseñado, en validación (confirmado por el profesor)."),
    ("D10, D19, D20", "Selección: mediana del Sharpe de validación entre semillas, desempate por menor drawdown; sin operaciones o con menos de 20 cuenta como Sharpe 0 (mínimo de 20 confirmado por el profesor)."),
    ("D11, D25", "Tasa libre 0; 365 días por año; alfa = retorno anualizado menos el del benchmark; cifra por fold = media de 3 semillas."),
    ("D12", "Regímenes por regla de reversión sobre el cierre diario con umbral 50% (con 20% BTC da decenas de tramos de ruido); se reportan ambos conteos."),
    ("D13", "Peores operaciones: de DQN, todas las semillas y folds."),
    ("D14", "<font name='DV-I'>main.py</font> completo y <font name='DV-I'>--quick</font>; el CSV de Canvas va en data/ y se usa tal cual (confirmado por el profesor); los modelos y resultados de cada corrida se versionan en artifacts/runs/ (pedido del profesor) y <font name='DV-I'>main.py</font> los reutiliza sin reentrenar."),
    ("D15, D18, D21", "Archivo con 75,588 filas (el PDF dice 75,558), duplicados, 43 marcas desfasadas y huecos; UTC; se cruza un hueco de 1 h, no uno mayor; para abrir, el simulador mira si hay un hueco largo en las H barras siguientes (información futura, efecto de signo ambiguo medido en la sección 9); r/√gap_h."),
    ("D22, D23", "Líneas base con el mismo gestor (horizonte, stop, objetivo); hiperparámetros del algoritmo fijos y búsqueda solo sobre el diseño del entorno; 130,000 decisiones por corrida."),
    ("D24", "La validación elige configuración y checkpoint (confirmado por el profesor); el Sharpe de validación queda optimista; en prueba se reportan todas las semillas."),
    ("D26", "Objetivo del análisis de variables: log-retorno a 24 h hacia adelante dentro del train de cada fold; ADF/KPSS sobre la serie diaria. El EDA descriptivo usa el train del fold 4 (2017-08 a 2024-12), que contiene la prueba de los folds 1 y 2; no alimenta ninguna decisión de esos folds."),
    ("D27, D28", "Retraso de una barra: observación y σ̂ de la barra anterior (el estado físico y el llenado no se retrasan); el control barra por barra llena al close de t (ligera ventaja)."),
    ("D29", "El fold 4 de prueba dura 115 días (ene-abr 2026); su retorno anualizado extrapola 4 meses."),
    ("D31", f"El {SP} (^GSPC diario de Yahoo Finance) se usa solo como benchmark, nunca en el estado; frecuencia diaria de calendario con relleno hacia adelante; 0.125% al entrar y al salir."),
    ("D32", "Estado «al entrar» (3.9): se reportan las variables de la barra donde el agente decidió (cierre de t); la entrada es una hora después, al open de t+1."),
    ("D33", "Régimen no visto (3.10): prueba sobre el año de prueba espejado (retornos horarios con signo invertido), con variables recalculadas de forma causal y el normalizador del fold."),
    ("D34, D38", "Costo de equilibrio (pregunta 6): P&amp;L bruto total / nocional total operado, por fold y juntando las 3 semillas; si el bruto ya es negativo, «pierde aun sin costos». Las tablas muestran además la mediana de los 4 folds."),
    ("D35", "Capacidad (3.10): participación = nocional / volumen horario mediano del segmento de prueba; impacto ≈ σ·√participación; participación mayor a 100% se considera inviable."),
    ("D36", "Control barra por barra solo en el fold 1, entrenado con los mismos pasos que el diseño elegido; 1 paso = 1 hora en el control y 1 época de decisión en el diseño propuesto."),
    ("D37", "H y el tiempo en posición se miden en barras; una operación puede cruzar un hueco de una hora y τ se mide en horas de reloj."),
    ("DSR", "Auditoría de la selección (sección 6): Deflated Sharpe Ratio con N = 16 configuraciones y N = 96 corridas (junta DQN y PPO), asimetría 0 y curtosis 3 porque no hay retornos diarios de validación guardados; no cambia ninguna decisión."),
    ("Costo estructural", "«Siempre largo» en prueba con el gestor y la configuración elegida por DQN en cada fold (cierre en H, stop y objetivo), contra comprar y mantener; margen bruto y costo por operación = P&amp;L bruto y costos / nocional operado. No cambia ninguna decisión."),
    ("Sensibilidad", "Reevaluar en prueba las mismas políticas congeladas bajo supuestos alternos (intrabarra, retraso, costos, huecos, espejo) no cambia ninguna decisión; no es volver a tocar la prueba."),
    ("Entregables", "Reporte, walkthrough y presentación en docs/ (no hay dashboard); alcance completo: secciones 3.1 a 3.11 y preguntas 1 a 7."),
]


def sec_resumen(d, A, folds):
    """Resumen ejecutivo con la tabla agente contra benchmarks."""
    d.h1("1. Resumen ejecutivo")
    d.p("Este reporte documenta un entorno Gymnasium semi-Markov para BTCUSDT horario (2017-08-17 a 2026-04-26), entrenado con Stable-Baselines3 "
        f"(DQN principal y PPO como segundo algoritmo) y evaluado con validación hacia adelante de 4 folds (train expansivo, validación de un año y "
        f"prueba del año siguiente), con costos de {COST * 100:.3f}% por lado dentro de la contribución y de la bitácora. El énfasis del laboratorio "
        "es el diseño del simulador y el rigor de la evaluación, no el algoritmo: cada decisión de diseño se respalda con una cifra propia de los "
        "folds de entrenamiento o validación (sección 5) y la prueba se toca una sola vez con todo congelado.")
    MS = A["metrics_summary"]
    if MS.empty:
        d.p("[Tabla no disponible: falta metrics_summary.csv]", "small")
    else:
        rows = [["Estrategia", "Retorno anual.", "Sharpe", "Máx. drawdown", "Alfa vs BTC", f"Alfa vs {SP}"]]
        for s, name in STRATS:
            std = lambda c: mval(MS, s, c, "std")
            rows.append([name, pm(mval(MS, s, "ann_return"), std("ann_return"), 1, True), pm(mval(MS, s, "sharpe"), std("sharpe")),
                         pm(mval(MS, s, "max_dd"), std("max_dd"), 1, True), pm(mval(MS, s, "alpha_btc"), std("alpha_btc"), 1, True),
                         pm(mval(MS, s, "alpha_spx"), std("alpha_spx"), 1, True)])
        d.p("<b>Prueba, media ± desviación entre los 4 folds</b> (cada fold = media de sus semillas; Sharpe sin tasa libre):")
        d.table(rows, [4.4 * cm, 2.6 * cm, 2.2 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm])
    d.interp("resumen")
    d.p(summary_cost(A))
    d.p(summary_dsr(A))


def sec_datos(d, A, df, tmp):
    """Calidad de datos: limpieza, tabla por segmento y horas faltantes por año."""
    d.h1("2. Datos y calidad")
    c = df.attrs["cleaning"]
    d.p(f"Fuente única: <font name='DV-I'>data/Binance_BTCUSDT_1h.csv</font> (CryptoDataDownload, Canvas). El archivo trae {c['raw_rows']:,} filas "
        f"(el PDF del laboratorio dice 75,558); se quitaron {c['duplicates_dropped']:,} duplicados exactos (la misma hora con el mismo OHLC; si "
        f"un duplicado trajera OHLC distinto el pipeline aborta), se redondearon a la hora {c['floored']} barras con marca de minutos (:28:14, "
        f"febrero de 2018) y quedaron <b>{c['rows']:,} barras</b>. Faltan <b>{c['missing_hours']:,} horas</b> entre la primera y la última. "
        "Las marcas se interpretan en UTC y son la <i>apertura</i> de la barra.")
    miss = fig_missing(df, tmp / "missing.png")
    big = int((df["gap_h"] > 2).sum())
    d.p("Desde 2025-04-19 el CSV no trae la barra de las 00:00 UTC <b>ningún día</b> (huecos de una hora) y además hay "
        f"{big} huecos largos (más de una hora faltante seguida; el mayor separa dos barras consecutivas por {int(df['gap_h'].max())} h). Un relleno hacia adelante inventaría barras planas, "
        "sin rango ni volumen, y llenados a precios que nunca existieron; por eso no se rellena. Regla única del simulador: una operación puede cruzar "
        "un hueco de una hora y no se abre si entre t+1 y t+H hay uno mayor. Regla anterior rechazada («no abrir si falta cualquier hora»): "
        "dejaba la prueba del fold 4 con 0% de horas operables.")
    d.figure(tmp / "missing.png", f"Horas faltantes por año ({', '.join(f'{y}: {v}' for y, v in miss.items() if v)}).", 12 * cm)
    Q = A["data_quality"]
    if not Q.empty:
        rows = [["Fold", "Segmento", "Barras", "Horas faltantes", "% barras donde se puede abrir (H=24)", "% sin contar fin de segmento (H=24)",
                 "% de «siempre largo» que cruza hora faltante (H=24)"]]
        rows += [[int(r.fold), r.segment, f"{int(r.bars):,}", f"{int(r.missing_hours):,}", nm(r.pct_bars_open_allowed_H24, 1),
                  nm(r.pct_open_allowed_excl_segment_end_H24, 1), nm(r.always_long_cross_gap_pct_H24, 1)] for r in Q.itertuples()]
        d.table(rows, [1.0 * cm, 2.0 * cm, 1.6 * cm, 2 * cm, 3.6 * cm, 3.4 * cm, 3.4 * cm])
        d.p("Fuente: <font name='DV-I'>data_quality.csv</font>. El % de horas operables excluye el fin del segmento porque ahí no cabe una operación completa (D17).", "small")
    d.p("Variables con hueco: las ventanas (24, 168 barras) abarcan más horas de reloj cuando hay un hueco (<i>shortcut</i> declarado) y el retorno de la "
        "barra posterior a una hora faltante abarca 2 horas, por lo que se divide entre √gap_h para que la volatilidad sea por hora (D21).")


def sec_eda(d, A, df, folds, tmp):
    """EDA y regímenes (pregunta 1) y evidencia de ACF/estacionariedad."""
    d.h1("3. EDA y regímenes (pregunta 1)")
    last = max(folds)
    tr = data.segment(df, last, "train")
    close_d = tr["close"].resample("D").last().dropna()
    R = A["regimes_train"]
    if R.empty:
        d.p("[Regímenes no disponibles: falta regimes_train.csv]", "small")
    else:
        R = R.assign(start=pd.to_datetime(R["start"]), end=pd.to_datetime(R["end"]))
        fig_regimes(close_d, R, tmp / "regimes.png")
        n20 = len(eda.regimes(close_d))
        d.p(f"El EDA completo (precio, distribución contra la normal, ACF, ADF/KPSS, estacionalidad intradía) está en <font name='DV-I'>btcusdt_eda.pdf</font> "
            f"y usa el train del fold {last} ({tr.index[0]:%Y-%m-%d} a {tr.index[-1]:%Y-%m-%d}). Regla de regímenes: reversión sobre el cierre diario; un tramo "
            f"cambia de signo cuando el precio cae (sube) {eda.REGIME_THRESHOLD:.0%} desde su máximo (mínimo). Con el umbral clásico de acciones (20%) BTC da "
            f"{n20} tramos (ruido, porque BTC es mucho más volátil que el índice); con {eda.REGIME_THRESHOLD:.0%} dan {len(R)} macro-regímenes. "
            "El umbral se eligió viendo solo el train y no afecta a la estrategia (D12).")
        rows = [["#", "Inicio", "Fin", "Días", "Tipo", "Retorno total", "Volatilidad anual.", "Máx. drawdown"]]
        rows += [[i + 1, f"{r.start:%Y-%m-%d}", f"{r.end:%Y-%m-%d}", (r.end - r.start).days, "alcista" if r.kind == "bull" else "bajista",
                  pc(r.total_return, 0), pc(r.ann_vol, 0), pc(r.max_dd, 0)] for i, r in enumerate(R.itertuples())]
        d.table(rows, [0.8 * cm, 2.3 * cm, 2.3 * cm, 1.3 * cm, 1.8 * cm, 2.6 * cm, 3 * cm, 2.8 * cm])
        d.figure(tmp / "regimes.png", "Precio diario con los regímenes sombreados.", 13 * cm)
    d.interp("regimenes")
    r = np.log(tr["close"]).diff().dropna()
    fig_acf(r, tmp / "acf.png")
    d.h2("Autocorrelación y estacionariedad de los trains")
    T = pd.DataFrame([train_tests(df, k) for k in folds])
    rows = [["Fold", "ACF(1) de r", "ACF(1) de |r|", "ACF(24) de |r|", "ADF p log-precio", "KPSS p log-precio", "ADF p retorno diario", "KPSS p retorno diario"]]
    rows += [[int(t.fold), nm(t.acf1_r, 3), nm(t.acf1_abs, 3), nm(t.acf24_abs, 3), nm(t.adf_p_logp, 3), nm(t.kpss_p_logp, 3), nm(t.adf_p_r, 3),
              nm(t.kpss_p_r, 3)] for t in T.itertuples()]
    d.table(rows, [1.1 * cm, 2 * cm, 2.1 * cm, 2.2 * cm, 2.3 * cm, 2.3 * cm, 2.4 * cm, 2.4 * cm])
    d.p("ADF (H<sub>0</sub>: raíz unitaria) y KPSS (H<sub>0</sub>: estacionaria; p acotado a [0.01, 0.10]) sobre la serie diaria; implementados en numpy "
        "(<font name='DV-I'>eda.adf</font>, <font name='DV-I'>eda.kpss</font>) porque statsmodels no instala en Windows ARM64.", "small")
    d.figure(tmp / "acf.png", f"ACF del retorno horario y de su valor absoluto en el train del fold {last}.", 12 * cm)
    d.interp("estado")


def sec_powell(d):
    """Formulación de Powell completa (sección 4 del diseño)."""
    d.h1("4. Formulación de Powell")
    d.p("Se sigue la notación de Powell: estado S<sub>t</sub> = (R<sub>t</sub>, I<sub>t</sub>, B<sub>t</sub>), decisión x<sub>n</sub> tomada por la política "
        "X<super>π</super>, información exógena W<sub>t+1</sub>, función de transición S<super>M</super> y contribución C.")
    for title, body in POWELL:
        d.h2(title)
        d.p(body)


def decision_rows(A, folds):
    """Filas de la tabla de decisiones (elección, alternativa rechazada y evidencia propia) con cifras de artifacts/."""
    C, CS, V = A["control_experiment"], A["control_train_stats"], pd.concat([A[f"val{k}"] for k in folds]) if folds else pd.DataFrame()
    FA = pd.concat([A[f"fa{k}"].assign(fold=k) for k in folds]) if folds else pd.DataFrame()
    cm_ = C.groupby("variant")[["sharpe", "total_return", "n_trades", "turnover", "costs_paid"]].mean() if not C.empty else pd.DataFrame()

    def cval(v, col, f=nm):
        return f(cm_.loc[v, col]) if v in cm_.index else "n/d"
    DS = A["decision_space_comparison"]
    ds = DS.groupby("design")[["sharpe", "total_return", "n_trades"]].mean() if not DS.empty else pd.DataFrame()
    ds_txt = "; ".join(f"<b>{k}</b>: Sharpe {nm(r.sharpe)}, retorno {pc(r.total_return)}, {nm(r.n_trades, 0)} operaciones" for k, r in ds.iterrows()) or "n/d"
    top = FA.groupby("feature")["mi"].mean().nlargest(3) if not FA.empty else pd.Series(dtype=float)
    acf = FA[FA["feature"] == "ret_1h"]["acf1"].mean() if not FA.empty else float("nan")
    selh = ", ".join(f"fold {k}: {A['selected'][str(k)]['dqn']['config']}" for k in folds if str(k) in A["selected"]) or "n/d"
    h_med = (V[V["env_kind"] == "trade"].assign(H=lambda x: x["config"].str.extract(r"H(\d+)")[0])
             .groupby(["algo", "H"])["sharpe"].median() if not V.empty else pd.Series(dtype=float))
    h_txt = "; ".join(f"{a.upper()} H={h}: {nm(v)}" for (a, h), v in h_med.items()) or "n/d"
    return [
        ["Contenido del estado", "14 variables causales (momentum, volatilidad, volumen, calendario, creencia de Kalman) + estado físico observado (posición, P&amp;L flotante, tiempo en posición, drawdown): 18 dimensiones.",
         "Ventana de 30 retornos crudos (como en la clase S18).",
         f"ACF(1) del retorno horario ≈ {nm(acf, 3)}; la información mutua más alta es de {', '.join(top.index) or 'n/d'} "
         f"(MI media {', '.join(nm(v, 3) for v in top.values) or 'n/d'}). <font name='DV-I'>feature_analysis_fold_k.csv</font>, sección 3."],
        ["Espacio de decisión", "Cuatro acciones: plano/mantener, largo, corto, cerrar; con posición se revisa cada k<sub>review</sub> ∈ {1, 6} barras; el gestor sigue cerrando por horizonte, stop o take-profit.",
         "Tres acciones sin cierre (una decisión por operación; el estado físico valía 0 en toda época de decisión) y barra por barra con posición objetivo.",
         f"Validación del fold 1, diseño de 3 acciones contra 4: {ds_txt}. <font name='DV-I'>decision_space_comparison.csv</font>. "
         f"Control barra por barra: {cval('control_barra', 'n_trades', lambda v: nm(v, 0))} operaciones y "
         f"{cval('control_barra', 'costs_paid', lambda v: nm(v, 0))} USDT en costos, contra {cval('terminal_720h', 'n_trades', lambda v: nm(v, 0))} "
         f"operaciones y {cval('terminal_720h', 'costs_paid', lambda v: nm(v, 0))} USDT del diseño elegido; mediana de |r| horario "
         f"{nm(CS['median_abs_r_hourly'].iloc[0] * 100 if not CS.empty else float('nan'), 3)} % contra un costo de ida y vuelta de "
         f"{nm(CS['round_trip_cost'].iloc[0] * 100 if not CS.empty else float('nan'), 2)} %. <font name='DV-I'>control_experiment.csv</font>, "
         "<font name='DV-I'>control_train_stats.csv</font>."],
        ["Episodio", f"Ventana de {WINDOW} h (30 días) con inicio aleatorio en el train; validación y prueba continuas.",
         "Episodio = todo el train (pocas trayectorias, dominado por 2017).",
         f"Sharpe de validación (fold 1): {cval('terminal_720h', 'sharpe')} con 720 h contra {cval('terminal_todo_train', 'sharpe')} con todo el train. "
         "<font name='DV-I'>control_experiment.csv</font>."],
        ["Periodo de tenencia y gestión", "H ∈ {24, 72} barras; k<sub>review</sub> ∈ {1, 6}; stop y objetivo en múltiplos de σ̂√H: (1.0, 1.5) y (2.0, 3.0).",
         "Stop y objetivo en % fijo del precio (la volatilidad cambia varias veces entre folds).",
         f"Elegida en validación: {selh}. Mediana del Sharpe de validación por horizonte: {h_txt}. <font name='DV-I'>validation_results_fold_k.csv</font>."],
        ["Contribución", "Terminal, pagada al cierre: 100·[log(E<sub>cierre</sub>/E<sub>apertura</sub>) − λ·MAE] neta de costos; λ ∈ {0, 0.5}.",
         "Por paso: 100·log-retorno horario del capital marcado a mercado, con costo en la barra del cambio.",
         f"La variante por paso (control, DQN, mismos pasos) en validación: Sharpe {cval('control_barra', 'sharpe')}, retorno "
         f"{cval('control_barra', 'total_return', pc)}, rotación {cval('control_barra', 'turnover', lambda v: nm(v, 1))}; la terminal: Sharpe "
         f"{cval('terminal_720h', 'sharpe')}, rotación {cval('terminal_720h', 'turnover', lambda v: nm(v, 1))}. "
         "<font name='DV-I'>control_experiment.csv</font>."],
    ]


def sec_decisiones(d, A, folds):
    """Tabla de decisiones con evidencia."""
    d.h1("5. Tabla de decisiones")
    d.p("Cada fila: la elección, la alternativa que se rechazó y el artefacto con la cifra propia que la respalda (calculada a partir de los CSV).")
    d.table([["Decisión", "Elección", "Alternativa rechazada", "Evidencia propia (artefacto y cifra)"]] + decision_rows(A, folds),
            [2.3 * cm, 4 * cm, 3.4 * cm, 7.3 * cm])
    DS = A["decision_space_comparison"]
    if not DS.empty:
        g = DS.groupby("design").agg(sh=("sharpe", "mean"), ret=("total_return", "mean"), nt=("n_trades", "mean"), dd=("max_dd", "mean"), n=("seed", "count"))
        d.table([["Diseño (validación, fold 1)", "Sharpe", "Retorno total", "Operaciones", "Máx. drawdown", "Semillas"]] +
                [[k, nm(r.sh), pc(r.ret), nm(r.nt, 0), pc(r.dd), int(r.n)] for k, r in g.iterrows()], [4.5 * cm, 2.2 * cm, 2.8 * cm, 2.5 * cm, 2.8 * cm, 2.2 * cm])
        d.p("Fuente: <font name='DV-I'>decision_space_comparison.csv</font> (media entre semillas): 3 acciones (alternativa rechazada) contra 4 acciones con k<sub>review</sub> = 1 y 6.", "small")


def sec_entrenamiento(d, A, folds):
    """Entrenamiento, rejilla y criterio de selección."""
    d.h1("6. Entrenamiento, rejilla y criterio de selección")
    M = A["run_metadata"]
    steps = int(M["num_timesteps"].max()) if not M.empty else None
    d.p("<b>Algoritmos.</b> DQN (principal, <i>off-policy</i>): <font name='DV-I'>SemiMarkovReplayBuffer</font> guarda τ desde <i>info</i> y entrega "
        "<font name='DV-I'>discounts</font> = γ<super>τ</super>, que SB3 2.9.2 ya usa en el objetivo. PPO (<i>on-policy</i>): "
        "<font name='DV-I'>SemiMarkovRolloutBuffer</font> y <font name='DV-I'>TauCallback</font> usan γ<super>τ</super> en δ y en el arrastre del GAE, y en el "
        "valor de arranque por truncamiento. Redes MLP [64, 64]; hiperparámetros fijos (DQN: tasa 1e-4, buffer 50,000, ε hasta 30% de los pasos; PPO: "
        "n_steps 1024, ent_coef 0.01) porque lo que se busca es el diseño del entorno. "
        f"Cada corrida entrena {nm(steps, 0) if steps else 'n/d'} decisiones, con semillas 0, 1 y 2 y checkpoint por <i>EvalCallback</i> en validación "
        "(10 evaluaciones; uso de validación declarado, D24).")
    d.p("<b>Antes de entrenar:</b> <font name='DV-I'>check_env</font> sin advertencias y líneas base con costos (aleatorio, siempre largo, siempre plano); "
        "<font name='DV-I'>main.py</font> se detiene si la media del aleatorio gana dinero en algún train, porque sería un error del simulador.")
    B = A["baselines"]
    if not B.empty:
        rows = [["Fold", "Segmento", "Estrategia", "Retorno total", "Sharpe", "Operaciones"]]
        rows += [[int(r.fold), r.segment, r.strategy, pc(r.total_return, 1), nm(r.sharpe), nm(r.n_trades, 0)] for r in B[B["segment"] == "train"].itertuples()]
        d.table(rows, [1.2 * cm, 2 * cm, 3.3 * cm, 3 * cm, 2 * cm, 2.5 * cm])
        d.p("Líneas base en train con el mismo gestor (config H=24, 1.0σ, 1.5σ, λ=0) y 0.125% por lado: fuente <font name='DV-I'>baselines.csv</font>.", "small")
    d.p("<b>Rejilla.</b> Dieciséis configuraciones del entorno × 3 semillas × 2 algoritmos × 4 folds (DQN y PPO recorren la misma rejilla), evaluadas en validación: "
        "H ∈ {24, 72}, (k<sub>sl</sub>, k<sub>tp</sub>) ∈ {(1.0, 1.5), (2.0, 3.0)}, λ<sub>MAE</sub> ∈ {0, 0.5}, k<sub>review</sub> ∈ {1, 6}. <b>Criterio fijado antes de correr:</b> "
        "mediana entre semillas del Sharpe de validación neto de costos; si un agente tiene menos de 20 operaciones (o ninguna) cuenta como Sharpe 0; el empate se rompe "
        "por menor drawdown máximo. Todo queda en <font name='DV-I'>validation_results_fold_k.csv</font>; la selección se congela en "
        "<font name='DV-I'>selected_configs.json</font> y solo ese archivo alimenta la prueba. Los modelos y resultados de cada corrida se versionan en "
        "<font name='DV-I'>artifacts/runs/</font>: <font name='DV-I'>python main.py</font> los reutiliza por caché y no reentrena.")
    for k in folds:
        V = A[f"val{k}"]
        V = V[V.get("env_kind", "trade") == "trade"] if "env_kind" in V else V
        g = V.groupby(["config", "algo"]).agg(sh=("sharpe", "median"), nt=("n_trades", "median"), sel=("selected", "max")).reset_index()
        rows = [["Configuración (fold %d)" % k, "DQN Sharpe (mediana)", "DQN ops", "PPO Sharpe (mediana)", "PPO ops", "Elegida"]]
        for cfg in sorted(g["config"].unique()):
            x = g[g["config"] == cfg].set_index("algo")
            get = lambda a, c: x.loc[a, c] if a in x.index else float("nan")
            mark = ", ".join(a.upper() for a in ("dqn", "ppo") if a in x.index and bool(x.loc[a, "sel"]))
            rows.append([cfg, nm(get("dqn", "sh")), nm(get("dqn", "nt"), 0), nm(get("ppo", "sh")), nm(get("ppo", "nt"), 0), mark or "—"])
        d.table(rows, [5 * cm, 2.7 * cm, 1.6 * cm, 2.7 * cm, 1.6 * cm, 1.8 * cm])
    d.p("Sharpe de validación optimista por el checkpoint (D24): sirve para comparar configuraciones, no como estimación fuera de muestra. "
        "No se usa VecNormalize: la normalización es externa (media y desviación del train del fold) y queda congelada en validación y prueba.", "small")
    d.interp("seleccion")
    sec_dsr(d, A)
    if M.empty:
        return
    r0 = M.iloc[0]
    d.p("<b>Metadatos de cada corrida</b> (<font name='DV-I'>run_metadata.csv</font>, %d corridas): Python %s, torch %s, Stable-Baselines3 %s, Gymnasium %s, "
        "numpy %s, pandas %s." % (len(M), r0["v_python"], r0["v_torch"], r0["v_stable-baselines3"], r0["v_gymnasium"], r0["v_numpy"], r0["v_pandas"]))


def sec_costo(d, A):
    """Costo estructural del gestor (pregunta 5), desde structural_cost.csv."""
    S = A["structural_cost"]
    d.h2("Costo estructural del gestor")
    if S.empty:
        d.p("[Tabla no disponible: falta structural_cost.csv]", "small")
        return
    d.p("El gestor cierra al llegar al horizonte H o al tocar stop u objetivo, y la política debe volver a entrar, pagando el costo de ida y vuelta. Para aislar ese efecto se corre "
        "«siempre largo» a través del gestor (con costos y la configuración elegida por DQN en cada fold) y se compara con comprar y mantener BTC; la diferencia es el <b>costo de reentrada</b>.")
    D = S[S["algo"] == "dqn"]
    rows = [["Fold", "Comprar y mantener", "Siempre largo (gestor)", "Costo de reentrada (pp)", "Operaciones siempre largo"]]
    for r in D.itertuples():
        rows.append([r.fold if str(r.fold) != "mean" else "media", pc(r.bh_return), pc(r.always_long_return), nm(100 * r.costo_reentrada_siempre_largo, 1),
                     nm(r.n_trades_always_long, 0)])
    d.table(rows, [1.6 * cm, 3.4 * cm, 3.8 * cm, 3.8 * cm, 3.8 * cm])
    rows = [["Fold", "Algo.", "Operaciones por semilla", "Costos (% del capital)", "Margen bruto (pb/op.)", "Costo (pb/op.)", "Retorno del agente"]]
    for r in S.itertuples():
        rows.append([r.fold if str(r.fold) != "mean" else "media", r.algo.upper(), nm(r.n_trades_agent, 0), nm(r.costs_pct_capital, 1), nm(r.gross_bp_per_trade, 1),
                     nm(r.cost_bp_per_trade, 1), pc(r.agent_return)])
    d.table(rows, [1.3 * cm, 1.3 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm, 2.3 * cm, 2.8 * cm])
    d.p("Fuente: <font name='DV-I'>structural_cost.csv</font> (margen bruto = P&L bruto / nocional operado; costo = costos / nocional operado).", "small")
    d.p(summary_cost(A))


def sec_dsr(d, A):
    """Auditoría del sesgo de selección con el Deflated Sharpe Ratio (Bailey y López de Prado, 2014), desde selection_audit.csv."""
    D = A["selection_audit"]
    d.h2("Auditoría del sesgo de selección (Deflated Sharpe Ratio)")
    if D.empty:
        d.p("[Tabla no disponible: falta selection_audit.csv]", "small")
        return
    d.p("Elegir la mejor de 16 configuraciones infla el Sharpe de validación aunque ninguna tenga ventaja. El <b>Deflated Sharpe Ratio</b> (DSR) es la "
        "probabilidad de que el Sharpe verdadero de la elegida supere el máximo que se esperaría por puro azar entre N pruebas independientes sin ventaja "
        "(E[máx] bajo la nula, con varianza 365/(T−1) para T días de validación). Se calcula con N = 16 (configuraciones) y con N = 96 (corridas: "
        "16 configuraciones × 3 semillas × 2 algoritmos, que junta DQN y PPO). Un DSR menor a 0.95 no permite descartar que la elegida sea suerte.")
    rows = [["Fold", "Algo.", "Sharpe val. elegida", "E[máx] azar N=16", "DSR N=16", "E[máx] azar N=96", "DSR N=96", "Sharpe prueba"]]
    for r in D.itertuples():
        rows.append([r.fold if str(r.fold) != "mean" else "media", r.algo.upper(), nm(r.val_sharpe_seleccionada), nm(r.emax_null_configs),
                     nm(r.dsr_vs_emax_configs), nm(r.emax_null_corridas), nm(r.dsr_vs_emax_corridas), nm(r.test_sharpe)])
    d.table(rows, [1.3 * cm, 1.3 * cm, 2.5 * cm, 2.4 * cm, 1.8 * cm, 2.4 * cm, 1.8 * cm, 2.2 * cm])
    d.p("Fuente: <font name='DV-I'>selection_audit.csv</font>; el Sharpe de prueba es el de <font name='DV-I'>metrics_summary.csv</font> (media del Sharpe por semilla).", "small")
    d.p(summary_dsr(A))
    c = lambda a, col: nm(cell(A, "selection_audit", "mean", a, col))
    d.p(f"<b>La validación distingue poco entre configuración y semilla.</b> La dispersión del Sharpe entre semillas ({c('dqn', 'sd_sharpe_entre_semillas')} en DQN y "
        f"{c('ppo', 'sd_sharpe_entre_semillas')} en PPO) es del mismo orden que la dispersión entre configuraciones ({c('dqn', 'sd_sharpe_entre_configs')} y "
        f"{c('ppo', 'sd_sharpe_entre_configs')}): cambiar de configuración mueve el Sharpe tanto como cambiar de semilla.")
    d.p("<b>Supuestos.</b> Asimetría 0 y curtosis 3 (normales): no hay retornos diarios de validación guardados, y con colas gordas el DSR real sería menor. "
        "N = 96 junta DQN y PPO, aunque son algoritmos distintos.", "small")


def sec_resultados(d, A, folds, art):
    """Resultados de prueba: tablas y curvas."""
    d.h1("7. Resultados de prueba")
    MS = A["metrics_summary"]
    if MS.empty:
        d.p("[Resultados no disponibles: falta metrics_summary.csv]", "small")
        return
    d.p("La prueba se corrió una vez, con la configuración y los modelos congelados. El capital es el marcado a mercado, llevado a capital diario de "
        "calendario (365 días por año); Sharpe y Sortino con tasa libre 0. Cada fold cuenta una cifra por agente (la media de sus 3 semillas, D25); la "
        "media y la desviación son entre folds. El fold 4 de prueba dura 115 días (D29): su retorno anualizado extrapola 4 meses.")
    cols = [("total_return", "Retorno total", True), ("ann_return", "Retorno anual.", True), ("ann_vol", "Volat. anual.", True),
            ("sharpe", "Sharpe", False), ("sortino", "Sortino", False), ("max_dd", "Máx. DD", True), ("calmar", "Calmar", False)]
    cols2 = [("hit_rate", "Hit rate", True), ("avg_duration_h", "Duración (h)", False), ("turnover", "Rotación", False), ("n_trades", "Operaciones", False),
             ("alpha_btc", "Alfa vs BTC", True), ("alpha_spx", f"Alfa vs {SP}", True)]
    for cs in (cols, cols2):
        rows = [["Estrategia"] + [c[1] for c in cs]]
        for s, name in STRATS:
            rows.append([name] + [pm(mval(MS, s, c), mval(MS, s, c, "std"), 1 if pct else 2, pct) for c, _, pct in cs])
        d.table(rows, [3.7 * cm] + [(17 - 3.7) / len(cs) * cm] * len(cs), 7)
    seeds = [s for s in ("dqn", "ppo") if not MS[MS["strategy"] == f"{s}_seed_std"].empty]
    if seeds:
        d.p("Dispersión entre semillas (desviación del Sharpe por fold): " + "; ".join(
            f"{s.upper()} " + ", ".join(f"fold {k}: {nm(mval(MS, s + '_seed_std', 'sharpe', k))}" for k in folds) for s in seeds) + ".", "small")
    rows = [["Sharpe en prueba"] + [f"Fold {k}" for k in folds]]
    rows += [[name] + [nm(mval(MS, s, "sharpe", k)) for k in folds] for s, name in STRATS]
    rows += [["Retorno total DQN"] + [pc(mval(MS, "dqn", "total_return", k)) for k in folds],
             ["Retorno total BTC"] + [pc(mval(MS, "btc_bh", "total_return", k)) for k in folds]]
    d.table(rows, [4.5 * cm] + [3 * cm] * len(folds))
    ER = A["exit_reasons"]
    if not ER.empty:
        g = ER.groupby(["reason", "algo"])["share"].mean().unstack("algo")
        d.table([["Razón de salida"] + [a.upper() for a in g.columns]] + [[r] + [pc(v, 1) for v in row] for r, row in g.iterrows()], [4 * cm] + [3 * cm] * len(g.columns))
        d.p("Reparto de las razones de salida en prueba (media entre folds; <font name='DV-I'>exit_reasons.csv</font>); «cierre» es la acción explícita del agente.", "small")
    d.p("Definiciones: hit rate = % de operaciones con P&amp;L neto mayor que 0; rotación = nocional operado (entrada + salida) / capital promedio, "
        "anualizada; duración = horas de reloj medias por operación; alfa = retorno anualizado menos el del benchmark sobre los mismos días.", "small")
    sig_table(d, A)
    d.interp("resultados")
    d.interp("folds")
    d.grid([art / f"equity_curves_test_fold_{k}.png" for k in folds], "Capital en prueba por fold: agente contra BTC y " + SP + " (0.125% por lado).")
    d.figure(art / "sharpe_test.png", "Sharpe en prueba por estrategia (media ± desviación entre folds).", 11 * cm)
    d.figure(art / "training_curves_fold_1.png", "Curvas de entrenamiento del fold 1 (recompensa por episodio contra pasos; ε y mejor checkpoint anotados). "
             "Las de los demás folds están en artifacts/.", 13 * cm)


def sec_trades(d, A, art):
    """Sección 3.9: peores operaciones, drawdown y correlación."""
    d.h1("8. Análisis de operaciones (3.9)")
    W = A["worst_trades"]
    d.h2("Las tres operaciones con mayor pérdida en prueba (DQN, todos los folds y semillas)")
    d.p("Las variables de estado son las de la barra donde el agente decidió abrir (cierre de t), no las de la barra de entrada (D32); <i>state_</i> es el estado físico en esa decisión y <i>state_close_</i> (si aparece) el de la decisión de cierre.", "small")
    if W.empty:
        d.p("[No disponible: falta worst_trades.csv]", "small")
    else:
        state = [c for c in W if c.startswith("state_")] + [c for c in data.FEATURES if c in W]
        for i, t in enumerate(W.head(3).itertuples(), 1):
            d.p(f"<b>Operación {i}</b> (fold {t.fold}, semilla {t.seed}): {t.side} · entrada {t.entry_time} a {nm(t.entry_price)} USDT · salida {t.exit_time} a "
                f"{nm(t.exit_price)} USDT por <b>{t.reason}</b> ({int(t.duration_h)} h) · P&amp;L bruto {nm(t.gross_pnl)}, costos {nm(t.costs)}, "
                f"<b>neto {nm(t.net_pnl)} USDT</b> · MAE {pc(t.mae, 2)} · ambigua: {'sí' if t.ambiguous else 'no'}.")
            row = W.iloc[i - 1]
            vs = [c for c in state if pd.notna(row[c])]  # state_close_* vacío cuando cierra el gestor (stop/TP/horizonte)
            half = (len(vs) + 1) // 2
            pairs = [[a, nm(row[a], 3), b, nm(row[b], 3) if b else ""] for a, b in zip(vs[:half], vs[half:] + [""])]
            d.table([["Variable", "Valor crudo", "Variable", "Valor crudo"]] + pairs, [4.2 * cm, 4.3 * cm, 4.2 * cm, 4.3 * cm], 7)
            d.interp(f"trade{i}")
    d.h2("Periodo del mayor drawdown")
    d.figure(art / "drawdown_episode.png", "Precio y operaciones del agente durante el periodo de su mayor drawdown en prueba (semilla de Sharpe mediano).", 14 * cm)
    d.interp("drawdown")
    d.h2("Correlación con BTC")
    Cr = A["correlation"]
    if not Cr.empty:
        extra = [(c, h) for c, h in (("beta_daily", "Beta diaria"), ("pct_long", "% largo"), ("pct_short", "% corto"), ("pct_flat", "% plano")) if c in Cr]
        d.table([["Fold", "Estrategia", "Corr. horaria", "Corr. diaria"] + [h for _, h in extra]] +
                [[int(r.fold), r.strategy, nm(r.hourly, 3), nm(r.daily, 3)] + [nm(getattr(r, c), 2) for c, _ in extra] for r in Cr.itertuples()],
                [1.2 * cm, 3.6 * cm, 2.2 * cm, 2.2 * cm] + [1.9 * cm] * len(extra))
        d.p("Fuente: <font name='DV-I'>correlation.csv</font>; rendimientos horarios y diarios del capital contra los de BTC en prueba.", "small")
    d.interp("correlacion")


def capacity_table(Cp):
    """capacity.csv promediado entre folds por nocional; «viable» solo si lo es en todos los folds."""
    return Cp.groupby("notional_usdt").agg(participation=("participation", "mean"), impact_frac=("impact_frac", "mean"), viable=("viable", "all"),
                                          participation_funds=("participation_funds", "mean"), impact_funds_frac=("impact_funds_frac", "mean"),
                                          viable_funds=("viable_funds", "all")).reset_index()


def sec_produccion(d, A):
    """Sección 3.10: fallas de producción con cifras."""
    d.h1("9. Fallas de producción (3.10)")
    S = A["sensitivity"]
    d.h2("Supuestos de ejecución")
    d.p("El simulador decide al cierre de la barra t y llena al <b>open de t+1</b>; stop y objetivo se llenan exactamente en su nivel (al open si la barra abre "
        "más allá), sin deslizamiento ni impacto y con el 100% del capital. En la realidad una orden de tamaño mueve el precio: con el modelo de raíz cuadrada "
        "(impacto ≈ σ·√participación del volumen horario mediano) se obtiene:")
    Cp = A["capacity"]
    if not Cp.empty:
        g = capacity_table(Cp)
        d.table([["Nocional (MUSD)", "% del volumen horario", "Impacto estimado", "Viable", "% del volumen con 50 fondos", "Impacto con 50 fondos", "Viable (50 fondos)"]] +
                [[nm(r.notional_usdt / 1e6, 0), pc(r.participation, 1), pc(r.impact_frac, 2), "sí" if r.viable else "no", pc(r.participation_funds, 0),
                  pc(r.impact_funds_frac, 1), "sí" if r.viable_funds else "no"] for r in g.itertuples()], [2.3 * cm, 2.6 * cm, 2.3 * cm, 1.6 * cm, 3.1 * cm, 2.7 * cm, 2.4 * cm])
        d.p("Fuente: <font name='DV-I'>capacity.csv</font> (media entre folds; volumen y σ del segmento de prueba; D35: participación mayor a 100% = inviable).", "small")
    d.interp("ejecucion")
    d.h2("Latencia, ambigüedad intrabarra y costos")
    if S.empty:
        d.p("[No disponible: falta sensitivity.csv]", "small")
    else:
        names = {"base": "Base", "tp_primero": "Take-profit primero (en lugar de stop)", "retraso_1_barra": "Datos retrasados una barra",
                 "costo_+5pb": "Costo +5 pb por lado", "costo_+10pb": "Costo +10 pb por lado", "costo_+25pb": "Costo +25 pb por lado",
                 **({"sin_conocer_huecos": "Sin conocer huecos futuros"} if (S["scenario"] == "sin_conocer_huecos").any() else {})}
        rows = [["Escenario"] + [f"{a.upper()} {c}" for a in ("dqn", "ppo") for c in ("Sharpe", "retorno", "ops.", "% amb.")]]
        for sc, nme in names.items():
            rows.append([nme] + [x for a in ("dqn", "ppo") for x in (nm(sens(A, a, sc, "sharpe")), pc(sens(A, a, sc, "total_return")),
                                                                      nm(sens(A, a, sc, "n_trades"), 0), nm(sens(A, a, sc, "ambiguous_pct"), 2))])
        rows.append(["Costo de equilibrio por lado (pb; mediana de los 4 folds; se cobran 12.5)"] + [x for a in ("dqn", "ppo") for x in (be_short(A, a), "", "", "")])
        d.table(rows, [4.6 * cm] + [1.5 * cm] * 8, 6.5)
        d.p("Costo de equilibrio por fold (D34, D38): " + "; ".join(f"{a.upper()}: {be_by_fold(A, a)}" for a in ("dqn", "ppo")) + ".", "small")
        d.p("Fuente: <font name='DV-I'>sensitivity.csv</font>, media entre folds. Son las <i>mismas</i> políticas congeladas reevaluadas en prueba bajo supuestos "
            "alternos: no se reentrena ni se elige nada con estos resultados (Apéndice A, «Sensibilidad»).", "small")
    gap_table(d, A)
    d.p("Una inferencia de 2 s deja el llenado en un open de t+1 que, para una barra horaria, es prácticamente el cierre de t; el retraso de <i>una barra</i> en los "
        "datos (observación y σ̂ de la barra anterior) sí cambia la señal, y es lo que mide el escenario correspondiente.")
    d.interp("latencia")
    d.h2("Capacidad y saturación")
    d.interp("capacidad")
    d.h2("Cambio de régimen")
    RP, RS, FD = A["regime_performance"], A["regime_stress"], A["feature_drift"]
    if not RP.empty:
        d.table([["Fold", "Inicio", "Fin", "Tipo", "BTC", "DQN", "PPO"]] +
                [[int(r.fold), r.start, r.end, "alcista" if r.kind == "bull" else "bajista", pc(r.btc_return, 1), pc(r.dqn_return, 1), pc(r.ppo_return, 1)]
                 for r in RP.itertuples()], [1.2 * cm, 2.6 * cm, 2.6 * cm, 2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm])
        d.p("Desempeño por régimen dentro de la prueba (<font name='DV-I'>regime_performance.csv</font>).", "small")
    if not RS.empty:
        d.table([["Fold", "Escenario", "Estrategia", "Retorno total", "Sharpe", "Operaciones"]] +
                [[int(r.fold), r.scenario, r.strategy, pc(r.total_return, 1), nm(r.sharpe), nm(r.n_trades, 0)] for r in RS.itertuples()],
                [1.2 * cm, 2.2 * cm, 2.5 * cm, 3 * cm, 2 * cm, 2.5 * cm])
        d.p("Prueba espejo (<font name='DV-I'>regime_stress.csv</font>): los mismos modelos congelados sobre la prueba con los retornos log negados, un mercado "
            "que no está en los datos de entrenamiento (D33).", "small")
    if not FD.empty:
        g = FD.groupby("feature")["ks"].mean().nlargest(5)
        d.p("Variables que más se desplazan entre train y prueba (estadístico KS medio, <font name='DV-I'>feature_drift.csv</font>): " +
            ", ".join(f"{f} ({nm(v, 2)})" for f, v in g.items()) + ".")
    d.interp("regimen_prod")


def sec_preguntas(d, A, df, folds):
    """Respuestas explícitas a las preguntas 1 a 7."""
    d.h1("10. Respuestas a las preguntas de la sección 4")
    MS, R = A["metrics_summary"], A["regimes_train"]
    last = max(folds)
    n20 = len(eda.regimes(data.segment(df, last, "train")["close"].resample("D").last().dropna()))
    d.h2("Pregunta 1. Regímenes del train")
    d.p(f"Se identifican <b>{len(R) if not R.empty else 'n/d'}</b> regímenes (alcista/bajista, umbral {eda.REGIME_THRESHOLD:.0%}; con 20% serían {n20}) en el train del fold "
        f"{last}, cada uno con fechas, retorno, volatilidad anualizada y drawdown máximo en la tabla de la sección 3.")
    d.interp("p1")
    T = pd.DataFrame([train_tests(df, k) for k in folds])
    d.h2("Pregunta 2. Por qué ese estado")
    d.p(f"ACF(1) del retorno horario entre folds: {rng(T['acf1_r'], 3)}; ACF(1) de |r|: {rng(T['acf1_abs'])} y ACF(24) de |r|: "
        f"{rng(T['acf24_abs'])} (agrupamiento de volatilidad y estacionalidad diaria). El log-precio no es estacionario (ADF p: {rng(T['adf_p_logp'])}; "
        f"KPSS p: {rng(T['kpss_p_logp'])}), el retorno sí (ADF p máximo {nm(T['adf_p_r'].max(), 3)}), por eso el estado usa retornos y distancias y no niveles. "
        "Variables de volatilidad y calendario porque |r| es persistente y tiene pico en 24 h; creencia de Kalman con incertidumbre explícita. "
        "<b>Alternativa rechazada:</b> una ventana de 30 retornos crudos (como en S18), que casi no tiene memoria lineal que explotar.")
    d.interp("p2")
    C = A["control_experiment"]
    cm_ = C.groupby("variant")[["sharpe", "n_trades", "turnover", "costs_paid"]].mean() if not C.empty else pd.DataFrame()
    d.h2("Pregunta 3. Contribución por paso o terminal")
    d.p("Terminal: se paga al cerrar la operación, cuando se conoce el resultado neto de costos. Experimento de control (validación del fold 1, DQN, mismos pasos y semillas): " +
        ("; ".join(f"<b>{v}</b>: {nm(r.n_trades, 0)} operaciones, rotación {nm(r.turnover, 1)}, costos {nm(r.costs_paid, 0)} USDT, Sharpe {nm(r.sharpe)}"
                   for v, r in cm_.iterrows()) if not cm_.empty else "n/d") + ".")
    d.interp("p3")
    d.h2("Pregunta 4. Variación entre folds")
    d.p("Sharpe de DQN por fold: " + ", ".join(f"fold {k}: {nm(mval(MS, 'dqn', 'sharpe', k))}" for k in folds) + "; BTC: " +
        ", ".join(f"fold {k}: {nm(mval(MS, 'btc_bh', 'sharpe', k))}" for k in folds) + ".")
    sh = {k: mval(MS, "dqn", "sharpe", k) for k in folds if pd.notna(mval(MS, "dqn", "sharpe", k))}
    if sh:
        d.p(f"El fold más débil de DQN por Sharpe es el <b>{min(sh, key=sh.get)}</b> ({nm(min(sh.values()))}).")
    d.interp("p4")
    sa = lambda a, col: nm(cell(A, "selection_audit", "mean", a, col))
    d.p("La auditoría de la sección 6 refuerza esta lectura: la dispersión del Sharpe de validación entre semillas es "
        f"{sa('dqn', 'sd_sharpe_entre_semillas')} en DQN y {sa('ppo', 'sd_sharpe_entre_semillas')} en PPO, "
        f"similar a la que hay entre configuraciones ({sa('dqn', 'sd_sharpe_entre_configs')} y {sa('ppo', 'sd_sharpe_entre_configs')}), "
        f"y el DSR medio es {sa('dqn', 'dsr_vs_emax_configs')} (DQN) y {sa('ppo', 'dsr_vs_emax_configs')} (PPO), lejos de 0.95.")
    d.h2("Pregunta 5. ¿Supera a BTC y al S&amp;P 500 después de costos?")
    d.p(f"Alfa anualizado medio de DQN: {pc(mval(MS, 'dqn', 'alpha_btc'), 1)} contra BTC y {pc(mval(MS, 'dqn', 'alpha_spx'), 1)} contra el {SP}; "
        f"de PPO: {pc(mval(MS, 'ppo', 'alpha_btc'), 1)} y {pc(mval(MS, 'ppo', 'alpha_spx'), 1)}. Aleatorio: Sharpe {nm(mval(MS, 'random', 'sharpe'))}.")
    d.interp("p5")
    sec_costo(d, A)
    d.h2("Pregunta 6. Sensibilidad a la resolución intrabarra y al retraso de una barra")
    d.p(f"DQN (media entre folds): Sharpe base {nm(sens(A, 'dqn', 'base', 'sharpe'))}; con take-profit primero {nm(sens(A, 'dqn', 'tp_primero', 'sharpe'))} "
        f"(operaciones ambiguas: {nm(sens(A, 'dqn', 'base', 'ambiguous_pct'), 2)} %); con datos retrasados una barra {nm(sens(A, 'dqn', 'retraso_1_barra', 'sharpe'))}. "
        f"PPO: {nm(sens(A, 'ppo', 'base', 'sharpe'))}, {nm(sens(A, 'ppo', 'tp_primero', 'sharpe'))} y {nm(sens(A, 'ppo', 'retraso_1_barra', 'sharpe'))}.")
    d.interp("p6")
    Ab = A["ablation"]
    d.h2("Pregunta 7. Ablación del entorno y segundo algoritmo")
    d.p("La ablación es una sensibilidad del entorno diseñado: en validación, 4 folds y 3 semillas, DQN con la configuración elegida de cada fold, quitando un "
        "componente a la vez: cada familia de variables, el estado físico observado, stop y take-profit, la acción de cerrar y el castigo λ·MAE.")
    if not Ab.empty and {"component_removed", "fold", "sharpe"} <= set(Ab):
        g = Ab.groupby("component_removed").agg(sh=("sharpe", "mean"), nt=("n_trades", "mean"))  # misma media que ablation.png
        ref = g.loc["ninguno", "sh"] if "ninguno" in g.index else float("nan")
        rows = [["Componente quitado", "Sharpe de validación (media entre folds y semillas)", "Δ contra el diseño completo", "Operaciones (media)"]]
        rows += [["ninguno (diseño completo)", nm(ref), "—", nm(g.loc["ninguno", "nt"], 0) if "ninguno" in g.index else "n/d"]]
        rows += [[ABLATION_LABELS.get(f, f), nm(r.sh), nm(r.sh - ref), nm(r.nt, 0)] for f, r in g.sort_values("sh").iterrows() if f != "ninguno"]
        d.table(rows, [4.6 * cm, 5.4 * cm, 3.6 * cm, 3 * cm])
        d.p("Fuente: <font name='DV-I'>ablation.csv</font>: evaluado en validación para no reusar la prueba. Sharpe vacío (sin operaciones) se omite de la media.", "small")
    d.p(f"PPO frente a DQN (misma rejilla de 16 configuraciones) en prueba (media entre folds): Sharpe {nm(mval(MS, 'ppo', 'sharpe'))} contra {nm(mval(MS, 'dqn', 'sharpe'))}; operaciones "
        f"{nm(mval(MS, 'ppo', 'n_trades'), 0)} contra {nm(mval(MS, 'dqn', 'n_trades'), 0)}.")
    d.interp("p7")


ABLATION_LABELS = {"momentum": "familia momentum", "volatility": "familia volatilidad", "volume": "familia volumen", "calendar": "familia calendario",
                   "belief": "familia creencia (Kalman)", "estado_fisico": "estado físico observado", "stops_tp": "stop y take-profit",
                   "cierre": "acción de cerrar (k<sub>review</sub> = H)", "lambda": "castigo λ·MAE (λ invertido: 0 ↔ 0.5)"}


def sec_advertencia(d, A):
    """Advertencia de interpretación obligatoria con la magnitud estimada."""
    d.h1("11. Advertencia de interpretación obligatoria")
    d.p("<b>El simulador modela la política y supone que el resto del sistema es gratuito, instantáneo y perfecto.</b> Es decir: llena al open de t+1 sin "
        "deslizamiento ni impacto, sin latencia de inferencia ni de datos, sin rechazos ni comisiones distintas de 0.125% por lado, sin <i>funding</i> en los "
        "cortos, con tamaño que no mueve el mercado y con una vela de OHLC suficiente para decidir el orden de stop y objetivo. La distancia con la operación "
        "real se estima así (DQN, media entre folds en prueba; PPO en la sección 9):")
    b, rt, tp, c10 = (sens(A, "dqn", s, "sharpe") for s in ("base", "retraso_1_barra", "tp_primero", "costo_+10pb"))
    r_b, r_c10 = sens(A, "dqn", "base", "total_return"), sens(A, "dqn", "costo_+10pb", "total_return")
    d.bullets([f"<b>Datos retrasados una barra:</b> el Sharpe pasa de {nm(b)} a {nm(rt)} (Δ = {nm(rt - b)}).",
               f"<b>Resolución intrabarra contraria (take-profit primero):</b> Sharpe {nm(tp)} (Δ = {nm(tp - b)}); operaciones ambiguas: "
               f"{nm(sens(A, 'dqn', 'base', 'ambiguous_pct'), 2)} %.",
               f"<b>Costo extra de 10 pb por lado:</b> el retorno total pasa de {pc(r_b)} a {pc(r_c10)} y el Sharpe de {nm(b)} a {nm(c10)}; costo de equilibrio por lado: "
               f"mediana de los 4 folds {be_short(A, 'dqn')} pb (el simulador cobra 12.5 pb; D34; por fold: {be_by_fold(A, 'dqn')}).",
               "<b>Capacidad:</b> participación e impacto de la tabla de la sección 9 (nocional de 1, 10 y 100 MUSD, y con 50 fondos).",
               f"<b>Conocimiento de huecos futuros:</b> {gap_txt(A)}.",
               "<b>Cambio de régimen:</b> prueba espejo y desempeño por régimen de la sección 9."])
    d.interp("advertencia")


def sec_limites(d, A):
    """Limitaciones conocidas y uso de IA."""
    d.h1("12. Limitaciones")
    d.bullets([
        "Con posición el agente solo revisa cada k<sub>review</sub> barras (1 o 6, elegido en validación); entre revisiones actúan stop, objetivo y horizonte, y el cierre explícito se ejecuta al open de la barra siguiente, con costo.",
        "El Sharpe de validación es optimista (checkpoint y selección usan la misma validación, D24); la prueba no interviene en ninguna decisión.",
        "Con una sola hora faltante el simulador no ve stop ni objetivo tocados y revertidos dentro de esa hora (optimista, sin cuantificar).",
        "Para abrir, el simulador sabe si viene un hueco largo en las H barras siguientes (D18). El efecto no tiene signo fijo: " + gap_txt(A) + ".",
        "La ablación y el control barra por barra se comparan contra la configuración elegida en esa misma validación: la referencia está sesgada a su favor.",
        "El retraso de una barra es parcial: retrasa la observación y σ̂, no el estado físico ni el llenado (D27).",
        "El EDA descriptivo usa el train del fold 4, que contiene la prueba de los folds 1 y 2 (D26); no alimenta ninguna decisión de esos folds.",
        "El Sharpe por fold es la media de los Sharpe de las semillas, no el de la curva media: en el fold 4 DQN tiene Sharpe positivo con retorno total negativo.",
        "El fold 4 de prueba dura 115 días; el retorno anualizado de ese fold es una extrapolación.",
        "El control barra por barra se corrió solo en el fold 1, llena al close de t (D28) y usa los mismos pasos que el diseño elegido, aunque 1 paso = 1 hora ahí (D36).",
        "No hay costo de <i>funding</i> para los cortos ni apalancamiento; el tamaño es fijo (100% del capital).",
        "Las cifras de capacidad son un modelo de impacto de raíz cuadrada con el volumen y la σ horaria de la prueba, no una simulación del libro de órdenes.",
        "El DSR supone asimetría 0 y curtosis 3 (no hay retornos diarios de validación guardados; con colas gordas sería menor) y su N = 96 junta DQN y PPO.",
        "El costo estructural describe este gestor (cierre en H, stop y objetivo con la configuración de DQN de cada fold; 0.125% por lado), no a cualquier política de «estar largo».",
        f"El benchmark del {SP} usa un dato externo (solo como benchmark, nunca en el estado) y su cobertura diaria no es comparable hora por hora con BTC.",
    ])
    d.h1("13. Conclusiones y trabajo futuro")
    d.bullets(["El simulador es causal, semi-Markov y con costos, y el aleatorio pierde.",
               "No hay ventaja demostrada: DQN no supera a BTC ni al S&P y ningún intervalo de su Sharpe excluye 0.",
               "La selección en validación no resiste el ajuste por múltiples pruebas: el DSR medio queda lejos de 0.95 (sección 6).",
               "En promedio, el gestor cuesta más que el margen por operación y ni «siempre largo» iguala a comprar y mantener (pregunta 5)."])
    d.h2("Trabajo futuro")
    d.p("<b>Siguiente paso (no ejecutado):</b> renovar la posición sin costo al llegar a H, operar solo largo y plano, y usar <i>volatility targeting</i> como línea base. "
        "Debe evaluarse con una prueba nueva fuera de muestra (mayo de 2026 en adelante), porque la prueba de 4 folds ya se vio y no puede volver a usarse para decidir.")
    d.h1("Apéndice A. Supuestos declarados")
    d.p("Decisiones del autor que el enunciado no fija; las marcadas «confirmado por el profesor» se validaron con él. La justificación y la "
        "evidencia de cada una están en las secciones del reporte.", "small")
    d.table([["Referencia", "Supuesto"]] + [list(a) for a in ASSUMPTIONS], [3.6 * cm, 13.4 * cm])
    d.h1("Apéndice B. Uso de asistencia de IA")
    d.p("Se usó asistencia de IA (Claude) en el diseño de la formulación, el código de los módulos y de las pruebas, la revisión adversarial y la redacción de los "
        "documentos. El autor revisó cada línea y puede explicarla (sección 6 del laboratorio).")


def build_report(path, A, df, tmp, art):
    """Arma y escribe reporte.pdf."""
    folds = folds_of(A)
    d = Doc()
    d.st += [Paragraph("Laboratorio 04: agente de aprendizaje por refuerzo semi-Markov para BTCUSDT", d.S["title"]),
             Paragraph("Microestructuras y Sistemas de Trading · ITESO · " + " · ".join(TEAM), d.S["body"]), Spacer(1, 6)]
    sec_resumen(d, A, folds)
    sec_datos(d, A, df, tmp)
    sec_eda(d, A, df, folds, tmp)
    sec_powell(d)
    sec_decisiones(d, A, folds)
    sec_entrenamiento(d, A, folds)
    sec_resultados(d, A, folds, art)
    sec_trades(d, A, art)
    sec_produccion(d, A)
    sec_preguntas(d, A, df, folds)
    sec_advertencia(d, A)
    sec_limites(d, A)
    return d.build(path, "Lab04 · Reporte")


# ---------------------------------------------------------------- walkthrough

FILES = [
    ("main.py", "Pipeline completo y reanudable: <font name='DV-I'>python main.py</font> (completo) o <font name='DV-I'>--quick</font> (humo en artifacts/quick/)."),
    ("code/data.py", "Carga y limpieza del CSV, variables causales, filtro de Kalman, normalizador por fold, definición de los folds."),
    ("code/env.py", "<font name='DV-I'>simulate_trade</font> (cierre de una operación), <font name='DV-I'>BTCTradingEnv</font> (semi-Markov) y <font name='DV-I'>BarControlEnv</font> (control)."),
    ("code/reward.py", "Contabilidad de una operación (<font name='DV-I'>trade_pnl</font>) y contribución terminal."),
    ("code/train.py", "Buffers con γ<super>τ</super>, entrenamiento por corrida con caché, rejilla de 16 configuraciones (DQN y PPO) en paralelo y criterio de selección."),
    ("code/evaluate.py", "Política sobre el entorno, líneas base, benchmarks, métricas y agregación."),
    ("code/plots.py", "Curvas de entrenamiento, de capital, drawdown y barras."),
    ("code/eda.py, code/adfvalues.py", "ACF, ADF, KPSS, regímenes y análisis de variables; tablas de MacKinnon (statsmodels no instala en ARM64)."),
    ("code/analysis.py", "Peores operaciones, mayor drawdown, correlación con BTC, capacidad, deriva de variables, prueba espejo; auditorías de selección (DSR) y costo estructural."),
    ("tests/", "Pruebas de pytest: {tests}."),
    ("data/", "CSV de Canvas y <font name='DV-I'>spx_daily.csv</font> (S&amp;P 500 solo para el benchmark)."),
    ("artifacts/", "CSV, PNG y PDF que genera <font name='DV-I'>main.py</font>; <font name='DV-I'>runs/</font> (modelos, result.json, metadata.json, monitor) se versiona para no reentrenar."),
    ("docs/", "<font name='DV-I'>build_docs.py</font> y los tres PDF generados desde artifacts/."),
]

STAGES = [
    "load_ohlcv + build_fold: limpieza, variables causales y normalizador por fold",
    "stage_normalizers / stage_data: normalizer_fold_k.csv, kalman_q.csv, data_quality.csv",
    "stage_eda: btcusdt_eda.pdf y feature_analysis_fold_k.csv (objetivo solo dentro del train)",
    "stage_baselines: check_env y líneas base; aborta si el aleatorio gana",
    "stage_grid: 16 configs × 3 semillas × 2 algoritmos × folds en 7 procesos (caché)",
    "stage_decision_space: 3 acciones contra 4 en validación del fold 1",
    "freeze: selected_configs.json (la selección se congela aquí)",
    "stage_episode_control: episodio 720 h contra todo el train y control barra por barra",
    "stage_ablation: DQN sin cada componente del entorno, en validación",
    "stage_test: única evaluación en prueba (bitácoras, curvas, metrics_summary.csv)",
    "stage_sensitivity + stage_regime_stress: mismas políticas, supuestos alternos",
    "stage_run_metadata: versiones y semillas de cada corrida en run_metadata.csv",
    "stage_analysis: peores operaciones, drawdown, correlación, capacidad, deriva",
    "stage_cost_audits: selection_audit.csv (DSR) y structural_cost.csv (costo del gestor)",
]

MODULES = [
    ("main.py", "run, stage_*, freeze, _test_fold",
     ["<b>Sin <font name='DV-I'>code/__init__.py</font>:</b> un paquete llamado <i>code</i> taparía el módulo <i>code</i> de la biblioteca estándar (lo usa <i>pdb</i>); "
      "<font name='DV-I'>main.py</font> y <font name='DV-I'>tests/conftest.py</font> agregan <font name='DV-I'>code/</font> a <font name='DV-I'>sys.path</font>.",
      "Todo bajo <font name='DV-I'>if __name__ == \"__main__\"</font>: en Windows los procesos se crean con <i>spawn</i> y reimportarían el script.",
      "<b>La prueba se toca una vez:</b> <font name='DV-I'>freeze</font> escribe <font name='DV-I'>selected_configs.json</font> y <font name='DV-I'>stage_test</font> solo lee ese archivo; "
      "los experimentos de sensibilidad reevalúan los mismos modelos sin elegir nada.",
      "<font name='DV-I'>--quick</font> escribe en <font name='DV-I'>artifacts/quick/</font> y nunca sobre los artefactos reales."]),
    ("code/data.py", "load_ohlcv, make_features, kalman_drift, fit_kalman_q, fit_normalizer, normalize, build_fold, forward_target",
     ["<b>Datos sin inventar:</b> duplicados exactos fuera, marcas redondeadas a la hora, <font name='DV-I'>gap_h</font> = horas desde la barra anterior. Nada se rellena.",
      "<b>Causalidad:</b> todas las variables usan ventanas que terminan en t, EWMA y Kalman hacia adelante; ninguna usa <font name='DV-I'>shift(-k)</font>. "
      "<font name='DV-I'>forward_target</font> es lo único que mira hacia adelante y solo lo usa el análisis de variables, dentro del train.",
      "<b>Retornos escalados por hueco:</b> el retorno tras una hora faltante se divide entre √gap_h para que σ̂ sea por hora (D21).",
      "<b>Normalizador por fold:</b> media y desviación (y la q del Kalman) salen solo del train; validación y prueba usan esas estadísticas congeladas; recorte a ±5.",
      "La marca de tiempo del CSV es la <i>apertura</i> de la barra (D30)."]),
    ("code/env.py", "simulate_trade, BTCTradingEnv (_can_open, step, _trade), BarControlEnv",
     ["<b>H en barras, τ en horas de reloj:</b> se puede cruzar un hueco de una hora, no uno mayor; <font name='DV-I'>_bad</font> es la suma acumulada de huecos largos, "
      "así que la consulta de «¿cabe una operación?» cuesta O(1).",
      "<b>Cuatro acciones:</b> plano/mantener, largo, corto, cerrar. Con posición el agente revisa cada <font name='DV-I'>k_review</font> barras (1 o 6); cerrar sale al open de la barra siguiente "
      "(razón <i>cierre</i>, con costo de salida). La contribución es 0 en los pasos intermedios y terminal al cerrar.",
      "<b>Una transición = de una época de decisión a la siguiente:</b> esperar avanza una barra, mantener avanza hasta k<sub>review</sub> barras "
      "(<font name='DV-I'>_advance</font>) y cerrar sale al open siguiente (<font name='DV-I'>_close_next_open</font>); <i>info[\"tau\"]</i> son las horas de reloj de esa época. "
      "En retorno, las épocas de una operación suman lo mismo que una transición de apertura a cierre (sección 3.3).",
      "<b>Estado físico observado:</b> posición, P&amp;L flotante (×10, recortado a ±5), tiempo en posición / H y drawdown; la observación tiene 18 dimensiones.",
      "<b>Llenado al open de t+1:</b> la decisión se toma al cierre de t; stop y objetivo se llenan en su nivel o al open si la barra abre más allá.",
      "<b>Stop primero:</b> si stop y objetivo caen en la misma barra gana el stop; <font name='DV-I'>tp_first</font> invierte el supuesto y la bitácora marca <font name='DV-I'>ambiguous</font>.",
      "<b>Acción inválida = esperar o mantener</b> (contada en <i>info</i>); el episodio se trunca cuando t + H ≥ fin del segmento.",
      "<b>Retraso de datos:</b> <font name='DV-I'>obs_delay</font> toma la observación y σ̂ de barras anteriores (experimento 3.10).",
      "<font name='DV-I'>BarControlEnv</font> solo existe para el experimento de control (recompensa por paso, llena al close de t)."]),
    ("code/reward.py", "trade_pnl, contribution",
     ["Los costos (0.125% del nocional a cada lado) entran en el P&amp;L neto, que es lo que usa la recompensa y la bitácora; la identidad contable "
      "(capital final = inicial + Σ P&amp;L neto) se prueba sobre estas funciones.",
      "La contribución es 100·[log(E<sub>cierre</sub>/E<sub>apertura</sub>) − λ·MAE]."]),
    ("code/train.py", "SemiMarkovReplayBuffer, SemiMarkovRolloutBuffer, TauCallback, train_one, run_many, select_config",
     ["<b>γ<super>τ</super> en DQN:</b> el buffer guarda τ desde <i>info</i> y devuelve <font name='DV-I'>discounts</font> = γ<super>τ</super>; SB3 2.9.2 ya usa ese campo, no se reescribe el algoritmo. "
      "τ es la duración de la época (el docstring dice «de la operación»: coinciden cuando k<sub>review</sub> = H).",
      "<b>γ<super>τ</super> en PPO:</b> <font name='DV-I'>TauCallback</font> pasa τ al rollout buffer antes de <i>add</i>; el GAE usa γ<super>τ</super> en δ y en el arrastre, y el valor de arranque "
      "por truncamiento también.",
      "<b>Rejilla:</b> 16 configuraciones (H, stop/objetivo, λ, <font name='DV-I'>k_review</font>) para DQN y para PPO, 3 semillas por fold; la selección es independiente por algoritmo.",
      "<b>Regla de selección:</b> mediana del Sharpe entre semillas; con menos de <font name='DV-I'>MIN_TRADES_SELECT</font> = 20 operaciones (o sin operar) cuenta como Sharpe 0; empate por menor drawdown.",
      "<b>Firma de caché:</b> cada corrida guarda <font name='DV-I'>result.json</font> con una firma del trabajo y de una versión de datos y código (sin diferencias CRLF/LF); si algo cambia se reentrena en lugar de reutilizar. <font name='DV-I'>artifacts/runs/</font> está versionado, así que un clon no reentrena.",
      "Un proceso por corrida con <font name='DV-I'>torch.set_num_threads(1)</font> y hasta 7 procesos."]),
    ("code/evaluate.py", "run_policy, make_random, buy_and_hold, spx_equity, daily, metrics, aggregate",
     ["<b>Métricas ancladas en CAPITAL:</b> el capital diario se antepone con CAPITAL el día previo, para que costos y primer día cuenten (<font name='DV-I'>_anchor</font>).",
      "<b>Días de calendario:</b> el capital es el del último valor del día con relleno hacia adelante, y se anualiza con 365; así los huecos de BTC y los fines de semana del S&amp;P no distorsionan.",
      "El alfa exige un benchmark que sea curva de capital (no precios crudos) y se calcula sobre los mismos días.",
      "La curva de la estrategia se extiende plana hasta el último timestamp del segmento (las últimas H barras no se operan)."]),
    ("code/eda.py y analysis.py", "regimes, feature_analysis, build_eda_pdf; worst_trades, capacity, feature_drift, mirror_ohlcv; expected_max_sharpe, psr, selection_audit, reentry_cost, structural_cost, write_cost_audits",
     ["ADF y KPSS en numpy con las tablas de MacKinnon y Kwiatkowski (statsmodels no instala en ARM64).",
      "El objetivo del análisis de variables se calcula <i>dentro</i> del slice del train para no cruzar el fin del train.",
      "Los regímenes usan una regla de reversión de 50% (con 20% salen decenas de tramos); la prueba espejo niega los retornos log de la prueba.",
      "<b>Auditorías (<font name='DV-I'>stage_cost_audits</font> en <font name='DV-I'>main.py</font>):</b> corre al final, solo lee artefactos ya escritos y se salta limpio si faltan; "
      "<font name='DV-I'>write_cost_audits</font> escribe <font name='DV-I'>selection_audit.csv</font> y <font name='DV-I'>structural_cost.csv</font>.",
      "<font name='DV-I'>expected_max_sharpe</font> y <font name='DV-I'>psr</font> dan el máximo esperado por azar y el Deflated Sharpe Ratio de la configuración elegida (asimetría 0 y curtosis 3 por falta de retornos diarios guardados); "
      "<font name='DV-I'>reentry_cost</font> es comprar y mantener menos «siempre largo» a través del gestor.",
      "<font name='DV-I'>build_docs.py</font> lee ambos CSV: ninguna de sus cifras se escribe a mano."]),
]


def stage_diagram():
    """Diagrama del flujo de main.py: dos columnas de cajas con flechas."""
    w, h, bw, bh, gap = 520, 360, 250, 40, 10
    dr = Drawing(w, h)
    for i, label in enumerate(STAGES):
        col, row = divmod(i, 7)
        x, y = col * (bw + 20) + 5, h - 10 - (row + 1) * bh - row * gap
        dr.add(Rect(x, y, bw, bh, fillColor=GREY if i not in (6, 9) else colors.HexColor("#cfe3f4"), strokeColor=DARK, strokeWidth=0.6))
        for n, line in enumerate(textwrap.wrap(f"{i + 1}. {label}", 50)):
            dr.add(String(x + 4, y + bh - 13 - 9 * n, line, fontName="DV", fontSize=6.8, fillColor=DARK))
        if row < 6 and i + 1 < len(STAGES):
            dr.add(Line(x + bw / 2, y, x + bw / 2, y - gap, strokeColor=DARK, strokeWidth=0.8))
            dr.add(Polygon([x + bw / 2 - 3, y - gap + 4, x + bw / 2 + 3, y - gap + 4, x + bw / 2, y - gap], fillColor=DARK))
    return dr


def build_walkthrough(path):
    """Arma y escribe walkthrough.pdf: mapa de archivos, flujo de main.py y decisiones no evidentes por módulo."""
    d = Doc()
    d.st += [Paragraph("Walkthrough del código: Laboratorio 04", d.S["title"]),
             Paragraph("Estructura, flujo de <font name='DV-I'>main.py</font> y decisiones no evidentes. " + " · ".join(TEAM), d.S["body"])]
    tests = ", ".join(sorted(p.name for p in (ROOT / "tests").glob("test_*.py")))
    d.h1("1. Mapa de archivos")
    d.table([["Ruta", "Contenido"]] + [[a, b.replace("{tests}", tests)] for a, b in FILES], [4 * cm, 13 * cm], 8)
    d.st.append(CondPageBreak(9 * cm))
    d.h1("2. Flujo de main.py")
    d.p("<font name='DV-I'>python main.py</font> corre todo con semillas fijas (0, 1, 2) y es reanudable por la caché de cada corrida. Las etapas en orden "
        "(en azul, los dos puntos donde se congela una decisión):")
    d.st += [stage_diagram(), Spacer(1, 6)]
    d.p("<b>Reproducción sin reentrenar:</b> los modelos y resultados de cada corrida están versionados en <font name='DV-I'>artifacts/runs/</font> con rutas relativas; la firma de caché "
        "ignora diferencias de fin de línea (CRLF/LF), así que un clon reutiliza los modelos y <font name='DV-I'>python main.py</font> no reentrena. El CSV de Canvas se usa tal cual, con las reglas de "
        "limpieza y huecos descritas.")
    d.p("Reglas del flujo: el normalizador y la q del Kalman salen solo del train de cada fold; el entrenamiento y la selección usan solo validación; la prueba se evalúa "
        "después de congelar la selección y solo lee <font name='DV-I'>selected_configs.json</font>.")
    d.h1("3. Módulos, funciones clave y decisiones no evidentes")
    for name, funcs, notes in MODULES:
        d.h2(f"{name}")
        d.p(f"<b>Funciones clave:</b> <font name='DV-I'>{funcs}</font>", "small")
        d.bullets(notes)
    d.h1("4. Pruebas")
    d.p("Las cuatro pruebas obligatorias: <font name='DV-I'>check_env</font> sin advertencias (<font name='DV-I'>warnings.simplefilter('error')</font>), causalidad (la observación "
        "con datos hasta i es igual a la de la serie completa), operación de referencia calculada a mano (take-profit, stop con ambigüedad que gana el stop, "
        "horizonte; también un caso corto) e identidad contable (capital final = inicial + Σ P&amp;L neto). Se suman pruebas de huecos (bloqueo de apertura y τ de esperar), fin de "
        "segmento, normalizador solo con train, buffer γ<super>τ</super>, GAE y métricas con días de calendario. Se corren con <font name='DV-I'>python -m pytest -q</font>.")
    return d.build(path, "Lab04 · Walkthrough")


# ---------------------------------------------------------------- presentación (16:9, canvas)

SW, SH, MARGIN = 960, 540, 40


def para(markup, size=20, bold=False, color=DARK):
    """Párrafo de diapositiva."""
    return Paragraph(esc(markup), ParagraphStyle("s", fontName="DV-B" if bold else "DV", fontSize=size, leading=size * 1.25, textColor=color))


def draw_flow(c, flow, x, ytop, w):
    """Dibuja párrafos apilados desde ytop hacia abajo; devuelve el y final. Falla si no caben (rótulo de desborde)."""
    y = ytop
    for f in flow:
        _, h = f.wrap(w, 10_000)
        y -= h
        if y < 40:
            raise ValueError(f"texto de diapositiva desborda: {f.text[:60] if hasattr(f, 'text') else ''}")
        f.drawOn(c, x, y)
        y -= 8
    return y


def draw_image(c, path, x, y, w, h):
    """Imagen escalada para caber en la caja (x, y, w, h) sin deformarla; avisa si falta."""
    if not Path(path).exists():
        draw_flow(c, [para(f"[Figura no disponible: {Path(path).name}]", 20)], x, y + h, w)
        return
    iw, ih = ImageReader(str(path)).getSize()
    s = min(w / iw, h / ih)
    c.drawImage(str(path), x + (w - iw * s) / 2, y + (h - ih * s) / 2, iw * s, ih * s)


def label(c, text, x, y, right=False):
    """Rótulo de 20 pt en un diagrama."""
    c.setFillColor(DARK)
    c.setFont("DV", 20)
    (c.drawRightString if right else c.drawString)(x, y, text)


def diagram_trade(c, x, y, w, h):
    """Línea de tiempo de una operación: decisión, entrada, objetivo U, stop L y horizonte."""
    xd, xe, xh, ym = x + 30, x + 250, x + w - 60, y + h / 2
    c.setLineWidth(2)
    c.setStrokeColor(DARK)
    c.line(x, ym, x + w, ym)
    c.setStrokeColor(colors.HexColor("#444444"))
    c.setLineWidth(3)
    pts = [(xe, ym), (xe + 90, ym + 35), (xe + 180, ym - 25), (xe + 270, ym + 45), (xe + 360, ym + 5), (xh, ym + 20)]
    p = c.beginPath()
    p.moveTo(*pts[0])
    for q in pts[1:]:
        p.lineTo(*q)
    c.drawPath(p, stroke=1, fill=0)
    c.setLineWidth(2)
    c.setDash(7, 5)
    c.setStrokeColor(colors.HexColor("#2e8b57"))
    c.line(xe, ym + 70, xh, ym + 70)
    c.setStrokeColor(colors.HexColor("#c0392b"))
    c.line(xe, ym - 70, xh, ym - 70)
    c.setStrokeColor(DARK)
    for xv in (xd, xe, xh):
        c.line(xv, y, xv, y + h)
    c.setDash()
    label(c, "U (objetivo)", xe + 10, ym + 76)
    label(c, "L (stop)", xe + 10, ym - 98)
    label(c, "decisión (cierre de t)", xd + 8, y + h - 22)
    label(c, "entrada: open t+1", xe + 8, y + 4)
    label(c, "horizonte t+H", xh - 8, y + h - 22, right=True)


def slide(c, n, title, bullets=(), fig=None, table=None, interp=None, draw=None, lw=360):
    """Una diapositiva: título, viñetas, una figura, tabla o diagrama, y el bloque de interpretación."""
    c.setFillColor(colors.white)
    c.rect(0, 0, SW, SH, fill=1, stroke=0)
    c.setFillColor(ACCENT)
    c.rect(0, SH - 8, SW, 8, fill=1, stroke=0)
    y = draw_flow(c, [para(title, 28, True)], MARGIN, SH - 24, SW - 2 * MARGIN) - 4
    left_w = lw if fig is not None else SW - 2 * MARGIN
    flow = [Paragraph(esc(b), ParagraphStyle("b", fontName="DV", fontSize=20, leading=25, textColor=DARK, leftIndent=18, bulletIndent=0, bulletFontSize=20),
                      bulletText="•") for b in bullets]
    y_text = draw_flow(c, flow, MARGIN, y, left_w)
    if interp:
        flow_i = [Paragraph(esc(INTERP[interp]), ParagraphStyle("t", fontName="DV", fontSize=20, leading=25, textColor=DARK,
                                                           backColor=colors.HexColor("#fff3cd") if INTERP[interp].startswith("[INT") else None,
                                                           borderPadding=4))]
        y_text = draw_flow(c, flow_i, MARGIN, y_text - 4, left_w)
    if fig is not None:
        draw_image(c, fig, MARGIN + left_w + 20, 50, SW - 2 * MARGIN - left_w - 20, y - 50)
    if draw is not None:
        draw(c, MARGIN, 40, SW - 2 * MARGIN, y_text - 50)
    if table is not None:
        rows, widths = table
        t = Table([[para(str(x), 20, i == 0) for x in r] for i, r in enumerate(rows)], colWidths=widths)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), GREY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        _, th = t.wrap(SW, SH)
        if y_text - th < 30:
            raise ValueError(f"tabla de la diapositiva {n} desborda ({th:.0f} pt)")
        t.drawOn(c, MARGIN, y_text - th - 4)
    if n is not None:  # la diapositiva de cierre no lleva número (no cuenta entre las 14)
        c.setFont("DV", 14)
        c.setFillColor(colors.grey)
        c.drawRightString(SW - MARGIN, 14, str(n))
    c.showPage()


def rep_fold(A):
    """Fold más representativo: el de Sharpe mediano de DQN en prueba (primero disponible si no hay)."""
    MS, fl = A["metrics_summary"], folds_of(A)
    if not fl:
        return 1
    sh = sorted((np.nan_to_num(mval(MS, "dqn", "sharpe", k), nan=-9), k) for k in fl)
    return sh[len(sh) // 2][1]


def build_deck(path, A, df, tmp, art):
    """Arma y escribe presentacion.pdf (16:9): portada, 14 diapositivas y cierre."""
    MS, folds = A["metrics_summary"], folds_of(A)
    last = max(folds)
    c = canvas.Canvas(str(path), pagesize=(SW, SH))
    c.setTitle("Lab04 · Presentación")
    c.setAuthor(", ".join(TEAM))
    c.setFillColor(DARK)
    c.rect(0, 0, SW, SH, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("DV-B", 38)
    c.drawString(60, 380, "Agente de RL semi-Markov")
    c.drawString(60, 330, "para BTCUSDT")
    c.setFont("DV", 22)
    c.drawString(60, 270, "El foco es el simulador y el rigor de la evaluación, no el algoritmo")
    c.setFont("DV", 20)
    for i, t in enumerate(TEAM):
        c.drawString(60, 190 - 30 * i, t)
    c.setFont("DV", 18)
    c.drawString(60, 60, "Microestructuras y Sistemas de Trading · ITESO · Laboratorio 04")
    c.showPage()
    sd = lambda s, col: mval(MS, s, col)
    # 1
    slide(c, 1, "El agente decide en cada época y no supera a los benchmarks",
          ["En cada época de decisión: plano, abrir largo o corto; con posición, mantener o cerrar cada k_review barras",
           "Costo de 0.125% por lado; prueba tocada una sola vez"],
          table=([["Prueba, media entre folds", "Retorno anual.", "Sharpe"]] +
                 [[n, pc(sd(s, "ann_return"), 1), nm(sd(s, "sharpe"))] for s, n in (("dqn", "DQN"), ("btc_bh", "BTC comprar y mantener"), ("spx_bh", "S&P 500"))],
                 [450, 220, 210]), interp="s1")
    # 2
    cl = df.attrs["cleaning"]
    slide(c, 2, "Los datos tienen huecos y no se inventan precios",
          [f"{cl['raw_rows']:,} filas → {cl['rows']:,} barras (se quitan {cl['duplicates_dropped']} duplicados)", "Desde abr-2025 falta la barra de 00:00 cada día",
           "Se cruza un hueco de 1 h; uno mayor bloquea abrir"], fig=tmp / "missing.png")
    # 3
    R = A["regimes_train"]
    slide(c, 3, f"Regímenes del train: {len(R) if not R.empty else 'n/d'} tramos alcistas y bajistas",
          [f"Reversión de {eda.REGIME_THRESHOLD:.0%} sobre el cierre diario", "Cada tramo: fechas, retorno, volatilidad y drawdown"], fig=tmp / "regimes.png", interp="s3")
    # 4
    T = pd.DataFrame([train_tests(df, k) for k in folds])
    FA = pd.concat([A[f"fa{k}"] for k in folds]) if folds else pd.DataFrame()
    top = FA.groupby("feature")["mi"].mean().idxmax() if not FA.empty else "n/d"
    slide(c, 4, "El estado se sustenta en la ACF y en la estacionariedad",
          [f"ACF(1) de r ≈ {nm(T['acf1_r'].mean(), 3)}; de |r| ≈ {nm(T['acf1_abs'].mean(), 2)}", f"Log-precio no estacionario: ADF p ≈ {nm(T['adf_p_logp'].mean(), 2)}",
           f"Mayor información mutua: {top}", "Rechazado: ventana de 30 retornos crudos"], fig=tmp / "acf.png", interp="s4")
    # 5
    slide(c, 5, "Formulación de Powell completa",
          ["S<sub>n</sub> = (R, I, B): R = (posición, P&amp;L flotante, tiempo/H, drawdown); I = 14 variables causales normalizadas con el train; "
           "B = (μ̂, V) del Kalman y σ̂ EWMA",
           "x<sub>n</sub> ∈ {plano/mantener, largo, corto, cerrar}; inválida → esperar o mantener",
           "W<sub>n+1</sub> = barras OHLCV de t<sub>n</sub>+1 a t<sub>n+1</sub>; S<sub>n+1</sub> = S<super>M</super>(S<sub>n</sub>, x<sub>n</sub>, W<sub>n+1</sub>): "
           "R por la operación, I y B recalculadas causalmente",
           "C = 100·[log(E<sub>cierre</sub>/E<sub>apertura</sub>) − λ·MAE] al cerrar; 0 en épocas intermedias",
           f"Objetivo: max<sub>π</sub> E[Σ<sub>n</sub> γ<super>(tₙ − t₀)</super> C<sub>n</sub>], γ = {GAMMA} por hora (τ en horas de reloj)"])
    # 6
    amb = sens(A, "dqn", "base", "ambiguous_pct")
    slide(c, 6, "Una transición va de una época de decisión a la siguiente (τ horas reales)",
          ["Esperar: 1 barra; mantener: hasta k_review barras; cerrar: open siguiente", "c = 0 en épocas intermedias; terminal al cerrar (stop, objetivo, horizonte o agente)",
           "Buffer: (S, x, c, S', τ) con γ<super>τ</super>; en retorno equivale a apertura → cierre",
           f"Stop y objetivo en la misma barra: gana el stop; ambiguas: {nm(amb, 2)} %"], draw=diagram_trade)
    # 7
    Cc = A["control_experiment"]
    cm_ = Cc.groupby("variant")[["n_trades", "costs_paid"]].mean() if not Cc.empty else pd.DataFrame()
    g = lambda v, col: nm(cm_.loc[v, col], 0) if v in cm_.index else "n/d"
    ctrl_png = art / "control_experiment.png"
    if not Cc.empty:
        ctrl_png = tmp / "control_slide.png"
        fig_hbars(Cc, "sharpe", "variant", {"terminal_720h": "terminal, 720 h", "terminal_todo_train": "terminal, todo el train",
                                             "control_barra": "por paso, barra a barra"},
                  "Validación, fold 1", "Sharpe (media ± desv. entre semillas)", ctrl_png)
    slide(c, 7, "La recompensa terminal evita pagar costos por rotar",
          [f"Barra por barra: {g('control_barra', 'n_trades')} operaciones, {g('control_barra', 'costs_paid')} USDT en costos",
           f"Terminal: {g('terminal_720h', 'n_trades')} operaciones, {g('terminal_720h', 'costs_paid')} USDT"], fig=ctrl_png, interp="s7")
    # 8
    sel = A["selected"]
    Hs = sorted({sel.get(str(k), {}).get("ppo", {}).get("cfg", {}).get("H") for k in folds} - {None})
    fig_groups([f"fold {k}" for k in folds], {"validación (mediana elegida)": [val_median(A, k) for k in folds],
                                             "prueba": [mval(MS, "dqn", "sharpe", k) for k in folds]},
               "DQN: Sharpe en validación y en prueba", "Sharpe", tmp / "val_test.png")
    sa_ = lambda a, col: cell(A, "selection_audit", "mean", a, col)
    slide(c, 8, "La selección en validación no se distingue del azar",
          ["16 configs × 3 semillas × 2 algoritmos × 4 folds; la prueba se toca una vez",
           f"Sharpe de validación elegido: {nm(sa_('dqn', 'val_sharpe_seleccionada'))}; máximo por azar: {nm(sa_('dqn', 'emax_null_configs'))} (N=16), {nm(sa_('dqn', 'emax_null_corridas'))} (N=96)",
           f"DSR medio {nm(sa_('dqn', 'dsr_vs_emax_configs'))} (DQN) y {nm(sa_('ppo', 'dsr_vs_emax_configs'))} (PPO); ningún fold pasa de {nm(dsr_max(A))} (umbral 0.95)"],
          fig=tmp / "val_test.png", lw=500)
    # 9
    rep = rep_fold(A)
    slide(c, 9, "Resultados en prueba contra comprar y mantener",
          [f"Fold {rep}: DQN {pc(mval(MS, 'dqn', 'total_return', rep), 1)}; BTC {pc(mval(MS, 'btc_bh', 'total_return', rep), 1)}",
           f"Alfa medio de DQN: {pc(sd('dqn', 'alpha_btc'), 1)} vs BTC, {pc(sd('dqn', 'alpha_spx'), 1)} vs S&P"],
          fig=art / f"equity_curves_test_fold_{rep}.png", interp="s9")
    # 10
    fig_groups([f"fold {k}" for k in folds], {n: [mval(MS, s, "sharpe", k) for k in folds] for s, n in
                                             (("dqn", "DQN"), ("ppo", "PPO"), ("btc_bh", "BTC"), ("spx_bh", "S&P 500"))},
               "Sharpe en prueba por fold", "Sharpe", tmp / "folds.png")
    seeds2 = ", ".join(pc(mval(MS, f"dqn_seed{s}", "total_return", 2), 1) for s in range(3))
    W = A["worst_trades"]
    w1 = f"{nm(W['net_pnl'].min())} USDT" if not W.empty else "n/d"
    slide(c, 10, "El desempeño cambia entre folds y semillas",
          [f"Fold 2, DQN por semilla: {seeds2}", f"Peor operación: {w1}; drawdown ene–jul 2024: 91 operaciones, 2/3 en costos"],
          fig=tmp / "folds.png", interp="s10", lw=450)
    # 11
    cs_ = lambda k, col: cell(A, "structural_cost", k, "dqn", col)
    fig_groups([f"fold {k}" for k in folds], {"Comprar y mantener": [cs_(k, "bh_return") for k in folds],
                                             "Siempre largo (gestor)": [cs_(k, "always_long_return") for k in folds]},
               "Retorno total en prueba", "retorno total (1 = 100%)", tmp / "structural.png")
    slide(c, 11, "El gestor impide igualar a comprar y mantener",
          [f"Siempre largo vía el gestor: {pc(cs_('mean', 'always_long_return'))} contra {pc(cs_('mean', 'bh_return'))} (fold 1: {pc(cs_(1, 'always_long_return'))} contra {pc(cs_(1, 'bh_return'))})",
           f"Cerrar (H, stop u objetivo) y reentrar cuesta {nm(100 * cs_('mean', 'costo_reentrada_siempre_largo'), 1)} pp ({nm(cs_('mean', 'cost_bp_per_trade'), 0)} pb por ida y vuelta)",
           f"Margen bruto por operación: DQN {nm(cs_('mean', 'gross_bp_per_trade'), 1)} pb, PPO {nm(cell(A, 'structural_cost', 'mean', 'ppo', 'gross_bp_per_trade'), 1)} pb"],
          fig=tmp / "structural.png", interp="s11", lw=470)
    # 12
    fig_cost(A, tmp / "cost.png")
    gap = [f"Sin conocer huecos: Sharpe {nm(sens(A, 'dqn', 'sin_conocer_huecos', 'sharpe'))}"] if pd.notna(sens(A, "dqn", "sin_conocer_huecos", "sharpe")) else []
    slide(c, 12, "El resultado es sensible a los supuestos de ejecución",
          [f"Take-profit primero: Sharpe {nm(sens(A, 'dqn', 'tp_primero', 'sharpe'))} (0% ambiguas)",
           f"Retraso de 1 barra: Sharpe {nm(sens(A, 'dqn', 'base', 'sharpe'))} → {nm(sens(A, 'dqn', 'retraso_1_barra', 'sharpe'))}"] + gap +
          [f"Costo de equilibrio por fold: {be_by_fold(A, 'dqn').replace('fold ', '').replace(' pb', '').replace(': ', '→ ')} pb (se cobran 12.5)"], fig=tmp / "cost.png", interp="s12", lw=400)
    # 13
    Ab, abl_png = A["ablation"], art / "ablation.png"
    if not Ab.empty:
        abl_png = tmp / "ablation_slide.png"
        fig_hbars(Ab, "sharpe", "component_removed", {**{k: "sin " + v.split(" (")[0].replace("familia ", "") for k, v in ABLATION_LABELS.items()},
                                                        "lambda": "λ invertido", "ninguno": "entorno completo"},
                  "Ablación en validación", "Sharpe (media ± desv.)", abl_png)
    slide(c, 13, "Ablación del entorno y segundo algoritmo",
          [f"PPO: Sharpe {nm(sd('ppo', 'sharpe'))}; DQN: {nm(sd('dqn', 'sharpe'))}", "Se quita un componente del entorno a la vez, en validación"], fig=abl_png, interp="s13")
    # 14
    Cp = A["capacity"]
    g = capacity_table(Cp) if not Cp.empty else pd.DataFrame()
    if not g.empty:
        fig_groups([f"{v / 1e6:,.0f} MUSD" for v in g["notional_usdt"]], {"1 fondo": 1e4 * g["impact_frac"], "50 fondos": 1e4 * g["impact_funds_frac"]},
                   "Impacto estimado por lado", "pb (escala log)", tmp / "capacity.png", hlines=[(12.5, "costo cobrado 12.5 pb")], logy=True)
    RS = A["regime_stress"]
    neg = int((RS[(RS["scenario"] == "espejo") & (RS["strategy"] == "dqn")]["sharpe"] < 0).sum()) if not RS.empty else 0
    FD = A["feature_drift"]
    top = FD.groupby("feature")["ks"].mean().nlargest(1) if not FD.empty else pd.Series(dtype=float)
    slide(c, 14, "Producción: el simulador supone un sistema gratuito, instantáneo y perfecto",
          ["Latencia de 2 s: irrelevante en barras de 1 h; retraso de 1 barra sí daña",
           "Contraparte: creadores de mercado; la orden es flujo no informado",
           f"Régimen nuevo (espejo): Sharpe negativo en {neg} de 4 folds; deriva KS máx.: {', '.join(f'{f} {nm(v)}' for f, v in top.items())}"],
          fig=tmp / "capacity.png", interp="s14", lw=440)
    # cierre
    slide(c, None, "Conclusiones", ["La prueba se tocó una vez, con todo congelado", "Siguiente paso (no ejecutado): renovar sin costo en H, solo largo/plano y volatility targeting como base; prueba nueva desde may-2026"], interp="cierre")
    c.save()
    return 14


# ---------------------------------------------------------------- punto de entrada

def main():
    """Lee artifacts/ y escribe los tres PDF."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--art", type=Path, default=ROOT / "artifacts", help="carpeta de artefactos (default: artifacts/)")
    ap.add_argument("--out", type=Path, default=ROOT / "docs", help="carpeta de salida (default: docs/)")
    args = ap.parse_args()
    art, out = args.art.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    setup_fonts()
    A = load_art(art)
    if not folds_of(A):
        sys.exit(f"No hay validation_results_fold_k.csv en {art}: corre main.py antes de generar los documentos.")
    df = data.load_ohlcv()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        pages = build_report(out / "reporte.pdf", A, df, tmp, art)
        build_walkthrough(out / "walkthrough.pdf")
        slides = build_deck(out / "presentacion.pdf", A, df, tmp, art)
    print(f"reporte.pdf: {pages} páginas; walkthrough.pdf; presentacion.pdf: portada + {slides} diapositivas + cierre en {out}")


if __name__ == "__main__":
    main()
