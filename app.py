"""UASEP · Previsión automática — interfaz Streamlit.

En local se abre en el navegador del propio ordenador y los datos no salen de él.
En un servidor público se ejecuta en modo demostración (secreto UASEP_DEMO = "1").
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uasep  # noqa: E402
from uasep.core import Q_LEVELS  # noqa: E402

HERE = Path(__file__).resolve().parent
RED, GREY, INK = "#A6192E", "#8A857C", "#2B2B2B"
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
FREQS = {
    "MONTHLY": {"label": "Mensual", "unit": "meses", "unit1": "mes", "m": 12, "h": 12, "offset": pd.DateOffset(months=1)},
    "QUARTERLY": {"label": "Trimestral", "unit": "trimestres", "unit1": "trimestre", "m": 4, "h": 8, "offset": pd.DateOffset(months=3)},
    "YEARLY": {"label": "Anual", "unit": "años", "unit1": "año", "m": 1, "h": 6, "offset": pd.DateOffset(years=1)},
}
MIN_T1 = {"MONTHLY": 24, "QUARTERLY": 12, "YEARLY": 6}   # observaciones mínimas en T1

st.set_page_config(page_title="UASEP · Previsión automática", page_icon="📈", layout="centered")
st.markdown("""
<style>
  .block-container {max-width: 980px; padding-top: 2rem;}
  html, body, [class*="css"] {font-size: 18px;}
  h1 {font-size: 2.3rem !important; margin-bottom: .2rem;}
  h2 {font-size: 1.55rem !important; margin-top: 1.6rem;}
  .paso {color: #A6192E; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; font-size: .85rem; margin-bottom: -.4rem;}
  .nota {color: #6A665F; font-size: .95rem;}
  div[data-testid="stMetricValue"] {font-size: 2rem; color: #2B2B2B;}
  .stButton > button[kind="primary"] {background: #A6192E; border-color: #A6192E; font-size: 1.15rem; padding: .6rem 1.6rem;}
  .stButton > button[kind="primary"]:hover {background: #8C1426; border-color: #8C1426;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Lectura y preparación de los datos
# ----------------------------------------------------------------------------
def _to_number(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype(str).str.strip().str.replace(r"[€$%\s]", "", regex=True)
    # 1.234,56 -> 1234.56 ; 1234,56 -> 1234.56
    has_both = t.str.contains(r"\.") & t.str.contains(",")
    t = t.where(~has_both, t.str.replace(".", "", regex=False))
    t = t.str.replace(",", ".", regex=False)
    return pd.to_numeric(t, errors="coerce")


def _to_dates(s: pd.Series) -> pd.Series | None:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s):
        v = s.dropna()
        if len(v) and v.between(1800, 2200).all() and (v == v.round()).all():
            return pd.to_datetime(s.astype("Int64").astype(str) + "-01-01", errors="coerce")
        return None
    txt = s.astype(str).str.strip()
    q = txt.str.extract(r"^(\d{4})\s*[-/ ]?\s*[QqTt]([1-4])$")
    if q.notna().all(axis=None) and len(q):
        return pd.to_datetime(q[0] + "-" + ((q[1].astype(int) - 1) * 3 + 1).astype(str) + "-01")
    for kw in ({"dayfirst": True}, {"dayfirst": False}, {"format": "%Y-%m"}, {"format": "%m/%Y"}):
        d = pd.to_datetime(txt, errors="coerce", **kw)
        if d.notna().mean() > 0.9:
            return d
    return None


@st.cache_data(show_spinner=False)
def read_table(data: bytes, name: str) -> pd.DataFrame:
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data))
    text = data.decode("utf-8-sig", errors="replace")
    return pd.read_csv(io.StringIO(text), sep=None, engine="python")


@st.cache_resource(show_spinner=False)
def _forecast_store() -> dict:
    """Previsiones ya calculadas, compartidas entre sesiones (misma serie, periodicidad y horizonte)."""
    return {}


def cached_forecast(values: np.ndarray, period: str, h: int, progress=None):
    """uasep.forecast con caché: una serie ya calculada (p. ej. los datos de ejemplo) no se recalcula."""
    import hashlib
    key = hashlib.sha256(np.ascontiguousarray(values, dtype=float).tobytes()
                         + f"|{period}|{h}".encode()).hexdigest()
    store = _forecast_store()
    if key in store:
        return store[key]
    out = uasep.forecast(values, period, h, seed=1, progress=progress)
    if len(store) >= 50:                       # límite de memoria: se descarta la más antigua
        store.pop(next(iter(store)))
    store[key] = out
    return out


def detect_period(dates: pd.Series) -> str:
    d = dates.sort_values().diff().dt.days.dropna()
    med = d.median() if len(d) else 30
    if med < 45:
        return "MONTHLY"
    if med < 135:
        return "QUARTERLY"
    return "YEARLY"


def fmt_date(d: pd.Timestamp, period: str) -> str:
    if period == "MONTHLY":
        return f"{MESES[d.month - 1]} {d.year}"
    if period == "QUARTERLY":
        return f"T{(d.month - 1) // 3 + 1} {d.year}"
    return str(d.year)


def fmt_num(x: float) -> str:
    if not np.isfinite(x):
        return "—"
    dec = 0 if abs(x) >= 100 else (1 if abs(x) >= 10 else 2)
    s = f"{x:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


# ----------------------------------------------------------------------------
# Cabecera
# ----------------------------------------------------------------------------
REPO_URL = "https://github.com/CatedraTransformacioModelEconomicUMH/uasep"


def _demo_mode() -> bool:
    """Modo demostración (servidor público): se activa con el secreto o la variable UASEP_DEMO = "1"."""
    import os
    try:
        if str(st.secrets.get("UASEP_DEMO", "")).strip() == "1":
            return True
    except Exception:  # noqa: BLE001  (sin archivo de secretos en local)
        pass
    return os.environ.get("UASEP_DEMO", "") == "1"


DEMO = _demo_mode()

st.title("UASEP · Previsión automática")
if DEMO:
    st.markdown("Sube el histórico de tus ventas, pedidos o consumos y obtén la previsión de los próximos "
                "periodos **sin tener que elegir ningún modelo**.")
    st.warning("**Versión de demostración.** Aquí los cálculos se hacen en un servidor externo: prueba con los "
               "datos de ejemplo o con datos no confidenciales. Los archivos no se guardan, pero para trabajar "
               f"con datos reales de tu empresa [descarga la aplicación]({REPO_URL}#readme) y úsala en tu "
               "ordenador, donde los datos no salen de él.", icon="ℹ️")
else:
    st.markdown("Sube el histórico de tus ventas, pedidos o consumos y obtén la previsión de los próximos "
                "periodos **sin tener que elegir ningún modelo**. Todo se calcula en tu ordenador: "
                "los datos no se envían a ningún sitio.")

# ----------------------------------------------------------------------------
# Paso 1: datos
# ----------------------------------------------------------------------------
st.markdown('<p class="paso">Paso 1</p>', unsafe_allow_html=True)
st.header("Tus datos")
st.markdown('<p class="nota">Un archivo Excel o CSV con una columna de fechas y otra (o varias) con los valores. '
            "Datos mensuales, trimestrales o anuales.</p>", unsafe_allow_html=True)

c1, c2 = st.columns([3, 2])
with c1:
    up = st.file_uploader("Arrastra aquí tu archivo, o pulsa «Upload» para buscarlo en tu ordenador",
                          type=["csv", "xlsx", "xls"])
with c2:
    st.write("")
    st.write("")
    if st.button("Usar datos de ejemplo", width="stretch"):
        st.session_state["example"] = True
        st.session_state.pop("result", None)

if up is not None:
    st.session_state["example"] = False
    raw, fname = up.getvalue(), up.name
elif st.session_state.get("example"):
    raw, fname = (HERE / "datos_ejemplo" / "ventas_mensuales_ejemplo.csv").read_bytes(), "ventas_mensuales_ejemplo.csv"
else:
    st.info("👆 Arrastra aquí tu archivo, o pulsa **Usar datos de ejemplo** para ver cómo funciona.")
    with st.expander("¿Qué formato debe tener el archivo?"):
        st.markdown("""
| Fecha | Ventas |
|---|---|
| 01/01/2020 | 1.250 |
| 01/02/2020 | 1.310 |
| … | … |

* **Una fila por periodo** (mes, trimestre o año), ordenadas o no.
* La fecha puede escribirse como `01/03/2021`, `2021-03`, `mar 2021` o, para trimestres, `2021T1`. Para datos anuales basta el año.
* Puede haber **varias columnas de valores** (por ejemplo, una por producto): elegirás cuál prever.
* Cuantos más datos, mejor: al menos **3 años** para datos mensuales.
""")
    st.stop()

try:
    df = read_table(raw, fname)
except Exception:
    st.error("No he podido leer el archivo. Comprueba que es un Excel o un CSV y vuelve a intentarlo.")
    st.stop()
if st.session_state.get("example"):
    st.caption("Datos de ejemplo ficticios: ventas mensuales de una empresa.")

# Detectar columnas
date_col, dates = None, None
for c in df.columns:
    d = _to_dates(df[c])
    if d is not None and d.notna().mean() > 0.9:
        date_col, dates = c, d
        break
num_cols = [c for c in df.columns if c != date_col and _to_number(df[c]).notna().mean() > 0.8]
if not num_cols:
    st.error("No encuentro ninguna columna con números. Revisa el archivo.")
    st.stop()

ORDER = ["MONTHLY", "QUARTERLY", "YEARLY"]
PER_GROUP = {("MONTHLY", "QUARTERLY"): 3, ("MONTHLY", "YEARLY"): 12, ("QUARTERLY", "YEARLY"): 4}

cA, cB = st.columns(2)
with cA:
    target = st.selectbox("¿Qué quieres prever?", num_cols, index=0)
with cB:
    if dates is not None:
        base_period = detect_period(dates.dropna())
        options = ORDER[ORDER.index(base_period):]          # misma periodicidad o más agregada
        sel = st.selectbox("¿Previsión mensual, trimestral o anual?",
                           [FREQS[k]["label"] for k in options], index=0,
                           help=f"Tus datos son {FREQS[base_period]['label'].lower()}es. "
                                "Puedes pedir la previsión por periodos más largos: agruparé los datos.")
        period = options[[FREQS[k]["label"] for k in options].index(sel)]
    else:
        base_period = None
        labels = [FREQS[k]["label"] for k in ORDER]
        sel = st.selectbox("Periodicidad de los datos", labels, index=0)
        period = ORDER[labels.index(sel)]

serie = pd.DataFrame({"fecha": dates if dates is not None else pd.NaT, "valor": _to_number(df[target])})
if dates is not None:
    serie = serie.dropna(subset=["fecha"]).sort_values("fecha")
    serie = serie.groupby("fecha", as_index=False)["valor"].sum(min_count=1)
    if period != base_period:
        agg = st.radio(f"¿Cómo agrupo los datos {FREQS[base_period]['label'].lower()}es en "
                       f"{FREQS[period]['unit']}?",
                       ["Sumando (ventas, pedidos, consumos…)", "Promediando (precios, tasas, stocks…)"],
                       horizontal=True)
        key_col = serie.fecha.dt.year if period == "YEARLY" else serie.fecha.dt.to_period("Q").dt.start_time
        grp = serie.groupby(key_col)["valor"]
        g = pd.DataFrame({"valor": grp.sum(min_count=1) if agg.startswith("Sumando") else grp.mean(),
                          "n": grp.count()})
        need = PER_GROUP[(base_period, period)]
        incompletos = g.index[g.n < need]
        g = g[g.n >= need]
        if period == "YEARLY":
            g.index = pd.to_datetime(g.index.astype(str) + "-01-01")
        serie = pd.DataFrame({"fecha": g.index, "valor": g.valor.to_numpy()}).reset_index(drop=True)
        if len(incompletos):
            st.caption(f"He dejado fuera {len(incompletos)} {FREQS[period]['unit'] if len(incompletos) > 1 else FREQS[period]['unit1']} "
                       "incompleto(s) al principio o al final de los datos.")
else:
    st.warning("No he encontrado una columna de fechas: usaré el orden de las filas. "
               "Indica abajo la fecha del primer dato.")
    first = st.date_input("Fecha del primer dato", value=pd.Timestamp("2015-01-01"))
    serie["fecha"] = pd.date_range(pd.Timestamp(first), periods=len(serie),
                                   freq={"MONTHLY": "MS", "QUARTERLY": "QS", "YEARLY": "YS"}[period])

n_missing = int(serie["valor"].isna().sum())
if n_missing:
    serie["valor"] = serie["valor"].interpolate(limit_direction="both")
    st.warning(f"Había {n_missing} valor(es) vacío(s); los he completado interpolando entre los vecinos.")

F = FREQS[period]
n = len(serie)
st.markdown(f"**{n} {F['unit']}** de datos, de **{fmt_date(serie.fecha.iloc[0], period)}** "
            f"a **{fmt_date(serie.fecha.iloc[-1], period)}**.")
fig0 = go.Figure(go.Scatter(x=serie.fecha, y=serie.valor, mode="lines", line=dict(color=INK, width=2)))
fig0.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                   yaxis=dict(gridcolor="#EEE"), xaxis=dict(gridcolor="#EEE", tickformat="%Y"),
                   separators=",.")
st.plotly_chart(fig0, width="stretch", config={"displayModeBar": False})

# ----------------------------------------------------------------------------
# Paso 2: horizonte
# ----------------------------------------------------------------------------
st.markdown('<p class="paso">Paso 2</p>', unsafe_allow_html=True)
st.header("¿Cuánto quieres prever?")
h_max = min(n - MIN_T1[period], n // 2, 36 if period == "MONTHLY" else 12)
if h_max < 1:
    st.error(f"Hay pocos datos para prever con fiabilidad: necesito al menos {MIN_T1[period] + 2} "
             f"{F['unit']} (tienes {n}).")
    st.stop()
h_def = min(F["h"], h_max)
h = st.slider(f"Número de {F['unit']} a prever", 1, int(h_max), int(h_def),
              help="Cuanto más lejos, más incierta es la previsión.")
if h_max < F["h"]:
    st.caption(f"Con {n} {F['unit']} de datos puedo prever como máximo {h_max}: el método necesita reservar "
               "una parte del histórico para comprobar qué modelos funcionan mejor.")

# ----------------------------------------------------------------------------
# Paso 3: calcular
# ----------------------------------------------------------------------------
st.markdown('<p class="paso">Paso 3</p>', unsafe_allow_html=True)
st.header("Calcular")
key = (fname, target, period, h, n, float(np.nansum(serie.valor)))
go_btn = st.button("Calcular previsión", type="primary")
if go_btn:
    bar = st.progress(0.0, text="Preparando…")

    def prog(k, tot, name):
        bar.progress(min(k / max(tot, 1), 1.0),
                     text=f"Probando modelo {min(k + 1, tot)} de {tot}: {name}" if name else "Combinando modelos…")

    try:
        out = cached_forecast(serie.valor.to_numpy(float), period, h, prog)
        st.session_state["result"] = {"key": key, "out": out}
    except Exception as e:  # noqa: BLE001
        bar.empty()
        st.error("No he podido calcular la previsión con estos datos. "
                 "Suele ocurrir con series muy cortas o casi constantes.")
        st.caption(f"Detalle técnico: {e}")
        st.stop()
    bar.empty()

res = st.session_state.get("result")
if not res or res["key"] != key:
    st.markdown('<p class="nota">Tardará entre unos segundos y un minuto: se prueban unas 40 '
                "configuraciones de modelos y se combinan automáticamente.</p>", unsafe_allow_html=True)
    st.stop()

# ----------------------------------------------------------------------------
# Resultados
# ----------------------------------------------------------------------------
out = res["out"]
ens = out["ens"]
fc = ens.point_fc
lo80, hi80 = ens.intervals["empirical_80"]
lo95, hi95 = ens.intervals["empirical_95"]
fut = [pd.Timestamp(serie.fecha.iloc[-1]) + F["offset"] * (k + 1) for k in range(h)]

st.markdown('<p class="paso">Resultado</p>', unsafe_allow_html=True)
st.header("Tu previsión")
m1, m2, m3 = st.columns(3)
m1.metric(f"Próximo {F['unit1']} ({fmt_date(fut[0], period)})", fmt_num(fc[0]))
m2.metric(f"Total de los próximos {h} {F['unit'] if h > 1 else F['unit1']}", fmt_num(fc.sum()))
prev = serie.valor.iloc[-h:].sum() if n >= 2 * h else np.nan
if np.isfinite(prev) and prev != 0:
    m3.metric(f"Frente a los {h} {F['unit']} anteriores", f"{(fc.sum() / prev - 1) * 100:+.1f} %".replace(".", ","))

fig = go.Figure()
fig.add_trace(go.Scatter(x=fut + fut[::-1], y=list(hi95) + list(lo95[::-1]), fill="toself",
                         fillcolor="rgba(166,25,46,0.10)", line=dict(width=0), hoverinfo="skip",
                         name="Rango amplio (95 %)"))
fig.add_trace(go.Scatter(x=fut + fut[::-1], y=list(hi80) + list(lo80[::-1]), fill="toself",
                         fillcolor="rgba(166,25,46,0.22)", line=dict(width=0), hoverinfo="skip",
                         name="Rango probable (80 %)"))
fig.add_trace(go.Scatter(x=serie.fecha, y=serie.valor, mode="lines", name="Histórico",
                         line=dict(color=INK, width=2)))
fig.add_trace(go.Scatter(x=[serie.fecha.iloc[-1]] + fut, y=[serie.valor.iloc[-1]] + list(fc),
                         mode="lines+markers", name="Previsión", line=dict(color=RED, width=3),
                         marker=dict(size=6)))
show_from = serie.fecha.iloc[max(0, n - max(4 * F["m"], 3 * h, 12))]
fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                  legend=dict(orientation="h", y=-0.15), yaxis=dict(gridcolor="#EEE"),
                  xaxis=dict(gridcolor="#EEE", tickformat="%Y", dtick="M12", range=[pd.Timestamp(show_from).strftime("%Y-%m-%d"), (pd.Timestamp(fut[-1]) + pd.Timedelta(days={"MONTHLY": 15, "QUARTERLY": 45, "YEARLY": 180}[period])).strftime("%Y-%m-%d")]),
                  hovermode="x unified", separators=",.")
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

tabla = pd.DataFrame({
    "Periodo": [fmt_date(d, period) for d in fut],
    "Previsión": fc,
    "Mínimo probable (80 %)": lo80,
    "Máximo probable (80 %)": hi80,
    "Mínimo amplio (95 %)": lo95,
    "Máximo amplio (95 %)": hi95,
})
st.dataframe(tabla.style.format({c: fmt_num for c in tabla.columns if c != "Periodo"}),
             hide_index=True, width="stretch", height=39 * (h + 1) + 6)
st.caption("El gráfico muestra los últimos años; haz doble clic sobre él para ver todo el histórico.")
st.markdown('<p class="nota">⚠️ Los rangos son <b>orientativos y tienden a quedarse cortos</b>. Se calculan con los '
            "errores que habría cometido el método en el último tramo de tus datos. En las 3.003 series de la "
            "competición M3, el valor real cayó dentro del rango «80 %» el 61 % de las veces y dentro del «95 %» "
            "el 73 % (artículo, apartado 3.3.2). Úsalos como una idea del margen de error, no como garantía.</p>",
            unsafe_allow_html=True)

# Descargas
tech_rows = []
E = ens.details["E"]
for r_i in range(E.shape[0]):
    cid = int(E[r_i, 0])
    tech_rows.append({"Configuración": uasep.CONFIG_NAMES.get(cid, str(cid)),
                      "sMAPE T1": E[r_i, 1], "MASE T1": E[r_i, 2], "sMAPE T2": E[r_i, 3],
                      "MASE T2": E[r_i, 4], "RMSE T2": E[r_i, 5], "OWA T2": E[r_i, 6],
                      "Distancia": ens.details["DIST"][r_i]})
tech = pd.DataFrame(tech_rows).sort_values("Distancia")

export = pd.DataFrame({"Periodo": [d.date() for d in fut], "Previsión": fc,
                       "Mínimo 80%": lo80, "Máximo 80%": hi80, "Mínimo 95%": lo95, "Máximo 95%": hi95})
buf = io.BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as xw:
    export.to_excel(xw, sheet_name="Previsión", index=False)
    serie.assign(fecha=serie.fecha.dt.date).rename(columns={"fecha": "Periodo", "valor": target}) \
        .to_excel(xw, sheet_name="Datos usados", index=False)
    tech.to_excel(xw, sheet_name="Detalles técnicos", index=False)
d1, d2 = st.columns(2)
d1.download_button("⬇️ Descargar en Excel", buf.getvalue(), file_name=f"prevision_{target}.xlsx",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                   width="stretch")
d2.download_button("⬇️ Descargar en CSV", export.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                   file_name=f"prevision_{target}.csv", mime="text/csv", width="stretch")

# Detalles técnicos
with st.expander("Cómo se ha calculado (detalles técnicos)"):
    st.markdown(f"""
1. Se reservaron los últimos **{h} {F['unit']}** del histórico como prueba y se ajustaron
   **{len(out['pool'])} configuraciones** de 11 métodos (ETS, ARIMA, Theta, Croston, redes neuronales,
   TBATS, ADAM, STL, jerarquías temporales…) con el resto.
2. Cada configuración se describió con 6 medidas de error; tras eliminar las que fallaron o repetían
   resultados quedaron **{ens.n_pool}**.
3. Un análisis de componentes principales resumió esas medidas (la primera componente explica el
   **{ens.var_cp1 * 100:.0f} %**) y se midió la distancia de cada configuración a la mejor.
4. Las distancias se ajustaron con una distribución **{ {'exp': 'exponencial', 'gamma': 'gamma', 'invgamma': 'gamma inversa'}[ens.distrib] }**,
   cuyos percentiles definieron 12 grupos de configuraciones (de {min(ens.subset_sizes)} a {max(ens.subset_sizes)}).
5. Cada grupo se combinó con 3 tipos de pesos (36 combinaciones) y la previsión final es la **mediana**
   de las 36, calculada tras volver a ajustar los modelos con todos los datos.

Tiempo de cálculo: {out['time_s']:.0f} s.
""")
    st.dataframe(tech.style.format({c: "{:.3f}" for c in tech.columns if c != "Configuración"}),
                 hide_index=True, width="stretch", height=300)
    st.caption("Ordenadas de más cercana a más lejana a la mejor configuración. "
               "Método: García-Aroca, Martínez-Mayoral, Morales-Socuéllamos y Segura Heras, "
               "*Robust Automated Ensemble Selection for Time Series Forecasting*. "
               "i-MInD, Universidad Miguel Hernández de Elche.")
