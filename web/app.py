import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data" / "processed"
st.set_page_config(page_title="Dengue y El Niño en el Perú", page_icon="🦟", layout="wide")
AZUL, GRIS, ROJO = "#2563eb", "#9ca3af", "#dc2626"

NOMBRES = {
    "departamento": "Departamento", "zona": "Zona geográfica", "anio": "Año", "semana": "Semana del año",
    "mes": "Mes", "fecha_inicio": "Inicio de la semana", "poblacion": "Población",
    "lat": "Latitud (ubicación norte-sur)", "lon": "Longitud (ubicación este-oeste)",
    "casos_dengue": "Casos de dengue", "casos_dengue_alarma_grave": "Casos de dengue graves",
    "incidencia_dengue_100k": "Casos de dengue por cada 100 mil habitantes",
    "ira_menores5": "Infecciones respiratorias en niños menores de 5 años",
    "neumonia_menores5": "Neumonías en niños menores de 5 años", "neumonia_mayores60": "Neumonías en mayores de 60 años",
    "temp_media": "Temperatura promedio (°C)", "temp_max": "Temperatura máxima (°C)", "temp_min": "Temperatura mínima (°C)",
    "precip_mm": "Lluvia de la semana (mm)", "humedad_rel": "Humedad del aire (%)",
    "temp_anom": "Temperatura por encima de lo normal (°C)", "precip_anom": "Lluvia por encima de lo normal (mm)",
    "temp_media_lag2": "Temperatura de hace 2 semanas (°C)", "temp_media_lag4": "Temperatura de hace 4 semanas (°C)",
    "temp_anom_lag4": "Temperatura sobre lo normal hace 4 semanas (°C)", "humedad_rel_lag2": "Humedad de hace 2 semanas (%)",
    "precip_acum4_lag2": "Lluvia acumulada en el mes anterior (mm)",
    "precip_anom_acum4_lag2": "Lluvia sobre lo normal en el mes anterior (mm)",
    "oni": "Índice de El Niño global (ONI, °C)", "oni_lag2m": "Índice de El Niño global de hace 2 meses (°C)",
    "nino12_anom": "Calentamiento del mar frente al Perú (°C)",
    "icen_aprox": "Índice de El Niño costero (ICEN, °C)", "icen_lag2m": "Índice de El Niño costero de hace 2 meses (°C)",
    "categoria_icen": "Condición de El Niño costero", "fen_costero": "¿Hay El Niño costero?",
    "brote_dengue": "¿Hubo brote de dengue?", "brote_ira": "¿Hubo brote de infecciones respiratorias?",
    "uso": "Uso en el modelo",
}
CORTOS = {
    "casos_dengue": "Casos dengue", "incidencia_dengue_100k": "Dengue x 100 mil", "ira_menores5": "Inf. respiratorias",
    "temp_media": "Temp. promedio", "temp_max": "Temp. máxima", "temp_min": "Temp. mínima", "precip_mm": "Lluvia",
    "humedad_rel": "Humedad", "temp_anom": "Temp. sobre lo normal", "precip_anom": "Lluvia sobre lo normal",
    "oni": "El Niño global", "nino12_anom": "Mar frente al Perú", "icen_aprox": "El Niño costero",
    "brote_dengue": "Brote de dengue",
}
METRICAS = {"accuracy": "Exactitud", "precision": "Precisión", "recall": "Brotes detectados (sensibilidad)",
            "f1": "Equilibrio F1", "roc_auc": "AUC-ROC", "mae": "Error absoluto medio", "rmse": "Error cuadrático medio",
            "r2": "Variación explicada (R²)"}


def nombre(col):
    if col.startswith("zona_"):
        return "Zona: " + col[5:]
    return NOMBRES.get(col, col)


def tabla(df_, **kw):
    st.dataframe(df_.rename(columns=lambda c: METRICAS.get(c, nombre(c))), width="stretch", hide_index=True, **kw)


def si_no(s):
    return s.map({1: "Sí", 1.0: "Sí", 0: "No", 0.0: "No"}).fillna("Sin dato")


def seccion(numero, titulo, ancla, explicacion):
    st.divider()
    st.header(f"{numero}. {titulo}", anchor=ancla)
    st.markdown(f"<div style='font-size:1.05rem;opacity:.85'>{explicacion}</div>", unsafe_allow_html=True)
    st.write("")


@st.cache_data
def leer(nombre_archivo):
    ruta = DATA / nombre_archivo
    if not ruta.exists():
        return None
    return ruta.read_text(encoding="utf-8") if ruta.suffix == ".txt" else pd.read_csv(ruta)


def falta(nombre_archivo):
    st.warning(f"Archivo no disponible: data/processed/{nombre_archivo}")


df = leer("dataset_final.csv")
if df is None:
    falta("dataset_final.csv")
    st.stop()
df["fecha_inicio"] = pd.to_datetime(df["fecha_inicio"]).dt.date
df["uso"] = np.select([df["anio"] < 2005, df["anio"] <= 2021, df["anio"] <= 2024],
                      ["Solo historia (2000–2004)", "Entrenamiento (2005–2021)", "Prueba (2022–2024)"],
                      "Predicción (2025–2026)")
etiquetado = df[df["brote_dengue"].notna()]

SECCIONES = [("contexto", "Planteamiento del problema"), ("datos", "Datos integrados"), ("integracion", "Integración de fuentes"),
             ("calidad", "Valores faltantes e imputación"), ("exploracion", "Análisis exploratorio"),
             ("balanceo", "Balanceo de datos"), ("clasificacion", "Clasificación"),
             ("arbol", "Árbol de decisión"), ("regresion", "Regresión"),
             ("clustering", "Clustering"), ("prediccion", "Riesgo durante El Niño 2026"),
             ("conclusiones", "Conclusiones")]

st.sidebar.title("🦟 Dengue y El Niño")
st.sidebar.caption("Perú 2000–2026")
st.sidebar.markdown("\n".join(f"{i}. [{t}](#{a})" for i, (a, t) in enumerate(SECCIONES, 1)))
st.sidebar.divider()
st.sidebar.caption("Tecnologías: Docker · Hadoop (HDFS) · Apache Spark · Spark MLlib · Streamlit")

st.title("Predicción del riesgo de brotes de dengue e IRA asociados al Fenómeno El Niño")
st.subheader("Perú, 2000–2026 · Dengue, infecciones respiratorias agudas, clima e índices de El Niño")
st.markdown("Fuentes de datos, preparación, análisis exploratorio, modelos de predicción y riesgo estimado de brote "
            "de dengue por departamento durante el Fenómeno El Niño costero de 2026.")

hist = df[df["anio"] <= 2024]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Casos de dengue (2000–2024)", f"{int(hist['casos_dengue'].sum()):,}".replace(",", " "))
c2.metric("Semanas con brote", f"{int(etiquetado['brote_dengue'].sum()):,}".replace(",", " "),
          help="Semanas-departamento en que los casos superaron el canal endémico (2005–2024).")
c3.metric("Semanas analizadas", f"{len(df):,}".replace(",", " "),
          help="Registros departamento × semana epidemiológica, de enero de 2000 a noviembre de 2026.")
c4.metric("Calentamiento del mar 2026", f"{df.loc[df['anio'] == 2026, 'icen_aprox'].max():.1f} °C",
          help="Índice Costero El Niño (ICEN): anomalía de la temperatura del mar frente a la costa norte del Perú. "
               "Valores mayores a 3 °C corresponden a magnitud extraordinaria.")

seccion(1, "Planteamiento del problema", "contexto",
        "El dengue es transmitido por el mosquito Aedes aegypti, cuya reproducción aumenta con el calor y la lluvia. "
        "Durante El Niño costero se eleva la temperatura del mar frente al Perú, aumentan las lluvias en la costa norte "
        "y se incrementan los casos. En 2023 (El Niño costero y ciclón Yaku) se notificaron 256 641 casos y en 2024, "
        "271 531. "
        "<b>Objetivo:</b> estimar, con datos del clima e índices de El Niño, el riesgo de brote de dengue por "
        "departamento y semana epidemiológica.")
anual = hist.groupby("anio")["casos_dengue"].sum().reset_index()
icen = df.groupby("anio")["icen_aprox"].max().reset_index()
fig = go.Figure()
fig.add_bar(x=anual["anio"], y=anual["casos_dengue"], name="Casos de dengue en el año", marker_color=AZUL)
fig.add_scatter(x=icen["anio"], y=icen["icen_aprox"], name="Calentamiento máximo del mar (El Niño costero)",
                yaxis="y2", mode="lines+markers", line=dict(color=ROJO))
fig.update_layout(title="Casos de dengue por año y calentamiento máximo del mar (ICEN)",
                  yaxis=dict(title="Casos de dengue"), xaxis=dict(title="Año"),
                  yaxis2=dict(title="Calentamiento del mar (°C)", overlaying="y", side="right"),
                  legend=dict(orientation="h", y=-0.25), height=450)
st.plotly_chart(fig, width="stretch")
st.caption("Fuente: CDC Perú (MINSA) para casos; NOAA para la temperatura del mar. Los casos de 2025 y 2026 aún no "
           "están publicados como datos abiertos.")

seccion(2, "Datos integrados", "datos",
        "Cada fila corresponde a <b>un departamento en una semana epidemiológica</b>: casos notificados, clima y "
        "condición de El Niño. La tabla se puede filtrar por departamento, zona y años, y descargar en CSV.")
f1, f2, f3 = st.columns(3)
deps = f1.multiselect("Departamento", sorted(df["departamento"].unique()), placeholder="Todos")
zonas = f2.multiselect("Zona geográfica", sorted(df["zona"].dropna().unique()), placeholder="Todas")
anios = f3.slider("Años", int(df["anio"].min()), int(df["anio"].max()), (2020, 2024))
solo_brote = st.checkbox("Mostrar solo las semanas con brote de dengue")
v = df[df["anio"].between(*anios)]
if deps:
    v = v[v["departamento"].isin(deps)]
if zonas:
    v = v[v["zona"].isin(zonas)]
if solo_brote:
    v = v[v["brote_dengue"] == 1]
vista = v[["departamento", "zona", "anio", "semana", "fecha_inicio", "casos_dengue", "incidencia_dengue_100k",
           "ira_menores5", "temp_media", "precip_mm", "humedad_rel", "icen_aprox", "categoria_icen",
           "brote_dengue", "brote_ira", "uso"]].copy()
vista["brote_dengue"], vista["brote_ira"] = si_no(vista["brote_dengue"]), si_no(vista["brote_ira"])
st.write(f"**{len(vista):,} semanas encontradas**".replace(",", " "))
tabla(vista, height=420)
st.download_button("Descargar esta tabla (CSV)", vista.rename(columns=nombre).to_csv(index=False).encode("utf-8"),
                   "datos_dengue_el_nino.csv", "text/csv")
st.caption("“Sin dato” en brote: el canal endémico requiere 5 años previos (disponible desde 2005) y los casos "
           "semanales de 2025–2026 aún no se publican como datos abiertos.")

seccion(3, "Integración de fuentes", "integracion",
        "Los datos provienen de cinco instituciones con distinta granularidad (distrito o departamento; día, semana "
        "o mes). Se unificaron a departamento y semana epidemiológica con Apache Spark sobre Hadoop HDFS, en Docker.")
st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef2ff", fontname="Arial", fontsize=11];
  dengue [label="Casos de dengue\\nCDC Perú · por distrito"]; ira [label="Infecciones respiratorias\\nCDC Perú"];
  clima [label="Clima diario\\nNASA"]; fen [label="Índices de El Niño\\nNOAA · mensual"]; pob [label="Población\\nINEI · anual"];
  raw [label="1. Datos originales\\n(Hadoop HDFS)", fillcolor="#fef3c7"];
  spark [label="2. Limpieza y unión\\n(Apache Spark)", fillcolor="#dcfce7"];
  cur [label="3. Tabla final\\n35 100 semanas", fillcolor="#fef3c7"];
  ml [label="4. Modelos\\n(Spark MLlib)", fillcolor="#dcfce7"]; web [label="5. Visualización\\n(Streamlit)", fillcolor="#fee2e2"];
  dengue -> raw; ira -> raw; clima -> raw; fen -> raw; pob -> raw; raw -> spark -> cur -> ml -> web;
}""")
tabla(pd.DataFrame([
    ["Casos de dengue", "CDC Perú (Ministerio de Salud)", "Por distrito y semana", "2000–2024", "332 850"],
    ["Infecciones respiratorias", "CDC Perú (Ministerio de Salud)", "Por departamento y semana", "2000–2023", "31 308"],
    ["Clima: temperatura, lluvia y humedad", "NASA POWER", "Por día, en la capital de cada departamento", "2000–2026", "245 775"],
    ["El Niño global (ONI)", "NOAA (EE. UU.)", "Por trimestre", "1950–2026", "922"],
    ["Temperatura del mar frente al Perú", "NOAA (EE. UU.)", "Por mes", "1982–2026", "539"],
    ["Población", "INEI", "Por departamento y año", "2000–2023", "600"],
], columns=["Qué contiene", "Institución", "Detalle original", "Periodo", "Filas originales"]))
st.markdown("""
**Tratamientos aplicados en la integración**
- Los casos venían **por distrito**: se sumaron por departamento.
- El clima venía **por día**: se agrupó por semana epidemiológica (domingo a sábado).
- Los índices de El Niño venían **por mes**: cada semana tomó el valor de su mes.
- Algunos códigos perdían el cero inicial (`01` se leía como `1`) y algunas semanas venían numeradas 0 o 53: se corrigieron.
""")

seccion(4, "Valores faltantes e imputación", "calidad",
        "Valores faltantes del dataset integrado y técnica de imputación aplicada en cada caso.")
nulos = df.drop(columns=["uso"]).isna().sum()
nulos = nulos[nulos > 0].sort_values(ascending=False)
faltan = pd.DataFrame({"Dato": [nombre(c) for c in nulos.index], "Semanas sin dato": nulos.values,
                       "% del total": (nulos.values / len(df) * 100).round(1)})
c1, c2 = st.columns(2)
c1.markdown("**Valores faltantes por variable**")
c1.dataframe(faltan, width="stretch", hide_index=True, height=380)
c2.markdown("**Técnicas de imputación**")
c2.dataframe(pd.DataFrame([
    ["Semanas sin casos notificados (2000–2024)", "Imputación con 0 (ausencia de notificación)"],
    ["Días sin medición del clima (valor −999 de NASA)", "Conversión a nulo; excluidos del promedio semanal"],
    ["Índices de El Niño de noviembre 2026 (no publicados)", "Último valor conocido (forward fill)"],
    ["Rezagos de las primeras semanas de 2000", "Mediana (Imputer de Spark MLlib)"],
    ["Descenso de IRA en 2020–2021", "Sin imputación: periodo atípico (COVID-19)"],
], columns=["Caso", "Técnica"]), width="stretch", hide_index=True, height=380)
st.markdown("**Valores extremos por zona**")
opciones = {nombre(c): c for c in ["incidencia_dengue_100k", "temp_media", "precip_mm", "humedad_rel"]}
var = opciones[st.selectbox("Variable", list(opciones), key="caja")]
fig = px.box(df, x="zona", y=var, color="zona", points=False, height=400,
             labels={"zona": "Zona geográfica", var: nombre(var)})
fig.update_layout(showlegend=False)
st.plotly_chart(fig, width="stretch")
st.caption("La caja contiene el 50 % central de las semanas; los bigotes y puntos señalan valores atípicos.")

seccion(5, "Análisis exploratorio", "exploracion",
        "Distribución de las variables y relación del dengue con el clima y con El Niño costero.")
lab = etiquetado.copy()
lab["condicion"] = np.where(lab["icen_lag2m"] >= 0.4, "Con El Niño costero (2 meses antes)", "Sin El Niño costero")
tasa = (lab.groupby(["zona", "condicion"])["brote_dengue"].mean() * 100).round(1).reset_index()
fig = px.bar(tasa, x="zona", y="brote_dengue", color="condicion", barmode="group", text="brote_dengue", height=430,
             color_discrete_map={"Con El Niño costero (2 meses antes)": AZUL, "Sin El Niño costero": GRIS},
             labels={"brote_dengue": "% de semanas con brote", "zona": "Zona geográfica", "condicion": ""},
             title="Semanas con brote de dengue según El Niño costero, por zona geográfica")
fig.update_traces(texttemplate="%{text} %")
fig.update_layout(legend=dict(orientation="h", y=-0.2))
st.plotly_chart(fig, width="stretch")
st.caption("En la costa la proporción de semanas con brote aumenta con El Niño costero; en la Amazonía disminuye.")

c1, c2 = st.columns(2)
num = list(CORTOS)[:-1]
opciones = {nombre(c): c for c in num}
var = opciones[c1.selectbox("Histograma de la variable", list(opciones), index=3, key="histo")]
c1.plotly_chart(px.histogram(df, x=var, nbins=50, color_discrete_sequence=[AZUL], height=380,
                             labels={var: nombre(var), "count": "Cantidad de semanas"}).update_layout(
                                 yaxis_title="Cantidad de semanas"), width="stretch")
est = df[df["anio"] <= 2023].groupby("semana")[["casos_dengue", "ira_menores5"]].mean().reset_index()
fig = go.Figure()
fig.add_scatter(x=est["semana"], y=est["casos_dengue"], name="Dengue (casos)", line=dict(color=AZUL))
fig.add_scatter(x=est["semana"], y=est["ira_menores5"], name="Infecciones respiratorias", yaxis="y2",
                line=dict(color=ROJO, dash="dot"))
fig.update_layout(title="Estacionalidad: casos promedio por semana epidemiológica", height=380, xaxis_title="Semana del año (1 = enero)",
                  yaxis=dict(title="Dengue: casos por semana"),
                  yaxis2=dict(title="Infecciones respiratorias", overlaying="y", side="right"),
                  legend=dict(orientation="h", y=-0.3))
c2.plotly_chart(fig, width="stretch")
st.caption("Dengue: mayor número de casos en enero–mayo. Infecciones respiratorias: mayor número en mayo–agosto.")

st.markdown("**Correlación de Spearman** (1 = relación directa, −1 = relación inversa, 0 = sin relación)")
corr = lab[list(CORTOS)].corr(method="spearman").round(2).rename(index=CORTOS, columns=CORTOS)
st.plotly_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, height=620),
                width="stretch")
with st.expander("Estadísticos descriptivos"):
    est_tab = df[num].describe().T.round(2).rename(index=nombre)
    est_tab.columns = ["Semanas con dato", "Promedio", "Desviación", "Mínimo", "25 %", "Mediana", "75 %", "Máximo"]
    st.dataframe(est_tab, width="stretch")

seccion(6, "Balanceo de datos", "balanceo",
        "El 13 % de las semanas tiene brote (clases desbalanceadas). Se compararon tres técnicas de balanceo frente "
        "al entrenamiento sin balanceo, midiendo la proporción de brotes reales detectados en el periodo de prueba.")
dist, res = leer("balanceo_distribucion.csv"), leer("balanceo_resultados.csv")
if dist is None or res is None:
    falta("balanceo_resultados.csv")
else:
    c1, c2 = st.columns(2)
    d = dist.rename(columns={"sin_brote": "Semanas sin brote", "con_brote": "Semanas con brote"}).melt(
        "tecnica", var_name="Tipo de semana", value_name="Ejemplos")
    c1.plotly_chart(px.bar(d, x="tecnica", y="Ejemplos", color="Tipo de semana", barmode="group", height=400,
                           color_discrete_map={"Semanas sin brote": GRIS, "Semanas con brote": AZUL},
                           labels={"tecnica": "Técnica"}, title="Registros de entrenamiento por clase"), width="stretch")
    r = res[["modelo", "recall", "f1"]].rename(columns={"recall": METRICAS["recall"], "f1": METRICAS["f1"]}).melt(
        "modelo", var_name="Medida", value_name="Valor")
    c2.plotly_chart(px.bar(r, x="modelo", y="Valor", color="Medida", barmode="group", height=400, text_auto=".2f",
                           labels={"modelo": "Técnica"}, title="Resultados en el periodo de prueba 2022–2024"), width="stretch")
    mejor = res.sort_values("f1", ascending=False).iloc[0]
    peor = res[res["modelo"] == "Sin balanceo"]
    texto = (f"Sin balanceo: {peor['recall'].iloc[0]:.0%} de brotes detectados. " if len(peor) else "")
    st.success(texto + f"{mejor['modelo']}: {mejor['recall']:.0%} de brotes detectados (técnica seleccionada).")
    with st.expander("Tabla de métricas por técnica"):
        tabla(res[["modelo", "accuracy", "precision", "recall", "f1", "roc_auc"]].rename(columns={"modelo": "Técnica"}))
    st.caption("Submuestreo: reducción aleatoria de la clase mayoritaria. Sobremuestreo: replicación de la clase "
               "minoritaria. Pesos por clase: mayor peso a los errores en la clase minoritaria.")

seccion(7, "Clasificación", "clasificacion",
        "Cuatro modelos de clasificación entrenados con 2005–2021 y evaluados con 2022–2024. Variable objetivo: "
        "brote de dengue en el departamento y semana. Predictoras: clima, índices de El Niño y ubicación.")
met = leer("clasificacion_metricas.csv")
if met is None:
    falta("clasificacion_metricas.csv")
else:
    m = met.melt("modelo", value_vars=["accuracy", "precision", "recall", "f1", "roc_auc"], var_name="medida",
                 value_name="Valor")
    m["Medida"] = m["medida"].map(METRICAS)
    st.plotly_chart(px.bar(m, x="Medida", y="Valor", color="modelo", barmode="group", height=420, text_auto=".2f",
                           labels={"modelo": "Modelo"}, title="Métricas de los modelos de clasificación"),
                    width="stretch")
    st.markdown("""
| Medida | Definición |
|---|---|
| **Exactitud** | Proporción de semanas clasificadas correctamente. |
| **Precisión** | Proporción de alertas que correspondieron a brotes reales. |
| **Brotes detectados (sensibilidad)** | Proporción de brotes reales identificados por el modelo. |
| **Equilibrio F1** | Media armónica de precisión y sensibilidad. |
| **AUC-ROC** | Capacidad de separar semanas con y sin brote (0,5 = azar; 1 = separación perfecta). |
""")
    c1, c2 = st.columns(2)
    sel = c1.selectbox("Matriz de confusión del modelo", met["modelo"], key="matriz")
    f = met[met["modelo"] == sel].iloc[0]
    cm = np.array([[f["tn"], f["fp"]], [f["fn"], f["tp"]]])
    textos = [[f"Sin brote, correcto<br><b>{f['tn']:,}</b>", f"Falsa alarma<br><b>{f['fp']:,}</b>"],
              [f"Brote no detectado<br><b>{f['fn']:,}</b>", f"Brote detectado<br><b>{f['tp']:,}</b>"]]
    fig = go.Figure(go.Heatmap(z=cm, x=["Predicción: sin brote", "Predicción: brote"],
                               y=["Real: sin brote", "Real: brote"], text=textos,
                               texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_layout(title=f"Matriz de confusión · {sel}", height=380, yaxis_autorange="reversed")
    c1.plotly_chart(fig, width="stretch")
    pred = leer("clasificacion_pred_test.csv")
    if pred is not None:
        from sklearn.metrics import roc_auc_score, roc_curve
        fpr, tpr, _ = roc_curve(pred["label"], pred["prob_brote"])
        auc = roc_auc_score(pred["label"], pred["prob_brote"])
        fig = go.Figure()
        fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"Modelo seleccionado (AUC = {auc:.2f})", line=dict(color=AZUL))
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Referencia (azar)", line=dict(dash="dash", color=GRIS))
        fig.update_layout(title="Curva ROC", height=380,
                          xaxis_title="Falsas alarmas (proporción)", yaxis_title="Brotes detectados (proporción)",
                          legend=dict(orientation="h", y=-0.3))
        c2.plotly_chart(fig, width="stretch")
    hp = leer("hiperparametros_rf.csv")
    if hp is not None:
        with st.expander("Ajuste de hiperparámetros del Random Forest"):
            st.markdown("Validación cruzada de 3 pliegues sobre el conjunto de entrenamiento; criterio de selección: "
                        "mayor AUC.")
            st.dataframe(hp.sort_values("auc_cv", ascending=False).rename(columns={
                "numTrees": "Número de árboles", "maxDepth": "Profundidad máxima", "auc_cv": "AUC promedio"}),
                width="stretch", hide_index=True)

imp = leer("importancia_variables.csv")
if imp is not None:
    st.subheader("Importancia de variables (Random Forest)")
    top = imp.sort_values("rf", ascending=False).head(12).copy()
    top["Dato"] = top["variable"].map(nombre)
    top["Importancia (%)"] = (top["rf"] / imp["rf"].sum() * 100).round(1)
    st.plotly_chart(px.bar(top.sort_values("Importancia (%)"), x="Importancia (%)", y="Dato", orientation="h",
                           text="Importancia (%)", color_discrete_sequence=[AZUL], height=460, labels={"Dato": ""}),
                    width="stretch")
    st.caption("Importancia relativa de cada variable en el modelo Random Forest (suma = 100 %).")

seccion(8, "Árbol de decisión", "arbol",
        "Reglas del árbol de decisión (profundidad máxima 5) con los nombres de las variables.")
reglas = leer("arbol_reglas.txt")
if reglas is None:
    falta("arbol_reglas.txt")
else:
    texto = "\n".join(reglas.splitlines()[1:])
    for var_ in sorted(set(re.findall(r"\(([^()]+?) (?:<=|>|not in|in) ", texto)), key=len, reverse=True):
        texto = texto.replace(f"({var_} ", f"({nombre(var_)} ")
    texto = (texto.replace("not in {1.0}", "= No").replace("not in {0.0}", "= Sí").replace("in {1.0}", "= Sí")
             .replace("in {0.0}", "= No").replace("If (", "Si (").replace("Else (", "Si no (")
             .replace("Predict: 1.0", "→ HAY BROTE").replace("Predict: 0.0", "→ sin brote"))
    st.code(texto, language="text")
    st.caption("Lectura: cada nivel de sangría es una condición; si se cumple se continúa en el nivel inferior, si no, "
               "en el “Si no” del mismo nivel. Cada camino termina en la clase predicha.")

seccion(9, "Regresión", "regresion",
        "Estimación de la <b>incidencia de dengue por cada 100 mil habitantes</b> (escala logarítmica). Dos modelos "
        "evaluados con el periodo de prueba 2022–2024.")
met_r, pred_r = leer("regresion_metricas.csv"), leer("regresion_pred_test.csv")
if met_r is None:
    falta("regresion_metricas.csv")
else:
    c1, c2 = st.columns(2)
    mm = met_r.melt("modelo", var_name="medida", value_name="Valor")
    mm["Medida"] = mm["medida"].map(METRICAS)
    c1.plotly_chart(px.bar(mm, x="Medida", y="Valor", color="modelo", barmode="group", height=400, text_auto=".2f",
                           labels={"modelo": "Modelo"}, title="Métricas de regresión"),
                    width="stretch")
    if pred_r is not None:
        fig = px.scatter(pred_r, x="real_log", y="pred_log", opacity=0.35, color_discrete_sequence=[AZUL], height=400,
                         labels={"real_log": "Casos reales (escala logarítmica)",
                                 "pred_log": "Casos estimados (escala logarítmica)"},
                         title="Incidencia real vs. estimada (Random Forest)")
        lim = float(max(pred_r["real_log"].max(), pred_r["pred_log"].max()))
        fig.add_scatter(x=[0, lim], y=[0, lim], mode="lines", line=dict(dash="dash", color=GRIS), name="Real = estimado")
        c2.plotly_chart(fig, width="stretch")
    r2 = met_r["r2"].max()
    st.info(f"R² del mejor modelo: {max(r2, 0):.2f}. Las variables climáticas explican una parte limitada de la "
            "variación de la incidencia semanal.")

seccion(10, "Clustering", "clustering",
        "Agrupamiento no supervisado (K-Means) de los 25 departamentos según clima, incidencia, porcentaje de semanas "
        "con brote y sensibilidad a El Niño costero.")
k, cl = leer("clustering_k.csv"), leer("clusters_departamentos.csv")
if k is None or cl is None:
    falta("clusters_departamentos.csv")
else:
    orden = cl.groupby("cluster")["pct_brote"].mean().sort_values(ascending=False).index
    etiquetas = {c: f"Grupo {i + 1}" for i, c in enumerate(orden)}
    if len(orden) >= 2:
        etiquetas[orden[0]] += " (más riesgo)"
        etiquetas[orden[-1]] += " (menos riesgo)"
    cl["Grupo"] = cl["cluster"].map(etiquetas)
    c1, c2 = st.columns([3, 2])
    fig = px.scatter_geo(cl, lat="lat", lon="lon", color="Grupo", hover_name="departamento", size="pct_brote",
                         size_max=28, height=540, hover_data={"lat": False, "lon": False, "pct_brote": ":.1f"},
                         labels={"pct_brote": "% de semanas con brote"})
    fig.update_geos(fitbounds="locations", showcountries=True, countrycolor="#666", showland=True, landcolor="#f5f5f4")
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.05))
    c1.plotly_chart(fig, width="stretch")
    perfil = cl.groupby("Grupo")[["temp_media", "precip_semanal", "humedad", "incidencia_media", "pct_brote",
                                   "sensibilidad_fen"]].mean().round(1).reset_index()
    perfil.columns = ["Grupo", "Temperatura promedio (°C)", "Lluvia por semana (mm)", "Humedad (%)",
                      "Casos por 100 mil hab. por semana", "% de semanas con brote",
                      "Aumento de brotes con El Niño (puntos %)"]
    c2.markdown("**Perfil promedio por grupo**")
    c2.dataframe(perfil.set_index("Grupo").T, width="stretch")
    c2.markdown("**Departamentos por grupo**")
    for g, sub in cl.groupby("Grupo"):
        c2.markdown(f"- **{g}:** " + ", ".join(sorted(sub["departamento"])))
    with st.expander("Selección del número de grupos (K = 2 a 6)"):
        st.markdown("**Silhouette:** separación entre grupos (mayor es mejor). "
                    "**Davies-Bouldin:** similitud entre grupos (menor es mejor).")
        kk = k.rename(columns={"k": "Número de grupos", "silhouette": "Silhouette", "davies_bouldin": "Davies-Bouldin",
                               "inercia": "Dispersión interna"})
        a, b = st.columns(2)
        a.plotly_chart(px.line(kk, x="Número de grupos", y="Silhouette", markers=True, height=300), width="stretch")
        b.plotly_chart(px.line(kk, x="Número de grupos", y="Dispersión interna", markers=True, height=300,
                               title="Método del codo"), width="stretch")
        st.dataframe(kk, width="stretch", hide_index=True)

seccion(11, "Riesgo durante El Niño 2026", "prediccion",
        "Probabilidad de brote estimada por el modelo Random Forest para cada departamento durante El Niño costero "
        "de 2026, comparada con los casos reportados por el CDC Perú hasta la semana epidemiológica 33.")
res26, pred26 = leer("prediccion_resumen_2026.csv"), leer("prediccion_2025_2026.csv")
if res26 is None or pred26 is None:
    falta("prediccion_resumen_2026.csv")
else:
    res26 = res26.sort_values("prob_media_2026", ascending=False)
    res26["Riesgo"] = pd.cut(res26["prob_media_2026"], [-1, 0.5, 0.7, 2], labels=["Bajo", "Medio", "Alto"]).astype(str)
    c1, c2 = st.columns([3, 2])
    fig = px.scatter_geo(res26, lat="lat", lon="lon", color="prob_media_2026", size="prob_media_2026",
                         hover_name="departamento", color_continuous_scale="Reds", size_max=30, height=560,
                         hover_data={"lat": False, "lon": False, "prob_media_2026": ":.0%"},
                         labels={"prob_media_2026": "Probabilidad de brote"})
    fig.update_geos(fitbounds="locations", showcountries=True, countrycolor="#666", showland=True, landcolor="#f5f5f4")
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), coloraxis_colorbar=dict(tickformat=".0%"))
    c1.plotly_chart(fig, width="stretch")
    vista26 = pd.DataFrame({
        "Departamento": res26["departamento"], "Riesgo": res26["Riesgo"],
        "Probabilidad de brote": (res26["prob_media_2026"] * 100).round(0).astype(int).astype(str) + " %",
        "Semanas en alerta": res26["semanas_alerta"].astype(int),
        "Casos reales 2026 (hasta ago.)": res26["casos_dengue_2026_hasta_SE33"]})
    c2.dataframe(vista26, width="stretch", hide_index=True, height=560)

    deps26 = sorted(pred26["departamento"].unique())
    dep = st.selectbox("Departamento", deps26,
                       index=deps26.index("Piura") if "Piura" in deps26 else 0, key="dep26")
    p = pred26[pred26["departamento"] == dep].sort_values("fecha_inicio")
    fig = go.Figure()
    fig.add_scatter(x=p["fecha_inicio"], y=p["prob_brote"], name="Probabilidad de brote", line=dict(color=AZUL))
    fig.add_scatter(x=p["fecha_inicio"], y=p["icen_aprox"], name="Calentamiento del mar (°C)", yaxis="y2",
                    line=dict(color=ROJO, dash="dot"))
    fig.update_layout(height=400, title=f"{dep}: riesgo semanal y calentamiento del mar, 2025–2026",
                      yaxis=dict(title="Probabilidad de brote", range=[0, 1], tickformat=".0%"),
                      yaxis2=dict(title="Calentamiento del mar (°C)", overlaying="y", side="right"),
                      legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")

seccion(12, "Conclusiones", "conclusiones", "")
st.markdown("""
- **El Niño costero se asocia con más brotes en la costa:** la proporción de semanas con brote se multiplica aproximadamente por cuatro en la costa norte y centro.
- **Alerta anticipada:** el modelo utiliza clima de hasta 4 semanas antes e índices del mar de 2 meses antes.
- **Balanceo de datos:** sin balanceo el modelo detecta muy pocos brotes; con submuestreo detecta la mayoría.
- **Regresión:** la estimación del número de casos tiene menor desempeño que la clasificación de brote.
- **2026:** los departamentos de mayor riesgo estimado pertenecen a la costa norte y coinciden con los de mayor número de casos reportados.
- **Limitación:** en la Amazonía (por ejemplo, San Martín) el riesgo estimado es menor que el observado.
""")
st.caption("Fuentes: CDC Perú – Ministerio de Salud (datos abiertos de vigilancia de dengue e IRA), NASA POWER, "
           "NOAA Climate Prediction Center, INEI. Proyecto del curso Big Data 2026-I.")