"""Construye el dataset integrado: riesgo de brotes (dengue e IRA) y anomalías climáticas del FEN, Perú 2000-2026.

Unidad de análisis: departamento x semana epidemiológica.
Uso: python3 -I build_dataset.py <dir_repo_dengue> <csv_iras> <csv_poblacion> <dir_work>
"""
import sys, glob, os, re
import numpy as np
import pandas as pd
from epiweeks import Week, Year

REPO, IRA_CSV, POB_CSV, WORK = sys.argv[1:5]
OUT = os.path.join(WORK, "out")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- calendario epidemiológico
rows = []
for y in range(2000, 2027):
    for w in Year(y).iterweeks():
        rows.append((y, w.week, pd.Timestamp(w.startdate()), pd.Timestamp(w.enddate())))
cal = pd.DataFrame(rows, columns=["anio", "semana", "fecha_inicio", "fecha_fin"])
cal = cal[cal.fecha_fin <= "2026-11-30"]                # solo semanas completas con clima
semanas_53 = set(cal.loc[cal.semana == 53, "anio"])

deptos = pd.read_csv(os.path.join(WORK, "deptos.csv"), dtype={"departamento_id": str})
zonas = pd.read_csv(os.path.join(REPO, "data/reference/departamentos.csv"), dtype={"departamento_id": str})
deptos = deptos.merge(zonas[["departamento_id", "zona"]], on="departamento_id", how="left")
grid = deptos[["departamento_id"]].merge(cal, how="cross")

def fold53(df, col_y="anio", col_w="semana"):
    """Semana 53 en años que solo tienen 52 semanas epidemiológicas -> se suma a la 52; semana 0 -> 1."""
    df.loc[(df[col_w] == 53) & (~df[col_y].isin(semanas_53)), col_w] = 52
    df.loc[df[col_w] == 0, col_w] = 1
    return df

# ---------------------------------------------------------------- dengue (CDC Perú, 2000-2024)
fc = pd.read_csv(os.path.join(REPO, "data/curated/fact_caso.csv"), dtype={"ubigeo": str})
forma = pd.read_csv(os.path.join(REPO, "data/curated/dim_forma_clinica.csv"))
fc = fc.merge(forma[["forma_clinica_id", "alarma_o_grave"]], on="forma_clinica_id")
fc["departamento_id"] = fc.ubigeo.str[:2]
fc["casos_ag"] = fc.casos * fc.alarma_o_grave
fc = fold53(fc)
den = fc.groupby(["departamento_id", "anio", "semana"], as_index=False).agg(
    casos_dengue=("casos", "sum"), casos_dengue_alarma_grave=("casos_ag", "sum"))
print("dengue total:", den.casos_dengue.sum())

# ---------------------------------------------------------------- IRA (CDC Perú, 2000-2023)
ira = pd.read_csv(IRA_CSV, dtype={"iddpto": str}, usecols=["iddpto", "ano", "semana", "ira_no_neumonia",
                                                           "neumonias_men5", "neumonias_60mas"])
ira = ira.rename(columns={"iddpto": "departamento_id", "ano": "anio"})
ira["departamento_id"] = ira.departamento_id.str.zfill(2)
ira = fold53(ira)
ira = ira.groupby(["departamento_id", "anio", "semana"], as_index=False).agg(
    ira_menores5=("ira_no_neumonia", "sum"), neumonia_menores5=("neumonias_men5", "sum"),
    neumonia_mayores60=("neumonias_60mas", "sum"))
print("IRA total:", ira.ira_menores5.sum())

# ---------------------------------------------------------------- clima diario (NASA POWER) -> semanal
clim, elev = [], {}
for f in sorted(glob.glob(os.path.join(WORK, "clima", "*.csv"))):
    dep = os.path.basename(f)[:2]
    txt = open(f, encoding="utf-8").read()
    elev[dep] = float(re.search(r"= ([\d.]+) meters", txt).group(1))
    d = pd.read_csv(f, skiprows=txt.split("\n").index("-END HEADER-") + 1)
    d = d.replace(-999, np.nan)
    d["fecha"] = pd.to_datetime(d.YEAR.astype(str), format="%Y") + pd.to_timedelta(d.DOY - 1, unit="D")
    d["departamento_id"] = dep
    clim.append(d)
clim = pd.concat(clim)
wk = clim.fecha.map(lambda x: Week.fromdate(x.date()))
clim["anio"] = wk.map(lambda w: w.year); clim["semana"] = wk.map(lambda w: w.week)
cw = clim.groupby(["departamento_id", "anio", "semana"], as_index=False).agg(
    temp_media=("T2M", "mean"), temp_max=("T2M_MAX", "max"), temp_min=("T2M_MIN", "min"),
    precip_mm=("PRECTOTCORR", "sum"), humedad_rel=("RH2M", "mean"), dias_clima=("T2M", "count"))

# ---------------------------------------------------------------- índices ENSO (NOAA CPC)
oni = pd.read_csv(os.path.join(WORK, "oni.txt"), sep=r"\s+")
seas_mid = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6, "JJA": 7, "JAS": 8, "ASO": 9,
            "SON": 10, "OND": 11, "NDJ": 12}
oni["mes"] = oni.SEAS.map(seas_mid)
oni = oni.rename(columns={"YR": "anio", "ANOM": "oni"})[["anio", "mes", "oni"]]
sst = pd.read_csv(os.path.join(WORK, "sstoi.txt"), sep=r"\s+")
sst.columns = ["anio", "mes", "n12", "nino12_anom", "n3", "nino3_anom", "n4", "nino4_anom", "n34", "nino34_anom"]
sst = sst[["anio", "mes", "nino12_anom"]].sort_values(["anio", "mes"])
# ICEN aproximado: media móvil centrada de 3 meses de la anomalía Niño 1+2 (en el último mes, con lo disponible)
sst["icen_aprox"] = sst.nino12_anom.rolling(3, center=True, min_periods=2).mean()
enso = sst.merge(oni, on=["anio", "mes"], how="left")
enso["fecha_mes"] = pd.to_datetime(dict(year=enso.anio, month=enso.mes, day=1))
enso = enso.sort_values("fecha_mes")
enso["icen_lag2m"] = enso.icen_aprox.shift(2)
enso["oni_lag2m"] = enso.oni.shift(2)

def categoria_icen(v):
    # Umbrales de la definición operacional ENFEN (2012) / Takahashi et al. (2014)
    if pd.isna(v): return None
    if v > 3.0: return "Cálida extraordinaria"
    if v > 1.7: return "Cálida fuerte"
    if v > 1.0: return "Cálida moderada"
    if v >= 0.4: return "Cálida débil"
    if v < -1.4: return "Fría fuerte"
    if v < -1.2: return "Fría moderada"
    if v < -1.0: return "Fría débil"
    return "Neutra"

# ---------------------------------------------------------------- población por departamento
pob = pd.read_csv(POB_CSV).rename(columns={"Year": "anio", "Population": "poblacion"})
pob["departamento_id"] = pob.iddpto.astype(str).str.zfill(2)
pob = pob[["departamento_id", "anio", "poblacion"]]
ext = []
for dep, g in pob.groupby("departamento_id"):
    g = g.set_index("anio").poblacion
    r = (g[2023] / g[2018]) ** (1 / 5)                  # crecimiento anual medio 2018-2023
    for y in (2024, 2025, 2026):
        ext.append((dep, y, g[2023] * r ** (y - 2023)))
pob = pd.concat([pob, pd.DataFrame(ext, columns=pob.columns)])

# ---------------------------------------------------------------- integración
df = (grid.merge(den, how="left", on=["departamento_id", "anio", "semana"])
          .merge(ira, how="left", on=["departamento_id", "anio", "semana"])
          .merge(cw, how="left", on=["departamento_id", "anio", "semana"])
          .merge(pob, how="left", on=["departamento_id", "anio"]))
df["fecha_media"] = df.fecha_inicio + pd.Timedelta(days=3)
df["mes"] = df.fecha_media.dt.month
df["fecha_mes"] = df.fecha_media.dt.to_period("M").dt.to_timestamp()
df = df.merge(enso.drop(columns=["anio", "mes"]), on="fecha_mes", how="left")
df = df.merge(deptos[["departamento_id", "departamento", "capital", "zona", "lat", "lon"]], on="departamento_id")
df["altitud_m"] = df.departamento_id.map(elev)

# Casos: 0 donde la fuente cubre el año y no hubo notificación; NaN fuera de la cobertura
df.loc[df.anio <= 2024, ["casos_dengue", "casos_dengue_alarma_grave"]] = \
    df.loc[df.anio <= 2024, ["casos_dengue", "casos_dengue_alarma_grave"]].fillna(0)
cols_ira = ["ira_menores5", "neumonia_menores5", "neumonia_mayores60"]
df.loc[df.anio <= 2023, cols_ira] = df.loc[df.anio <= 2023, cols_ira].fillna(0)

df = df.sort_values(["departamento_id", "fecha_inicio"]).reset_index(drop=True)
g = df.groupby("departamento_id")

# ---------------------------------------------------------------- variables derivadas
df["incidencia_dengue_100k"] = df.casos_dengue / df.poblacion * 1e5
df["tasa_ira_100k"] = df.ira_menores5 / df.poblacion * 1e5
clim_ref = df[df.anio.between(2000, 2024)].groupby(["departamento_id", "semana"])[["temp_media", "precip_mm"]].mean()
clim_ref.columns = ["temp_clim", "precip_clim"]
df = df.merge(clim_ref, on=["departamento_id", "semana"], how="left")
df["temp_anom"] = df.temp_media - df.temp_clim
df["precip_anom"] = df.precip_mm - df.precip_clim
df = df.sort_values(["departamento_id", "fecha_inicio"]).reset_index(drop=True)
g = df.groupby("departamento_id")
df["temp_media_lag2"] = g.temp_media.shift(2)
df["temp_media_lag4"] = g.temp_media.shift(4)
df["temp_anom_lag4"] = g.temp_anom.shift(4)
df["humedad_rel_lag2"] = g.humedad_rel.shift(2)
df["precip_acum4_lag2"] = g.precip_mm.transform(lambda s: s.shift(2).rolling(4).sum())
df["precip_anom_acum4_lag2"] = g.precip_anom.transform(lambda s: s.shift(2).rolling(4).sum())
df["casos_dengue_lag1"] = g.casos_dengue.shift(1)
df["casos_dengue_lag2"] = g.casos_dengue.shift(2)
df["ira_menores5_lag1"] = g.ira_menores5.shift(1)
df["categoria_icen"] = df.icen_aprox.map(categoria_icen)
df["fen_costero"] = (df.icen_aprox >= 0.4).astype(int)

# ---------------------------------------------------------------- canal endémico -> variables objetivo
# Mismo método que el tablero (repo dengue-peru-analytics): P90 de los 5 años previos en la misma semana y
# sus dos vecinas; brote = casos > umbral y casos >= mínimo.
def canal(col, last_year, min_cases):
    out = []
    years = list(range(2000, last_year + 1))
    for dep, gg in df[df.anio <= last_year].groupby("departamento_id"):
        m = np.zeros((len(years), 53))
        for y, w, n in gg[["anio", "semana", col]].itertuples(index=False):
            m[years.index(y), w - 1] = n
        for yi, y in enumerate(years):
            if yi < 5:
                continue
            hist = m[yi - 5:yi]
            nw = 53 if y in semanas_53 else 52
            for w in range(nw):
                win = hist[:, max(w - 1, 0):min(w + 2, 53)].ravel()
                p50, p90 = np.percentile(win, (50, 90))
                n = m[yi, w]
                out.append((dep, y, w + 1, p50, p90, int(n > p90 and n >= min_cases)))
    return pd.DataFrame(out, columns=["departamento_id", "anio", "semana", "mediana_hist", "umbral", "brote"])

cd = canal("casos_dengue", 2024, 10).rename(columns={"mediana_hist": "mediana_hist_dengue",
                                                     "umbral": "umbral_dengue", "brote": "brote_dengue"})
ci = canal("ira_menores5", 2023, 10).rename(columns={"mediana_hist": "mediana_hist_ira",
                                                     "umbral": "umbral_ira", "brote": "brote_ira"})
df = df.merge(cd, how="left", on=["departamento_id", "anio", "semana"]).merge(
    ci, how="left", on=["departamento_id", "anio", "semana"])

df["conjunto"] = np.select(
    [df.anio < 2005, df.anio <= 2023, df.anio == 2024],
    ["historia_canal", "entrenamiento", "dengue_sin_ira"], "prediccion_fen_2025_2026")

cols = ["departamento_id", "departamento", "capital", "zona", "lat", "lon", "altitud_m",
        "anio", "semana", "mes", "fecha_inicio", "fecha_fin", "conjunto", "poblacion",
        "casos_dengue", "casos_dengue_alarma_grave", "incidencia_dengue_100k", "casos_dengue_lag1", "casos_dengue_lag2",
        "ira_menores5", "neumonia_menores5", "neumonia_mayores60", "tasa_ira_100k", "ira_menores5_lag1",
        "temp_media", "temp_max", "temp_min", "precip_mm", "humedad_rel", "temp_anom", "precip_anom",
        "temp_media_lag2", "temp_media_lag4", "temp_anom_lag4", "humedad_rel_lag2", "precip_acum4_lag2",
        "precip_anom_acum4_lag2",
        "oni", "oni_lag2m", "nino12_anom", "icen_aprox", "icen_lag2m", "categoria_icen", "fen_costero",
        "umbral_dengue", "umbral_ira",
        "brote_dengue", "brote_ira"]
df = df[cols]
df["fecha_inicio"] = df.fecha_inicio.dt.date; df["fecha_fin"] = df.fecha_fin.dt.date
df["poblacion"] = df.poblacion.round().astype("Int64")
for c in df.columns:
    if df[c].dtype == float:
        df[c] = df[c].round(2)
for c in ["casos_dengue", "casos_dengue_alarma_grave", "casos_dengue_lag1", "casos_dengue_lag2", "ira_menores5",
          "neumonia_menores5", "neumonia_mayores60", "ira_menores5_lag1", "brote_dengue", "brote_ira"]:
    df[c] = df[c].astype("Int64")

path = os.path.join(OUT, "dataset_brotes_fen_peru_2000_2026.csv")
df.to_csv(path, index=False, encoding="utf-8")
print("filas:", len(df), "columnas:", df.shape[1], "MB:", round(os.path.getsize(path) / 1e6, 2))
