"""Estimación horaria del PVPC (tarifa 2.0TD) de los próximos días, con LightGBM, sin gas natural.

Variables (API ESIOS): PVPC, demanda en consumo y previsiones D+1 (del día anterior) de generación solar y eólica.
  Fase 1: aprende cómo afectan demanda, solar, eólica, festivos y la tendencia reciente del propio PVPC (precio del
          día anterior y media de la última semana) al PVPC, validando año a año y en euros constantes.
  Fase 2: pide cuántos días estimar (desde mañana), proyecta solar, eólica y demanda de esos días con un LightGBM
          para cada una (usando lo que ESIOS ya haya publicado)
          y, con ellas, estima el PVPC día a día: el precio estimado de cada día alimenta la tendencia del siguiente.
  Fase 3: muestra el PVPC estimado de cada tramo horario.
Requiere: pandas, numpy, requests, lightgbm, y ESIOS_TOKEN (variable de entorno o se pide al ejecutar).
Los ids de los indicadores se buscan por nombre en indicadores_esios.csv (misma carpeta).
"""
from __future__ import annotations  # anotaciones como `list[str]` en Python < 3.9

import functools
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

# --- Configuración ---------------------------------------------------------------
PRIMER_DIA = "2018-01-01"  # solar, eólica y demanda no dependen del precio: todo su histórico mejora sus proyecciones
PRIMER_DIA_PVPC = "2021-06-01"  # el PVPC 2.0TD arranca este día; antes, el indicador corresponde a otra tarifa
PRIMER_ANIO = int(PRIMER_DIA[:4])
TZ = "Europe/Madrid"
API = "https://api.esios.ree.es"
CACHE = Path("cache_esios")  # descargas de días cerrados (compartida con el estimador del spot)
TOKEN = ""  # se rellena al arrancar

CSV_INDICADORES = "indicadores_esios.csv"
INDICADORES = {  # variable: (nombre del indicador en el CSV, geo_id o None si no hay que filtrar)
    "precio": ("Término de facturación de energía activa del PVPC 2.0TD", 8741),  # 8741 = Península
    "demanda": ("Demanda en consumo", None),
    # Previsiones D+1: las publica REE a las 11:00 del día anterior, una hora antes del cierre del mercado diario;
    # son las que ve el mercado al fijar el precio de cada día, y las que se usan en el aprendizaje y en la estimación
    "solar": ("Previsión diaria D+1 fotovoltaica", None),
    "eolica": ("Previsión diaria D+1 eólica", None),
    # La demanda en consumo es un dato medido: para días futuros se usa la previsión de demanda de ESIOS
    "demanda_prevista": ("Demanda prevista Peninsular", None),
}
HISTORICAS = ["precio", "demanda", "solar", "eolica"]  # variables con las que aprende el modelo
EXPLICATIVAS = ["solar", "eolica", "demanda"]

TENDENCIA = ["precio_ayer", "nivel_7d"]  # precio de la misma hora el día anterior y media de los 7 días anteriores
DIAS_TENDENCIA = 7
FEATURES_PRECIO = EXPLICATIVAS + ["mes", "hora", "dia_semana", "festivo"] + TENDENCIA
MONOTONIA = [-1, -1, 1, 0, 0, 0, 0, 1, 1]  # más solar/eólica -> precio menor; más demanda o precio reciente -> mayor
FEATURES_CALENDARIO = ["dia_anio", "hora", "dia_semana", "festivo"]
# Inflación anual en España (IPC, INE, variación diciembre sobre diciembre). 2026 es provisional: última tasa
# interanual conocida (octubre, avance). Para los años sin dato se asume INFLACION_FUTURA, un 3 % anual:
# entre la inflación subyacente actual (~3 %) y el objetivo del BCE (2 %), pues la tasa general (4,9 %) debería moderarse.
INFLACION = {2018: 0.012, 2019: 0.008, 2020: -0.005, 2021: 0.065, 2022: 0.057, 2023: 0.031,
             2024: 0.028, 2025: 0.029, 2026: 0.049}
INFLACION_FUTURA = 0.03
# Festivos nacionales de fecha fija (mes, día). Como en los peajes del PVPC (Circular 3/2020 de la CNMC), solo
# estos pasan a periodo valle (P3) todo el día: el Viernes Santo, sin fecha fija, y los festivos autonómicos no.
FESTIVOS_FIJOS = [(1, 1), (1, 6), (5, 1), (8, 15), (10, 12), (11, 1), (12, 6), (12, 8), (12, 25)]
VIDA_MEDIA = 2  # años; peso de cada año = 0.5**(antigüedad/VIDA_MEDIA), para seguir la tendencia actual
PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
              random_state=42, verbose=-1)  # regularización alta: evita sobreajustar
PARAMS_PROYECCION = {**PARAMS, "n_estimators": 300, "learning_rate": 0.05, "min_child_samples": 200}


# --- Datos de ESIOS ----------------------------------------------------------------
def _get(ruta: str, **params) -> dict:
    """GET a ESIOS con 3 reintentos; si responde con error, muestra el motivo que da ESIOS."""
    for intento in range(3):
        try:
            r = requests.get(f"{API}/{ruta}", params=params, timeout=120,
                             headers={"Accept": "application/json", "x-api-key": TOKEN})
            break
        except requests.exceptions.RequestException:
            if intento == 2:
                raise
    if not r.ok:
        pista = f" (¿token no válido o mal copiado? Longitud recibida: {len(TOKEN)})" if r.status_code in (401, 403) else ""
        raise RuntimeError(f"ESIOS {ruta}: HTTP {r.status_code} - {r.text[:300]}{pista}")
    return r.json()


@functools.lru_cache(maxsize=None)
def id_indicador(nombre: str) -> int:
    """Id del indicador cuyo nombre coincide con `nombre` (exacto o, si no, parcial) en el CSV."""
    tabla = pd.read_csv(CSV_INDICADORES, encoding="utf-8-sig")
    nombres = tabla["name"].astype(str).str.strip().str.lower()
    exacto = tabla[nombres == nombre.lower()]
    candidatos = exacto if len(exacto) else tabla[nombres.str.contains(nombre.lower(), regex=False)]
    if len(candidatos) != 1:
        sys.exit(f"Indicador '{nombre}' no identificado de forma única en {CSV_INDICADORES}. Candidatos: "
                 f"{list(zip(candidatos['id'], candidatos['name']))[:10]}. Ajusta el nombre en INDICADORES.")
    return int(candidatos["id"].iloc[0])


def serie_esios(col: str, fin: pd.Timestamp, desde: pd.Timestamp | None = None) -> pd.Series:
    """Serie horaria (índice UTC) de un indicador desde PRIMER_DIA (PRIMER_DIA_PVPC el precio) hasta `fin`.

    ESIOS va lento con rangos largos: se pide por trimestres. Los días ya cerrados se guardan en
    caché (CSV) y solo se descarga lo nuevo; borrar el CSV para rehacerla. Con `desde` se pide solo
    ese rango, sin caché, y si ESIOS no tiene datos se devuelve una serie vacía.
    """
    nombre, geo = INDICADORES[col]
    id_ind = id_indicador(nombre)
    inicio = pd.Timestamp(PRIMER_DIA_PVPC if col == "precio" else PRIMER_DIA, tz=TZ).tz_convert("UTC")
    cache = CACHE / f"{col}_{id_ind}.csv"
    previo = None
    if desde is None and cache.exists():
        previo = pd.read_csv(cache, index_col=0)[col]
        previo.index = pd.to_datetime(previo.index, utc=True)
        if previo.index.min() > inicio + pd.Timedelta(days=7):
            previo = None  # la caché no llega hasta el inicio: se descarga de nuevo desde el principio

    hoy = pd.Timestamp.now(tz="UTC").normalize()
    ini = desde if desde is not None else (previo.index.max() + pd.Timedelta(hours=1) if previo is not None else inicio)

    print(f"Descargando {col} ({nombre}, indicador {id_ind}): {ini.tz_convert(TZ):%d/%m/%Y} -> {fin.tz_convert(TZ):%d/%m/%Y}"
          + (" (el resto ya está guardado en caché)" if previo is not None else ""), flush=True)
    tramos = []
    while ini <= fin:
        fin_tramo = min(ini + pd.DateOffset(months=3) - pd.Timedelta(hours=1), fin)
        ind = _get(f"indicators/{id_ind}", start_date=f"{ini:%Y-%m-%dT%H:%M:%SZ}", end_date=f"{fin_tramo:%Y-%m-%dT%H:%M:%SZ}",
                   time_trunc="hour", **({"geo_ids[]": geo} if geo else {}))["indicator"]
        if ind["values"]:
            tramos.append(pd.DataFrame(ind["values"]))
        ini = fin_tramo + pd.Timedelta(hours=1)

    if tramos:
        df = pd.concat(tramos)
        if geo is None and df["geo_id"].nunique() > 1:  # sin filtro, varias zonas se mezclarían
            sys.exit(f"'{nombre}' devuelve varias zonas {df.groupby('geo_id')['geo_name'].first().to_dict()}: "
                     "fija el geo_id en INDICADORES.")
        df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
        nuevo = df.groupby("datetime_utc")["value"].mean().rename(col)
        serie = pd.concat([previo, nuevo]) if previo is not None else nuevo
    elif previo is not None:
        serie = previo
    elif desde is not None:
        return pd.Series(dtype=float, name=col, index=pd.DatetimeIndex([], tz="UTC"))
    else:
        raise RuntimeError(f"ESIOS no devolvió datos para '{col}' (indicador {id_ind})")
    serie = serie[~serie.index.duplicated(keep="last")].sort_index()
    if desde is None:
        CACHE.mkdir(exist_ok=True)
        serie[serie.index < hoy].to_csv(cache)  # lo de hoy y mañana puede cambiar: no se cachea
    serie = serie.loc[inicio:]  # tras guardar: la caché compartida con el spot conserva todo su histórico
    local = serie.index.tz_convert(TZ)
    print(f"  {col}: {len(serie)} horas, de {local.min():%d/%m/%Y} a {local.max():%d/%m/%Y}", flush=True)
    return serie


# --- Días y variables temporales (hora local) -----------------------------------------
def horas_a_estimar() -> pd.DatetimeIndex:
    """Pide cuántos días estimar y devuelve sus horas (UTC), desde las 00:00 locales de mañana.

    Respeta los días de 23 y 25 horas del cambio de hora."""
    while True:
        texto = input("Número de días a estimar, a partir de mañana (Enter = 1, solo mañana): ").strip() or "1"
        if texto.isdigit() and int(texto) >= 1:
            break
        print("  Introduce un número entero mayor que 0.")
    manana = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize() + pd.Timedelta(days=1)
    return pd.date_range(manana, manana + pd.Timedelta(days=int(texto)), freq="h", tz=TZ,
                         inclusive="left").tz_convert("UTC")


def indice_precios(anios, base: int) -> pd.Series:
    """Nivel de precios de cada año respecto al año `base` (=1), encadenando la inflación anual."""
    rango = range(PRIMER_ANIO, max(max(anios), base) + 1)
    nivel = pd.Series([INFLACION.get(a, INFLACION_FUTURA) for a in rango], index=rango).add(1).cumprod()
    return (nivel / nivel[base]).reindex(anios)


def calendario(idx_utc: pd.DatetimeIndex) -> pd.DataFrame:
    local = idx_utc.tz_convert(TZ)
    fecha = local.tz_localize(None).normalize()
    festivos = pd.DatetimeIndex([pd.Timestamp(a, m, d) for a in local.year.unique() for m, d in FESTIVOS_FIJOS])
    return pd.DataFrame({"anio": local.year, "mes": local.month, "hora": local.hour, "dia_semana": local.dayofweek,
                         "dia_anio": local.dayofyear, "festivo": fecha.isin(festivos).astype(int), "fecha": fecha},
                        index=idx_utc)


def añadir_tendencia(df: pd.DataFrame, conocido: pd.Series) -> pd.DataFrame:
    """Añade a `df` el precio reciente que se conoce el día anterior a cada hora: `precio_ayer` (misma hora del
    día anterior) y `nivel_7d` (media de los 7 días anteriores). `conocido` es el precio en euros constantes."""
    conocido = conocido.dropna()
    local = conocido.index.tz_convert(TZ)
    horario = (pd.Series(conocido.to_numpy(), index=pd.MultiIndex.from_arrays([local.tz_localize(None).normalize(), local.hour]))
               .groupby(level=[0, 1]).mean().unstack()  # una fila por día y una columna por hora
               .reindex(index=pd.date_range(local.min().tz_localize(None).normalize(), df["fecha"].max()), columns=range(24)))
    diario = horario.mean(axis=1).where(horario.notna().sum(axis=1) >= 20)  # solo días casi completos
    fila = horario.index.get_indexer(df["fecha"])  # -1: día anterior al primer dato
    ayer = horario.shift(1).to_numpy()[fila, df["hora"].to_numpy()]
    nivel = diario.rolling(DIAS_TENDENCIA, min_periods=4).mean().shift(1).to_numpy()[fila]
    return df.assign(precio_ayer=np.where(fila >= 0, ayer, np.nan), nivel_7d=np.where(fila >= 0, nivel, np.nan))


# --- Fase 1: efecto de las variables sobre el PVPC -------------------------------------
def entrenar_precio(d: pd.DataFrame) -> lgb.LGBMRegressor:
    pesos = 0.5 ** ((d["anio"].max() - d["anio"]) / VIDA_MEDIA)
    modelo = lgb.LGBMRegressor(monotone_constraints=MONOTONIA, importance_type="gain", **PARAMS)
    return modelo.fit(d[FEATURES_PRECIO], d["precio_real"], sample_weight=pesos)  # aprende en euros constantes


def metricas(real: pd.Series, pred: np.ndarray) -> tuple[str, float]:
    """Texto con las métricas y la precisión = 100 x (1 - MAE / precio medio real)."""
    err = real - pred
    precision = 100 * (1 - err.abs().mean() / real.abs().mean())
    r2 = 1 - (err ** 2).sum() / ((real - real.mean()) ** 2).sum()
    return (f"precisión {precision:5.1f} % | MAE {err.abs().mean():6.2f} | RMSE {np.sqrt((err ** 2).mean()):6.2f} "
            f"| sesgo {-err.mean():+6.2f} €/MWh | R² {r2:5.2f}"), precision


def fase1(fin: pd.Timestamp) -> tuple[lgb.LGBMRegressor, pd.DataFrame, int]:
    print("--- FASE 1: aprendizaje ---")
    datos = pd.concat([serie_esios(c, fin) for c in HISTORICAS], axis=1)
    datos = datos.join(calendario(datos.index))

    # Inflación: el modelo aprende los precios en euros constantes del último año (sin inflación) y sus
    # estimaciones se convierten de nuevo a euros de cada año, para compararlas con los precios reales.
    anio_base = int(datos.dropna()["anio"].max())
    datos["factor"] = indice_precios(datos["anio"], anio_base).to_numpy()
    datos["precio_real"] = datos["precio"] / datos["factor"]
    print(f"Precios deflactados a euros de {anio_base} con el IPC de España.\n")

    # Tendencia reciente: los precios de días cercanos se parecen (salvo fines de semana y festivos, que el modelo
    # ya conoce), así que el precio de ayer y la media de la última semana ayudan a ajustar el nivel del día.
    datos = añadir_tendencia(datos, datos["precio_real"])
    historico = datos.dropna()  # horas con las cuatro variables y su tendencia (los días futuros aún no tienen PVPC real)

    # Año a año: se estima el año Y con lo aprendido hasta Y-1 ("a ciegas"), se compara con los precios
    # reales y el modelo se reentrena incorporando ese año (así corrige sus errores). Ese mismo modelo
    # estima el año siguiente, de modo que la precisión a ciegas de cada año refleja lo aprendido.
    anios = sorted(historico["anio"].unique())
    modelo = entrenar_precio(historico[historico["anio"] == anios[0]])
    precisiones = []
    for anio in anios[1:]:
        real = historico[historico["anio"] == anio]
        ciega = metricas(real["precio"], modelo.predict(real[FEATURES_PRECIO]) * real["factor"])
        modelo = entrenar_precio(historico[historico["anio"] <= anio])
        ajustada = metricas(real["precio"], modelo.predict(real[FEATURES_PRECIO]) * real["factor"])
        parcial = " (año parcial)" if len(real) < 8700 else ""
        print(f"{anio}{parcial}: {len(real)} horas, precio medio real {real['precio'].mean():.2f} €/MWh\n"
              f"  a ciegas (aprendido hasta {anio - 1}): {ciega[0]}\n"
              f"  tras aprender de {anio}:  {ajustada[0]}")
        precisiones.append(ciega[1])
    print(f"Precisión media a ciegas: {np.mean(precisiones):.1f} %")

    tipo = np.select([historico["dia_semana"] == 5, historico["dia_semana"] == 6, historico["festivo"] == 1],
                     ["sábado", "domingo", "festivo entre semana"], "laborable")
    print("\nDemanda y PVPC medios según el tipo de día:")
    for nombre, g in historico.groupby(tipo)[["demanda", "precio"]].mean().iterrows():
        print(f"  {nombre:21s} demanda {g['demanda']:9.0f} MW | PVPC {g['precio']:6.2f} €/MWh")

    print(f"\nEfecto de cada variable sobre el PVPC (euros de {anio_base}):")
    prediccion = modelo.predict(historico[FEATURES_PRECIO])
    analizadas = EXPLICATIVAS + TENDENCIA
    importancia = pd.Series(modelo.feature_importances_, FEATURES_PRECIO)[analizadas]
    for var in analizadas:
        subida = historico[FEATURES_PRECIO].assign(**{var: historico[var] * 1.10})
        efecto = (modelo.predict(subida) - prediccion).mean()
        print(f"  {var:11s} importancia {100 * importancia[var] / importancia.sum():5.1f} % | "
              f"+10 % de {var} -> {efecto:+6.2f} €/MWh de media")
    return modelo, datos, anio_base


# --- Fase 2: proyección de las variables y estimación del PVPC -------------------------
def proyectar(datos: pd.DataFrame, col: str, futuro: pd.DataFrame) -> np.ndarray:
    """Valor horario futuro de `col` = nivel anual extrapolado x perfil (cociente) aprendido con LightGBM.

    LightGBM no extrapola tendencias, así que se separa: el nivel anual (media de los años completos) se
    extrapola con una recta, y LightGBM aprende solo la forma (hora, día de la semana, época del año,
    festivo) como cociente valor/nivel del año.
    """
    d = datos[[col, "anio", *FEATURES_CALENDARIO]].dropna()
    completos = d[d.groupby("anio")["anio"].transform("size") >= 8700]  # excluye los años parciales
    nivel = completos.groupby("anio")[col].mean()
    pendiente, origen = np.polyfit(nivel.index, nivel.to_numpy(), 1)
    nivel_en = lambda anios: np.maximum(pendiente * np.asarray(anios) + origen, 0)

    perfil = lgb.LGBMRegressor(**PARAMS_PROYECCION).fit(d[FEATURES_CALENDARIO], d[col] / nivel_en(d["anio"]))
    return np.maximum(perfil.predict(futuro[FEATURES_CALENDARIO]), 0) * nivel_en(futuro["anio"])  # perfil >= 0


def fase2(modelo: lgb.LGBMRegressor, datos: pd.DataFrame, anio_base: int, horas: pd.DatetimeIndex,
          fin: pd.Timestamp) -> pd.DataFrame:
    print(f"\n--- FASE 2: estimación de {len(horas) // 24} día(s) desde el {horas.min().tz_convert(TZ):%d/%m/%Y} ---")
    prevista = serie_esios("demanda_prevista", fin, desde=horas.min())
    est = calendario(horas).join(datos[HISTORICAS]).join(prevista)
    est["demanda"] = est["demanda"].fillna(est["demanda_prevista"])  # medida si ya existe; si no, prevista

    # Cada variable se proyecta con su LightGBM; donde ESIOS ya ha publicado el valor, se usa ese
    if est.loc[est["fecha"] == est["fecha"].min(), "solar"].isna().all():
        print("  Aviso: la previsión D+1 de mañana aún no está publicada (REE la publica a las 11:00); se proyecta con LightGBM.")
    for var in EXPLICATIVAS:
        publicado = est[var].notna()
        est[var] = est[var].fillna(pd.Series(proyectar(datos, var, est), index=est.index))
        print(f"  {var:8s} {publicado.sum():3d} h publicadas por ESIOS | {(~publicado).sum():3d} h proyectadas con LightGBM")

    # El modelo estima en euros constantes del último año; la inflación se aplica aparte, como un % acumulado
    est["factor"] = indice_precios(est["anio"], anio_base).to_numpy()
    # Día a día: la tendencia de cada día usa el PVPC real si ya existe y, si no, el estimado del día anterior
    conocido, est["precio_sin_inflacion"] = datos["precio_real"], np.nan
    for dia in sorted(est["fecha"].unique()):
        filas = est["fecha"] == dia
        est.loc[filas, "precio_sin_inflacion"] = modelo.predict(añadir_tendencia(est[filas], conocido)[FEATURES_PRECIO])
        conocido = conocido.combine_first(est.loc[filas, "precio_sin_inflacion"])
    est["precio_estimado"] = est["precio_sin_inflacion"] * est["factor"]
    acumulada = est.groupby("anio")["factor"].first().sub(1).mul(100)
    print(f"Inflación aplicada (acumulada sobre {anio_base}): " + ", ".join(f"{a}: {v:+.1f} %" for a, v in acumulada.items()))
    return est


# --- Fase 3: resultados --------------------------------------------------------------
def fase3(est: pd.DataFrame) -> None:
    print("\n--- FASE 3: resultados ---")
    publicado = est["precio"].notna().to_numpy()
    if publicado.any():  # días cuyo PVPC ya está en ESIOS: se compara con lo real
        print("Días con PVPC real publicado: " + metricas(est.loc[publicado, "precio"],
                                                          est.loc[publicado, "precio_estimado"].to_numpy())[0]
              + f" ({publicado.sum()} horas)")
    for dia in sorted(est["fecha"].unique()):
        d = est[est["fecha"] == dia]
        print(f"\nPVPC estimado del {pd.Timestamp(dia):%d/%m/%Y} (€/kWh):")
        for hora, precio in zip(d.index.tz_convert(TZ), d["precio_estimado"] / 1000):
            # ESIOS marca cada hora por su inicio: 01:00 es el tramo 01:00-02:00, como en el PVPC publicado
            print(f"  {hora:%H}:00-{(hora.hour + 1) % 24:02d}:00  {precio:.4f}")


if __name__ == "__main__":
    # Variable de entorno ESIOS_TOKEN o, si no existe, se pide por teclado; se limpian espacios y comillas
    TOKEN = (os.environ.get("ESIOS_TOKEN") or input("Token personal de ESIOS: ")).strip().strip("\"'")
    horas = horas_a_estimar()
    # Hasta el último día pedido y, como mínimo, hasta mañana (para incluir lo publicado más reciente)
    fin = max(horas.max(), pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=2) - pd.Timedelta(hours=1))
    modelo, datos, anio_base = fase1(fin)
    fase3(fase2(modelo, datos, anio_base, horas, fin))
