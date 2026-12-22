"""Ejecuta estimadorPVPC.py en la nube y guarda el resultado en web/datos.json, que es lo único que descarga la app.

Se estiman siempre DIAS días. Como el programa estima día a día a partir de mañana, los primeros N días son los
mismos que si se pidieran solo N: la app muestra los que elija el usuario sin repetir el cálculo.
Requiere ESIOS_TOKEN como variable de entorno.
"""
import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

import estimadorPVPC as pvpc

DIAS = 30
SALIDA = Path("web/datos.json")


class Copia(io.StringIO):
    """Guarda lo que imprime el programa y lo sigue mostrando en el registro de ejecución."""
    def __init__(self, original):
        super().__init__()
        self.original = original

    def write(self, texto):
        self.original.write(texto)
        return super().write(texto)


def resumen_modelo(texto: str) -> dict:
    """Extrae de la salida de la fase 1 la validación, los tipos de día y el efecto de cada variable."""
    num = r"\s*([+-]?[\d.]+)"
    media = re.search(rf"Precisión media a ciegas:{num}", texto)
    return {
        "precision_media": float(media[1]) if media else None,
        "anios": [{"anio": int(a), "parcial": bool(p), "precision": float(x), "mae": float(m)} for a, p, x, m in re.findall(
            rf"(\d{{4}})( \(año parcial\))?: \d+ horas.*\n\s+a ciegas.*?precisión{num} % \| MAE{num}", texto)],
        "tipos_dia": [{"tipo": t.strip(), "demanda": float(d), "precio": float(p)} for t, d, p in re.findall(
            rf"^  (.{{21}}) demanda{num} MW \| PVPC{num}", texto, re.M)],
        "efectos": [{"variable": v, "importancia": float(i), "efecto": float(e)} for v, i, e in re.findall(
            rf"^  (\w+)\s+importancia{num} % \| \+10 % de \w+ ->{num}", texto, re.M)],
    }


def main() -> None:
    pvpc.TOKEN = os.environ["ESIOS_TOKEN"].strip().strip("\"'")
    ahora = pd.Timestamp.now(tz=pvpc.TZ)
    manana = ahora.tz_localize(None).normalize() + pd.Timedelta(days=1)
    horas = pd.date_range(manana, manana + pd.Timedelta(days=DIAS), freq="h", tz=pvpc.TZ, inclusive="left").tz_convert("UTC")
    fin = horas.max()

    with contextlib.redirect_stdout(Copia(sys.stdout)) as salida:
        modelo, datos, anio_base = pvpc.fase1(fin)
        est = pvpc.fase2(modelo, datos, anio_base, horas, fin)

    previsto = datos[["solar", "eolica"]].reindex(horas).notna().all(axis=1)  # horas con previsión D+1 de REE
    kwh = lambda x: None if pd.isna(x) else round(float(x) / 1000, 5)
    dias = [{"fecha": f"{fecha:%Y-%m-%d}", "prevision_ree": bool(previsto[d.index].all()),
             # [hora de inicio del tramo, PVPC estimado, PVPC oficial si ESIOS ya lo ha publicado], en €/kWh
             "horas": [[h.hour, kwh(e), kwh(r)] for h, e, r in
                       zip(d.index.tz_convert(pvpc.TZ), d["precio_estimado"], d["precio"])]}
            for fecha, d in est.groupby("fecha")]
    SALIDA.write_text(json.dumps({"generado": ahora.isoformat(timespec="minutes"), "dias": dias,
                                  "modelo": resumen_modelo(salida.getvalue())}, ensure_ascii=False), encoding="utf-8")
    print(f"\n{SALIDA}: {len(dias)} días, {SALIDA.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
