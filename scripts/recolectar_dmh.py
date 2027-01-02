#!/usr/bin/env python3
"""Descarga la última observación DMH y la agrega sin duplicados a JSONL."""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://www.meteorologia.gov.py/emas/data.json"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "data/dmh")
req = Request(URL, headers={"Accept": "application/json", "User-Agent": "PSWC-DMH-History/1.0"})
with urlopen(req, timeout=30) as response:
    payload = json.load(response)

stations = payload.get("estaciones", {})
now = datetime.now(timezone.utc)
OUT.mkdir(parents=True, exist_ok=True)
path = OUT / f"{now:%Y-%m-%d}.jsonl"
existing = set()
if path.exists():
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
                existing.add((row.get("station_id"), row.get("observed_at_utc")))
            except json.JSONDecodeError:
                continue

added = 0
with path.open("a", encoding="utf-8") as stream:
    for code, item in stations.items():
        if not isinstance(item, dict) or item.get("tiene_datos") != "si":
            continue
        meta = item.get("metadatos") or {}
        obs = item.get("ultima_observacion") or {}
        date = obs.get("fecha") or {}
        stamp = date.get("utc") or date.get("local")
        if not stamp or (str(code), stamp) in existing:
            continue
        def value(key):
            field = obs.get(key) or {}
            return field.get("valor") if isinstance(field, dict) else None
        row = {
            "station_id": str(code), "name": meta.get("nombre"),
            "city": meta.get("ciudad"), "department": meta.get("departamento"),
            "lat": meta.get("latitud"), "lon": meta.get("longitud"),
            "elevation_m": meta.get("altura"),
            "observed_at_utc": date.get("utc"), "observed_at_local": date.get("local"),
            "temperature_c": value("temperatura_aire"),
            "humidity_pct": value("humedad_relativa"),
            "pressure_qfe_hpa": value("presion_qfe"), "pressure_qnh_hpa": value("presion_qnh"),
            "precipitation_mm": value("precipitacion"),
            "wind_direction_deg": value("direccion_viento"),
            "wind_speed_ms": value("velocidad_viento"),
            "uv_index": value("indice_uv"), "radiation": value("radiacion"),
            "collected_at_utc": now.isoformat(), "source": URL
        }
        stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        existing.add((str(code), stamp))
        added += 1
print(json.dumps({"feed_updated_at": payload.get("actualizado"), "stations_in_feed": len(stations), "new_records": added, "file": str(path)}))
