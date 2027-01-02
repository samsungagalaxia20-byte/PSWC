"""Integración pública de estaciones automáticas de la DMH/DINAC."""
from datetime import datetime, timedelta, timezone
from typing import Any
import httpx
from fastapi import APIRouter, HTTPException

FEED_URL = "https://www.meteorologia.gov.py/emas/data.json"
router = APIRouter(tags=["DMH Paraguay"])


def _number(obj: Any):
    if isinstance(obj, dict):
        return obj.get("valor")
    return None


def _parse_time(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def normalize_station(code: str, item: dict):
    meta = item.get("metadatos") or {}
    obs = item.get("ultima_observacion") or {}
    date = obs.get("fecha") or {}
    stamp = date.get("utc") or date.get("local")
    temp = obs.get("temperatura_aire") or {}
    humidity = obs.get("humedad_relativa") or {}
    pressure = obs.get("presion_qnh") or obs.get("presion_qfe") or {}
    rain = obs.get("precipitacion") or {}
    wind_dir = obs.get("direccion_viento") or {}
    wind_speed = obs.get("velocidad_viento") or {}
    gust = obs.get("rafaga_viento") or obs.get("racha_viento") or {}
    transmission = meta.get("estado_transmision") or {}
    return {
        "id": str(code),
        "name": meta.get("nombre"),
        "city": meta.get("ciudad"),
        "department": meta.get("departamento"),
        "lat": meta.get("latitud"),
        "lon": meta.get("longitud"),
        "elevation_m": meta.get("altura"),
        "observed_at_utc": stamp,
        "observed_at_local": date.get("local"),
        "temperature_c": _number(temp),
        "humidity_pct": _number(humidity),
        "pressure_hpa": _number(pressure),
        "precipitation_mm": _number(rain),
        "wind_direction_deg": _number(wind_dir),
        "wind_direction_text": wind_dir.get("texto"),
        "wind_speed_ms": _number(wind_speed),
        "wind_gust_ms": _number(gust),
        "uv_index": _number(obs.get("indice_uv")),
        "radiation": _number(obs.get("radiacion")),
        "transmission_status": transmission.get("etiqueta") or transmission.get("estado"),
        "source": "DMH/DINAC",
    }


async def fetch_feed():
    try:
        async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
            response = await client.get(FEED_URL, headers={"Accept": "application/json", "User-Agent": "PSWC/1.0"})
            response.raise_for_status()
            payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("estaciones"), dict):
            raise ValueError("Formato inesperado del feed DMH: falta el objeto estaciones.")
        return payload
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"No se pudo leer el feed público DMH: {exc}")


@router.get("/api/dmh/stations")
async def dmh_stations(max_age_minutes: int = 90):
    """Estaciones con observación reciente; por defecto, últimos 90 minutos."""
    if max_age_minutes < 1 or max_age_minutes > 1440:
        raise HTTPException(400, "max_age_minutes debe estar entre 1 y 1440.")
    payload = await fetch_feed()
    now = datetime.now(timezone.utc)
    stations = []
    for code, item in payload["estaciones"].items():
        if not isinstance(item, dict) or item.get("tiene_datos") != "si":
            continue
        station = normalize_station(code, item)
        observed = _parse_time(station.get("observed_at_utc") or station.get("observed_at_local"))
        if not observed:
            continue
        if observed.tzinfo is None:
            observed = observed.replace(tzinfo=timezone.utc)
        age_minutes = (now - observed.astimezone(timezone.utc)).total_seconds() / 60
        station["age_minutes"] = round(age_minutes, 1)
        if -5 <= age_minutes <= max_age_minutes and station.get("lat") is not None and station.get("lon") is not None:
            stations.append(station)
    stations.sort(key=lambda x: x["age_minutes"])
    return {
        "source": FEED_URL,
        "feed_updated_at": payload.get("actualizado"),
        "retrieved_at": now.isoformat(),
        "max_age_minutes": max_age_minutes,
        "count": len(stations),
        "stations": stations,
        "note": "Solo observaciones recientes; el feed público entrega la última lectura de cada estación, no una serie histórica.",
    }


@router.get("/api/dmh/status")
async def dmh_status():
    payload = await fetch_feed()
    return {
        "available": True,
        "source": FEED_URL,
        "feed_updated_at": payload.get("actualizado"),
        "stations_in_feed": len(payload.get("estaciones", {})),
        "refresh_interval_minutes": 3,
    }
