"""Datos GLM de GOES-19 y límites departamentales de Paraguay.
Los puntos GLM son ubicaciones de flashes/groups, no intensidad ni severidad.
"""
import datetime as dt
import time

import httpx
from fastapi import APIRouter, HTTPException

router = APIRouter()
_cache = {}
REGION = (-30.0, -18.0, -65.0, -50.0)  # lat_min, lat_max, lon_min, lon_max


def cached(key, ttl, fn):
    item = _cache.get(key)
    if item and time.time() - item[0] < ttl:
        return item[1]
    try:
        value = fn()
    except Exception as exc:
        raise HTTPException(503, f"Fuente no disponible: {exc}")
    _cache[key] = (time.time(), value)
    return value


def read_glm():
    import s3fs
    import xarray as xr

    fs = s3fs.S3FileSystem(anon=True)
    now = dt.datetime.now(dt.timezone.utc)
    files = []
    for hours_back in (1, 0):
        hour = now - dt.timedelta(hours=hours_back)
        pattern = f"noaa-goes19/GLM-L2-LCFA/{hour:%Y/%j/%H}/*.nc"
        files.extend(sorted(fs.glob(pattern)))
    files = files[-15:]
    if not files:
        raise RuntimeError("No se encontraron archivos GLM recientes en NOAA S3")

    points = []
    latest = None
    for path in files:
        with fs.open(path, "rb") as stream:
            with xr.open_dataset(stream, engine="h5netcdf") as ds:
                stamp = ds.attrs.get("time_coverage_end")
                if stamp:
                    parsed = dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
                    if latest is None or parsed > latest:
                        latest = parsed
                for kind in ("flash", "group"):
                    lat_name, lon_name = f"{kind}_lat", f"{kind}_lon"
                    if lat_name not in ds or lon_name not in ds:
                        continue
                    lat = ds[lat_name].values.reshape(-1)
                    lon = ds[lon_name].values.reshape(-1)
                    for la, lo in zip(lat, lon):
                        if (-30 <= float(la) <= -18 and -65 <= float(lo) <= -50):
                            points.append({
                                "lat": round(float(la), 4),
                                "lon": round(float(lo), 4),
                                "kind": kind,
                            })

    if latest is None:
        raise RuntimeError("Los archivos GLM no contienen time_coverage_end")
    age_seconds = (now - latest).total_seconds()
    if age_seconds > 900:
        raise RuntimeError(f"Datos GLM vencidos: {age_seconds / 60:.1f} minutos")
    return {
        "source": "NOAA GOES-19 GLM-L2-LCFA",
        "observed_until": latest.isoformat(),
        "age_seconds": round(age_seconds),
        "window_minutes_approx": 5,
        "count": len(points),
        "points": points,
        "note": "Flashes y groups son ubicaciones de descargas; no representan intensidad ni riesgo severo.",
    }


def read_departments():
    url = "https://www.geoboundaries.org/api/current/gbOpen/PRY/ADM1/"
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        meta_response = client.get(url)
        meta_response.raise_for_status()
        metadata = meta_response.json()
        geojson_url = metadata.get("simplifiedGeometryGeoJSON")
        if not geojson_url:
            raise RuntimeError("GeoBoundaries no devolvió simplifiedGeometryGeoJSON")
        response = client.get(geojson_url)
        response.raise_for_status()
        data = response.json()
    if data.get("type") != "FeatureCollection" or not isinstance(data.get("features"), list):
        raise RuntimeError("GeoBoundaries devolvió un GeoJSON inválido")
    return {
        "type": "FeatureCollection",
        "features": data["features"],
        "source": "GeoBoundaries gbOpen PRY ADM1",
        "retrieved_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


@router.get("/api/glm")
def glm():
    return cached("glm", 60, read_glm)


@router.get("/api/departamentos")
def departments():
    return cached("departments", 86400, read_departments)
