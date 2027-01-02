"""
PSWC satellite precipitation estimate from NOAA GOES-R ABI L2 RRQPE.
This is satellite-derived QPE, not ground radar reflectivity.
"""
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import asyncio
import io
import numpy as np
import s3fs
import xarray as xr
from fastapi import APIRouter, HTTPException
from pyproj import CRS, Transformer

router = APIRouter()
BUCKET = "noaa-goes19"
PRODUCT = "ABI-L2-RRQPEF"
BBOX = {"south": -30.0, "north": -18.0, "west": -65.0, "east": -50.0}
_cache = {"at": None, "data": None}
_lock = asyncio.Lock()

def _latest_key(fs):
    now = datetime.now(timezone.utc)
    for back in range(0, 4):
        t = now - timedelta(hours=back)
        prefix = f"{BUCKET}/{PRODUCT}/{t.year}/{t.strftime('%j')}/{t.hour:02d}/"
        try:
            keys = fs.ls(prefix)
            candidates = [k for k in keys if k.endswith(".nc")]
            if candidates:
                return sorted(candidates)[-1]
        except Exception:
            continue
    return None

def _read_product(key):
    fs = s3fs.S3FileSystem(anon=True)
    with fs.open(key, "rb") as f:
        ds = xr.open_dataset(f, engine="h5netcdf")
        try:
            var_name = next((n for n in ("RRQPE", "RRQPEF", "rainfall_rate") if n in ds.data_vars), None)
            if not var_name:
                raise ValueError("NOAA file does not contain a recognized rainfall-rate variable.")
            da = ds[var_name].squeeze()
            values = np.asarray(da.values, dtype=np.float32)
            x = np.asarray(ds["x"].values, dtype=np.float64)
            y = np.asarray(ds["y"].values, dtype=np.float64)
            proj = ds["goes_imager_projection"].attrs
            h = float(proj["perspective_point_height"])
            lon0 = float(proj["longitude_of_projection_origin"])
            sweep = proj.get("sweep_angle_axis", "x")
            a = float(proj.get("semi_major_axis", 6378137.0))
            b = float(proj.get("semi_minor_axis", 6356752.31414))
            crs = CRS.from_proj4(f"+proj geos +h={h} +lon_0={lon0} +a={a} +b={b} +sweep={sweep} +units=m +no_defs")
            transformer = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
            # Downsample before coordinate conversion to keep response compact.
            step = max(1, int(max(values.shape) / 160))
            values = values[::step, ::step]
            xx, yy = np.meshgrid(x[::step] * h, y[::step] * h)
            lon, lat = transformer.transform(xx, yy)
            valid = np.isfinite(values) & np.isfinite(lat) & np.isfinite(lon)
            valid &= (lat >= BBOX["south"]) & (lat <= BBOX["north"]) & (lon >= BBOX["west"]) & (lon <= BBOX["east"])
            # Keep only valid samples; no interpolation or synthetic values.
            points = []
            for j, i in zip(*np.where(valid)):
                rate = float(values[j, i])
                if rate >= 0:
                    points.append({"lat": round(float(lat[j, i]), 4), "lon": round(float(lon[j, i]), 4), "mm_h": round(rate, 3)})
            stamp = str(ds.attrs.get("time_coverage_end") or ds.attrs.get("date_created") or "")
            units = str(da.attrs.get("units", "mm h-1"))
            return {"available": True, "source": "NOAA GOES-19 ABI L2 RRQPEF", "product": PRODUCT,
                    "timestamp": stamp or None, "units": units, "bbox": BBOX,
                    "points": points, "sample_count": len(points),
                    "note": "Estimación satelital de tasa de lluvia; no es reflectividad de radar ni medición pluviométrica."}
        finally:
            ds.close()

@router.get("/api/lluvia")
async def satellite_rain():
    now = datetime.now(timezone.utc)
    if _cache["at"] and (now - _cache["at"]).total_seconds() < 300:
        return _cache["data"]
    async with _lock:
        if _cache["at"] and (now - _cache["at"]).total_seconds() < 300:
            return _cache["data"]
        try:
            fs = s3fs.S3FileSystem(anon=True)
            key = await asyncio.to_thread(_latest_key, fs)
            if not key:
                raise HTTPException(503, "NOAA GOES-19 RRQPEF: no se encontró un archivo reciente en las últimas 4 horas.")
            data = await asyncio.to_thread(_read_product, key)
            data["file"] = key.rsplit("/", 1)[-1]
            data["retrieved_at"] = now.isoformat()
            _cache.update({"at": now, "data": data})
            return data
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(502, f"Error leyendo NOAA GOES-19 RRQPEF: {exc}")
