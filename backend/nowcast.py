"""Seguimiento experimental de topes fríos (GOES-19 ABI banda 13). No es un aviso oficial."""
import time, math, datetime as dt
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

BBOX_REGIONAL = (-30, -18, -65, -50)  # NE argentino, Paraguay y sur de Brasil
BBOX_PARAGUAY = (-28, -19, -63, -54)  # Paraguay y franja fronteriza
KM = 111.2

def detect(bt, lat, lon, thr=213.0, min_px=25):
    lab, n = ndimage.label(np.nan_to_num(bt, nan=999) <= thr)
    cells = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < min_px: continue
        cells.append(dict(lat=float(lat[m].mean()), lon=float(lon[m].mean()),
                          radius=math.sqrt(m.sum() * 4 / math.pi),  # aprox. píxel de 2 km
                          min_k=float(bt[m].min()), px=int(m.sum())))
    return cells

def offset(a, b):
    return ((b["lon"] - a["lon"]) * KM * math.cos(math.radians(a["lat"])), (b["lat"] - a["lat"]) * KM)

def features(prev, cur, minutes, when):
    out, used = [], set()
    for c in sorted(cur, key=lambda c: -c["px"]):
        cand = [(math.hypot(*offset(p, c)), i) for i, p in enumerate(prev) if i not in used]
        if not cand: continue
        d, i = min(cand)
        if d > 150 * minutes / 60: continue  # más de 150 km/h: no es la misma célula
        used.add(i); p = prev[i]
        vx, vy = (v / minutes * 60 for v in offset(p, c))
        pts = []
        for h in (0, 0.5, 1):
            r = c["radius"] + 20 * h  # margen que crece con el tiempo
            for a in np.linspace(0, 2 * math.pi, 24):
                x, y = vx * h + r * math.cos(a), vy * h + r * math.sin(a)
                pts.append((c["lon"] + x / (KM * math.cos(math.radians(c["lat"]))), c["lat"] + y / KM))
        ring = [[float(v) for v in pts[k]] for k in ConvexHull(pts).vertices]
        growth = c["px"] / p["px"]
        out.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]},
            "properties": {"velocidad_kmh": round(math.hypot(vx, vy)),
                "hacia_grados": round(math.degrees(math.atan2(vx, vy)) % 360),
                "tendencia": "creciendo" if growth > 1.15 else "debilitándose" if growth < 0.85 else "estable",
                "tope_c": round(c["min_k"] - 273.15), "centro_lat": round(c["lat"], 4),
                "centro_lon": round(c["lon"], 4), "observado": when,
                "fuente": "GOES-19 ABI C13", "metodo": "umbral + centroides, 60 min",
                "confianza": "baja (no validado)"}})
    return {"type": "FeatureCollection", "features": out}

def latlon(x, y, p):
    req, rpol = p.semi_major_axis, p.semi_minor_axis
    H, k = p.perspective_point_height + req, (req / rpol) ** 2
    x, y = np.meshgrid(x, y)
    a = np.sin(x)**2 + np.cos(x)**2 * (np.cos(y)**2 + k * np.sin(y)**2)
    b = -2 * H * np.cos(x) * np.cos(y)
    with np.errstate(invalid="ignore"):
        rs = (-b - np.sqrt(b*b - 4*a*(H*H - req*req))) / (2*a)
    sx, sy, sz = rs*np.cos(x)*np.cos(y), -rs*np.sin(x), rs*np.cos(x)*np.sin(y)
    return (np.degrees(np.arctan(k * sz / np.hypot(H - sx, sy))),
            p.longitude_of_projection_origin - np.degrees(np.arctan(sy / (H - sx))))

def latest_files():
    import s3fs
    fs, now, files = s3fs.S3FileSystem(anon=True), dt.datetime.now(dt.timezone.utc), []
    for h in (1, 0):
        t = now - dt.timedelta(hours=h)
        files += sorted(f for f in fs.glob(f"noaa-goes19/ABI-L2-CMIPF/{t:%Y/%j/%H}/*.nc") if "C13_" in f)
    return fs, files[-2:]

def read(fs, path, bbox=BBOX_REGIONAL):
    import h5netcdf, xarray as xr
    with fs.open(path, "rb") as f, xr.open_dataset(f, engine="h5netcdf") as ds:
        p = ds.goes_imager_projection
        la, lo = latlon(ds.x.values[::50], ds.y.values[::50], p)
        j, i = np.where((la >= bbox[0]) & (la <= bbox[1]) & (lo >= bbox[2]) & (lo <= bbox[3]))
        sub = ds.isel(y=slice(j.min()*50, j.max()*50 + 50), x=slice(i.min()*50, i.max()*50 + 50))
        la, lo = latlon(sub.x.values, sub.y.values, p)
        start = dt.datetime.fromisoformat(ds.attrs["time_coverage_start"].replace("Z", "+00:00"))
        return detect(sub.CMI.values, la, lo), start

def run(scope="regional"):
    if scope not in ("regional", "paraguay"):
        raise ValueError("scope debe ser regional o paraguay")
    fs, files = latest_files()
    if len(files) < 2: raise RuntimeError("SIN DATOS: faltan dos escaneos")
    (a, ta), (b, tb) = (read(fs, f, BBOX_REGIONAL) for f in files)
    age = (dt.datetime.now(dt.timezone.utc) - tb).total_seconds() / 60
    if age > 30: raise RuntimeError("DATOS VENCIDOS")
    result = features(a, b, (tb - ta).total_seconds() / 60, tb.isoformat())
    if scope == "paraguay":
        south, north, west, east = BBOX_PARAGUAY
        result["features"] = [feature for feature in result["features"]
            if south <= feature["properties"]["centro_lat"] <= north
            and west <= feature["properties"]["centro_lon"] <= east]
    return result

try:
    from fastapi import APIRouter, HTTPException
    router, cache = APIRouter(), {}
    @router.get("/api/nowcast")
    def nowcast(scope: str = "regional"):
        if scope not in ("regional", "paraguay"):
            raise HTTPException(400, "scope debe ser regional o paraguay")
        key = f"d_{scope}"
        if time.time() - cache.get(f"t_{scope}", 0) > 600:
            try:
                cache.update({f"t_{scope}": time.time(), key: run(scope)})
            except Exception as e:
                raise HTTPException(503, str(e))
        return cache[key]
except ImportError:
    router = None
