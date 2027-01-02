import os
from datetime import datetime, timezone
from urllib.parse import urlparse
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

FEED_URL = os.getenv("SMN_RADAR_FEED_URL", "").strip()
FEED_TOKEN = os.getenv("SMN_RADAR_FEED_TOKEN", "").strip()
SMN_IMAGES_BASE = os.getenv("SMN_IMAGES_BASE", "https://ws1.smn.gob.ar/v1/images/radar").rstrip("/")
ALLOWED_IMAGE_HOSTS = {"estaticos.smn.gob.ar"}
RADARS = {
    "RMA4": {"name": "Resistencia, Chaco", "lat": -27.4517, "lon": -59.0511},
    "RMA8": {"name": "Mercedes, Corrientes", "lat": -29.1958, "lon": -58.0447},
    "COMP_ARG": {"name": "Mosaico Argentina"},
}
app = FastAPI(title="PSWC Radar Connector", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])
last_checked = None

def safe_image_url(value):
    u = urlparse(str(value or ""))
    return u.scheme == "https" and u.hostname in ALLOWED_IMAGE_HOSTS

def extract_records(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("images", "frames", "data", "result", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        if any(k in payload for k in ("url", "image_url", "filename", "file")):
            return [payload]
    return []

@app.get("/")
def root():
    return {"service": "PSWC Radar Connector", "version": "0.2.0",
            "endpoints": ["/api/status", "/api/radar/smn/probe", "/api/radar/smn/{radar_id}",
                          "/api/radar/frames"]}

@app.get("/api/status")
def status():
    return {"service": "PSWC Radar Connector", "version": "0.2.0",
            "authorized_custom_feed_configured": bool(FEED_URL),
            "smn_public_image_endpoint": SMN_IMAGES_BASE,
            "last_checked_at": last_checked,
            "message": "SMN endpoint probing is enabled. No credentials, CAPTCHA, or browser challenges are bypassed."}

@app.get("/api/radar/smn/probe")
async def probe_smn():
    results = []
    async with httpx.AsyncClient(timeout=15, follow_redirects=False) as client:
        for radar_id in RADARS:
            url = f"{SMN_IMAGES_BASE}/{radar_id}"
            try:
                response = await client.get(url, headers={"Accept": "application/json", "User-Agent": "PSWC/0.2 (radar data access test)"})
                item = {"radar_id": radar_id, "name": RADARS[radar_id]["name"],
                        "http_status": response.status_code}
                if response.status_code == 200:
                    try:
                        payload = response.json()
                        records = extract_records(payload)
                        safe = []
                        for rec in records:
                            if not isinstance(rec, dict):
                                continue
                            image_url = rec.get("image_url") or rec.get("url") or rec.get("public_url")
                            if not image_url and rec.get("filename"):
                                image_url = "https://estaticos.smn.gob.ar/vmsr/radar/" + str(rec["filename"]).split("/")[-1]
                            if safe_image_url(image_url):
                                safe.append({"timestamp": rec.get("timestamp") or rec.get("last_update") or rec.get("date"),
                                             "image_url": image_url,
                                             "filename": rec.get("filename")})
                        item.update({"accessible": True, "records_found": len(records),
                                     "usable_images": len(safe), "latest": safe[:6],
                                     "response_keys": list(payload.keys()) if isinstance(payload, dict) else None})
                    except Exception:
                        item.update({"accessible": True, "json": False, "detail": "HTTP 200 but response was not JSON."})
                elif response.status_code in (401, 403):
                    item.update({"accessible": False, "blocked_by_auth": True,
                                 "detail": "SMN requires authorization for this endpoint. Configure an official credential; PSWC will not bypass it."})
                else:
                    item.update({"accessible": False, "detail": response.text[:180]})
                results.append(item)
            except httpx.HTTPError as exc:
                results.append({"radar_id": radar_id, "name": RADARS[radar_id]["name"],
                                "accessible": False, "error": str(exc)})
    global last_checked
    last_checked = datetime.now(timezone.utc).isoformat()
    return {"checked_at": last_checked, "source": SMN_IMAGES_BASE,
            "radars": results, "warning": "A successful HTTP response does not by itself establish permission for continuous automated use. Confirm SMN terms and polling limits."}

@app.get("/api/radar/smn/{radar_id}")
async def smn_radar(radar_id: str):
    radar_id = radar_id.upper()
    if radar_id not in RADARS:
        raise HTTPException(404, "Radar not configured. Available: RMA4, RMA8, COMP_ARG.")
    async with httpx.AsyncClient(timeout=15, follow_redirects=False) as client:
        try:
            response = await client.get(f"{SMN_IMAGES_BASE}/{radar_id}",
                                        headers={"Accept": "application/json", "User-Agent": "PSWC/0.2"})
            if response.status_code in (401, 403):
                raise HTTPException(403, "SMN requires an authorized credential. No authentication or CAPTCHA bypass is performed.")
            response.raise_for_status()
            payload = response.json()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(502, f"SMN request failed: {exc}")
    records = extract_records(payload)
    frames = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        image_url = rec.get("image_url") or rec.get("url") or rec.get("public_url")
        if not image_url and rec.get("filename"):
            image_url = "https://estaticos.smn.gob.ar/vmsr/radar/" + str(rec["filename"]).split("/")[-1]
        if safe_image_url(image_url):
            frames.append({"timestamp": rec.get("timestamp") or rec.get("last_update") or rec.get("date"),
                           "image_url": image_url, "filename": rec.get("filename")})
    return {"radar_id": radar_id, "name": RADARS[radar_id]["name"],
            "frames": frames[:12], "records_found": len(records),
            "note": "Only HTTPS images from estaticos.smn.gob.ar are returned."}

@app.get("/api/radar/frames")
async def frames():
    global last_checked
    if not FEED_URL:
        raise HTTPException(503, "SMN_RADAR_FEED_URL is not configured. Use /api/radar/smn/probe to test the SMN image endpoint; no radar frames are fabricated.")
    if urlparse(FEED_URL).scheme != "https":
        raise HTTPException(400, "Feed URL must use HTTPS.")
    headers = {"Accept": "application/json"}
    if FEED_TOKEN:
        headers["Authorization"] = f"Bearer {FEED_TOKEN}"
    try:
        async with httpx.AsyncClient(timeout=20, follow_redirects=False) as client:
            response = await client.get(FEED_URL, headers=headers)
            response.raise_for_status()
            payload = response.json()
        out = []
        for f in payload.get("frames", []):
            image_url = f.get("image_url")
            if safe_image_url(image_url) and f.get("timestamp"):
                out.append({"id": str(f.get("id", "")), "timestamp": str(f["timestamp"]),
                            "radar": str(f.get("radar", "SMN")),
                            "product": str(f.get("product", "reflectividad")), "image_url": image_url})
        out.sort(key=lambda x: x["timestamp"])
        last_checked = datetime.now(timezone.utc).isoformat()
        return {"frames": out[-12:], "latest_time": out[-1]["timestamp"] if out else None}
    except Exception as exc:
        raise HTTPException(502, f"Authorized feed request failed: {exc}")

@app.get("/api/radar/config")
def config():
    return {"radars": RADARS, "smn_images_base": SMN_IMAGES_BASE,
            "custom_feed_configured": bool(FEED_URL),
            "probe_endpoint": "/api/radar/smn/probe"}


# Public NOAA GOES quicklooks and Open-Meteo model diagnostics.
# These endpoints expose source timestamps and never synthesize missing observations.
@app.get("/api/satellite/latest")
async def satellite_latest():
    products = {
        "abi_geocolor": "https://cdn.star.nesdis.noaa.gov/GOES19/ABI/FD/GEOCOLOR/1808x1808.jpg",
        "glm_lightning": "https://cdn.star.nesdis.noaa.gov/GOES19/GLM/FD/EXTENT3/1808x1808.jpg",
    }
    out = {}
    async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
        for name, url in products.items():
            try:
                response = await client.head(url)
                if response.status_code >= 400:
                    response = await client.get(url, headers={"Range": "bytes=0-0"})
                out[name] = {
                    "available": response.status_code < 400,
                    "url": url,
                    "last_modified": response.headers.get("last-modified"),
                    "source": "NOAA NESDIS STAR GOES-19",
                }
            except httpx.HTTPError as exc:
                out[name] = {"available": False, "url": url, "error": str(exc)}
    return {"checked_at": datetime.now(timezone.utc).isoformat(), "products": out}

@app.get("/api/models/gfs")
async def gfs_diagnostics():
    params = {
        "latitude": -23.45, "longitude": -58.45,
        "hourly": "cape,convective_inhibition,precipitation,precipitation_probability,wind_gusts_10m,dew_point_2m",
        "forecast_hours": 6, "timezone": "UTC", "models": "gfs_global"
    }
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get("https://api.open-meteo.com/v1/forecast", params=params)
            response.raise_for_status()
            payload = response.json()
        hourly = payload.get("hourly", {})
        times = hourly.get("time", [])
        rows = []
        for i, stamp in enumerate(times):
            rows.append({"time": stamp, **{k: v[i] if i < len(v) else None
                for k, v in hourly.items() if k != "time"}})
        return {"available": True, "source": "Open-Meteo GFS Global", "model": payload.get("model"),
                "timezone": payload.get("timezone"), "latitude": payload.get("latitude"),
                "longitude": payload.get("longitude"), "hourly": rows,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "note": "Model guidance, not a calibrated severe-weather probability."}
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(502, f"GFS data retrieval failed: {exc}")

@app.get("/api/models/gefs")
async def gefs_diagnostics():
    params = {
        "latitude": -23.45, "longitude": -58.45,
        "hourly": "precipitation,temperature_2m",
        "forecast_hours": 6, "timezone": "UTC", "models": "ncep_gefs_seamless"
    }
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get("https://ensemble-api.open-meteo.com/v1/ensemble", params=params)
            response.raise_for_status()
            payload = response.json()
        return {"available": True, "source": "Open-Meteo ensemble API",
                "model": payload.get("model"), "hourly": payload.get("hourly", {}),
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "note": "Ensemble guidance; member spread is not a calibrated severe-weather probability."}
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(502, f"GEFS/ensemble retrieval failed: {exc}")

from nowcast import router
app.include_router(router)


from extras import router as extras_router
app.include_router(extras_router)


# The trained artifact is deliberately optional. The Colab training script
# must produce and upload models/pswc_unet.pt before inference can be enabled.
@app.get("/api/ai/status")
def ai_status():
    model_path = os.path.join(os.path.dirname(__file__), "models", "pswc_unet.pt")
    available = os.path.isfile(model_path)
    return {
        "name": "PSWC experimental U-Net",
        "status": "model_artifact_available" if available else "awaiting_training",
        "trained": available,
        "inference_enabled": False,
        "model_path": "models/pswc_unet.pt",
        "target": "GOES-19 ABI C13 cold-cloud-top mask",
        "horizon_minutes": 30,
        "note": "No trained weights are included. This endpoint does not generate predictions."
    }

from lluvia import router as lluvia_router
app.include_router(lluvia_router)
\n\nfrom dmh import router as dmh_router\napp.include_router(dmh_router)\n