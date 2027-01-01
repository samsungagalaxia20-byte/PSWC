"""PSWC experimental nowcasting utilities.

These functions operate only on observed gridded fields supplied by the caller.
They do not fetch satellite/radar data and must not be presented as an operational
storm detector until connected to quality-controlled observations and validated.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
import time

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from scipy.ndimage import gaussian_filter, shift


@dataclass
class MotionEstimate:
    u_px_per_step: float
    v_px_per_step: float
    speed_px_per_step: float
    direction_deg: float
    confidence: float


def _as_field(value: Any) -> np.ndarray:
    field = np.asarray(value, dtype=np.float32)
    if field.ndim != 2 or min(field.shape) < 3:
        raise ValueError("Expected a 2-D grid at least 3x3.")
    if not np.isfinite(field).all():
        raise ValueError("Input field contains missing or non-finite values.")
    return field


def estimate_translation(previous: Any, current: Any, max_shift: int = 20) -> MotionEstimate:
    """Estimate bulk image translation by normalized cross-correlation.

    Returns displacement in grid pixels between consecutive frames. Positive u
    means right/east on the array; positive v means down/south. Direction is
    meteorological bearing *toward*, clockwise from north.
    """
    a, b = _as_field(previous), _as_field(current)
    if a.shape != b.shape:
        raise ValueError("Previous and current grids must have identical shapes.")
    if max_shift < 1:
        raise ValueError("max_shift must be >= 1.")

    a = gaussian_filter(a - a.mean(), 1.0)
    b = gaussian_filter(b - b.mean(), 1.0)
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm <= 1e-12:
        return MotionEstimate(0.0, 0.0, 0.0, 0.0, 0.0)

    best = (-float("inf"), 0, 0)
    h, w = a.shape
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            y0, y1 = max(0, dy), min(h, h + dy)
            x0, x1 = max(0, dx), min(w, w + dx)
            if y1 - y0 < 3 or x1 - x0 < 3:
                continue
            aa = a[y0:y1, x0:x1]
            bb = b[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
            denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
            score = float(np.sum(aa * bb) / denom) if denom > 1e-12 else -1.0
            if score > best[0]:
                best = (score, dx, dy)

    score, dx, dy = best
    speed = float(np.hypot(dx, dy))
    bearing = float((np.degrees(np.arctan2(dx, -dy)) + 360.0) % 360.0)
    confidence = float(np.clip((score + 1.0) / 2.0, 0.0, 1.0))
    return MotionEstimate(float(dx), float(dy), speed, bearing, confidence)


def advect_field(field: Any, u_px_per_step: float, v_px_per_step: float,
                 steps: int = 1, order: int = 1) -> np.ndarray:
    """Translate a gridded field forward using constant bulk motion."""
    data = _as_field(field)
    if steps < 0:
        raise ValueError("steps must be >= 0.")
    if order not in (0, 1, 3):
        raise ValueError("order must be 0, 1, or 3.")
    return shift(data, shift=(v_px_per_step * steps, u_px_per_step * steps),
                 order=order, mode="constant", cval=np.nan, prefilter=order > 1)


def threshold_objects(field: Any, threshold: float) -> dict[str, Any]:
    """Return threshold mask and connected-component summary for a real input grid."""
    from scipy.ndimage import label, find_objects

    data = _as_field(field)
    mask = data >= float(threshold)
    labels, count = label(mask)
    objects = []
    for index, bounds in enumerate(find_objects(labels), start=1):
        if bounds is None:
            continue
        region = labels[bounds] == index
        ys, xs = np.where(region)
        y0, x0 = bounds[0].start, bounds[1].start
        objects.append({
            "id": index,
            "pixel_count": int(region.sum()),
            "centroid_y": float(y0 + ys.mean()),
            "centroid_x": float(x0 + xs.mean()),
            "bounds": [int(bounds[1].start), int(bounds[0].start),
                       int(bounds[1].stop), int(bounds[0].stop)],
        })
    return {"threshold": float(threshold), "objects": objects, "mask": mask}


def build_nowcast(previous: Any, current: Any, threshold: float,
                  lead_steps: tuple[int, ...] = (1, 2)) -> dict[str, Any]:
    """Experimental extrapolation nowcast from two consecutive observed grids.

    Lead steps are frame intervals, not minutes. Convert them to real lead times
    only when the caller supplies the actual source frame cadence.
    """
    motion = estimate_translation(previous, current)
    detections = threshold_objects(current, threshold)
    forecasts = []
    for lead in lead_steps:
        projected = advect_field(current, motion.u_px_per_step,
                                 motion.v_px_per_step, steps=int(lead))
        forecasts.append({
            "lead_steps": int(lead),
            "field": projected,
            "method": "constant_translation_extrapolation",
        })
    return {
        "status": "experimental",
        "motion": {
            "u_px_per_step": motion.u_px_per_step,
            "v_px_per_step": motion.v_px_per_step,
            "speed_px_per_step": motion.speed_px_per_step,
            "direction_toward_deg": motion.direction_deg,
            "confidence": motion.confidence,
        },
        "detections": detections,
        "forecasts": forecasts,
        "limitations": [
            "Requires two quality-controlled, georeferenced observed grids.",
            "Does not classify storm severity or predict tornadoes, hail, or damaging winds.",
            "Constant-motion extrapolation does not model storm initiation or growth.",
            "Lead steps must be mapped to real timestamps by the data-ingestion layer.",
        ],
    }


router = APIRouter(prefix="/api/nowcast", tags=["nowcast"])


class NowcastRequest(BaseModel):
    previous: list[list[float]]
    current: list[list[float]]
    threshold: float
    lead_steps: list[int] = Field(default_factory=lambda: [1, 2])


@router.post("/estimate")
def estimate_nowcast_endpoint(request: NowcastRequest):
    """Experimental optical translation extrapolation for supplied observed grids."""
    try:
        result = build_nowcast(
            request.previous,
            request.current,
            request.threshold,
            tuple(request.lead_steps),
        )
        # Return JSON-safe summaries; never expose NumPy arrays or NaN values.
        forecasts = []
        for item in result["forecasts"]:
            grid = item["field"]
            safe_grid = [
                [float(v) if np.isfinite(v) else None for v in row]
                for row in grid
            ]
            forecasts.append({
                "lead_steps": item["lead_steps"],
                "method": item["method"],
                "projected_field": safe_grid,
            })
        return {
            "status": result["status"],
            "motion": result["motion"],
            "detections": {
                "threshold": result["detections"]["threshold"],
                "objects": result["detections"]["objects"],
            },
            "forecasts": forecasts,
            "limitations": result["limitations"],
        }
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))


# Lightweight status endpoint. No observation ingestion pipeline is connected yet,
# so this deliberately returns an empty feature list instead of fabricated cells.
_nowcast_status_cache = {"t": 0.0, "d": None}


@router.get("")
def nowcast_status():
    now = time.time()
    if now - _nowcast_status_cache["t"] > 600 or _nowcast_status_cache["d"] is None:
        _nowcast_status_cache.update(
            t=now,
            d={
                "status": "waiting_for_observations",
                "features": [],
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "message": (
                    "No satellite/radar ingestion pipeline is connected to the "
                    "nowcasting engine yet. No storm cells are being reported."
                ),
            },
        )
    return _nowcast_status_cache["d"]
