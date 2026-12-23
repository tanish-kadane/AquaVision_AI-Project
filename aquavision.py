import csv
import json
import os
from datetime import datetime

import cv2
import numpy as np

DEFAULT_CONFIG = {
    "roi_points": [],
    "water_hue_low": 75,
    "water_hue_high": 140,
    "water_saturation_low": 15,
    "water_value_low": 20,
    "water_pixel_ratio_max": 0.85,
    "water_pixel_ratio_min": 0.05,
    "high_water_percent": 70.0,
    "critical_water_percent": 88.0,
    "high_rise_percent_per_min": 8.0,
    "critical_rise_percent_per_min": 18.0,
    "obstruction_labels": ["bottle", "cup", "plastic bag", "bowl", "banana", "broccoli"],
    "obstruction_confidence": 0.45,
    "high_risk_score": 45,
    "critical_risk_score": 70,
    "trend_window_seconds": 30,
    "alert_cooldown_seconds": 30,
    "event_log": "data/events.csv"
}

def load_config(path):
    cfg = DEFAULT_CONFIG.copy()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = json.load(f)
        cfg.update(user_cfg)
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    return cfg

def select_polygon(frame, configured_points=None):
    """Select ROI with OpenCV's built-in polygon selector; press ENTER/SPACE to accept."""
    if configured_points and len(configured_points) >= 3:
        return [(int(x), int(y)) for x, y in configured_points]
    try:
        points = cv2.selectROI("Select rough drainage ROI, then ENTER", frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Select rough drainage ROI, then ENTER")
        x, y, w, h = map(int, points)
        if w <= 0 or h <= 0:
            return None
        # Rectangular ROI represented as polygon.
        return [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]
    except cv2.error:
        return None

def point_in_polygon(point, polygon):
    return cv2.pointPolygonTest(np.array(polygon, dtype=np.int32), point, False) >= 0

def roi_mask(shape, polygon):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(polygon, dtype=np.int32)], 255)
    return mask

def water_level_percent(frame, polygon, cfg):
    """
    Baseline visual water estimate: percentage of ROI pixels matching a configurable
    HSV range. This is NOT universal water segmentation. Use a fixed camera and
    tune HSV thresholds for the actual site. For a defensible demo, calibrate against
    manually marked water levels or use a reference scale / segmentation model.
    """
    mask = roi_mask(frame.shape, polygon)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    low = np.array([cfg["water_hue_low"], cfg["water_saturation_low"], cfg["water_value_low"]], dtype=np.uint8)
    high = np.array([cfg["water_hue_high"], 255, 255], dtype=np.uint8)
    selected = cv2.inRange(hsv, low, high)
    selected = cv2.bitwise_and(selected, selected, mask=mask)
    # Use fraction of ROI pixels that match the configured color range.
    roi_pixels = max(1, int(cv2.countNonZero(mask)))
    match_pixels = int(cv2.countNonZero(selected))
    ratio = match_pixels / roi_pixels
    # Map calibrated matching-pixel ratio into a rough 0-100 indicator.
    # The mapping is deliberately configurable and must be calibrated at the installation site.
    lo = float(cfg["water_pixel_ratio_min"])
    hi = float(cfg["water_pixel_ratio_max"])
    if hi <= lo:
        hi = lo + 0.01
    return float(np.clip((ratio - lo) / (hi - lo) * 100.0, 0.0, 100.0))

def calculate_risk(level, rise_per_min, detections, cfg):
    score = 0
    reasons = []
    if level >= cfg["critical_water_percent"]:
        score += 55
        reasons.append(f"water indicator critically high ({level:.1f}%)")
    elif level >= cfg["high_water_percent"]:
        score += 35
        reasons.append(f"water indicator high ({level:.1f}%)")

    if rise_per_min >= cfg["critical_rise_percent_per_min"]:
        score += 35
        reasons.append(f"rapid rise ({rise_per_min:.1f}%/min)")
    elif rise_per_min >= cfg["high_rise_percent_per_min"]:
        score += 20
        reasons.append(f"water indicator rising ({rise_per_min:.1f}%/min)")

    labels = {str(x).lower() for x in cfg["obstruction_labels"]}
    obstructions = [
        d for d in detections
        if d["inside_roi"] and d["label"].lower() in labels
        and d["confidence"] >= cfg["obstruction_confidence"]
    ]
    if obstructions:
        score += min(25, 10 + 5 * (len(obstructions)-1))
        reasons.append("possible debris/object in monitoring region")

    score = min(100, score)
    if score >= cfg["critical_risk_score"]:
        risk = "CRITICAL"
    elif score >= cfg["high_risk_score"]:
        risk = "HIGH"
    elif score >= 20:
        risk = "MEDIUM"
    else:
        risk = "LOW"
    if not reasons:
        reasons = ["no configured warning condition detected"]
    return risk, reasons, score

def draw_status(frame, level, rise, risk, score, reasons, fps):
    colors = {
        "LOW": (50, 180, 50),
        "MEDIUM": (0, 200, 255),
        "HIGH": (0, 130, 255),
        "CRITICAL": (0, 0, 255)
    }
    color = colors.get(risk, (255, 255, 255))
    panel_h = min(150, frame.shape[0])
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    lines = [
        f"AquaVision AI | Risk: {risk} | Score: {score}/100",
        f"Visual water indicator: {level:.1f}%  |  Trend: {rise:+.1f}%/min  |  FPS: {fps:.1f}",
        "Reason: " + "; ".join(reasons)[:150],
        "Prototype only: verify warnings manually; this is not a certified flood prediction system."
    ]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (12, 27 + i*30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58 if i != 3 else 0.45, color if i == 0 else (240, 240, 240), 2 if i == 0 else 1)

def append_event(path, level, rise, risk, score, reasons):
    exists = os.path.exists(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["timestamp", "water_indicator_percent", "rise_percent_per_min", "risk", "score", "reasons"])
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            round(level, 2), round(rise, 2), risk, score, " | ".join(reasons)
        ])
