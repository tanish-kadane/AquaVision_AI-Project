import argparse
import csv
import os
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

from aquavision import (
    load_config, select_polygon, point_in_polygon, water_level_percent,
    calculate_risk, draw_status, append_event
)

def parse_args():
    p = argparse.ArgumentParser(description="AquaVision AI drainage monitoring prototype")
    p.add_argument("--source", default="0", help="Camera index (0) or video file path")
    p.add_argument("--model", default="yolov8n.pt", help="Ultralytics model path; custom weights recommended for drain waste")
    p.add_argument("--config", default="config.json")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--no-display", action="store_true", help="Run without an OpenCV display window")
    return p.parse_args()

def main():
    args = parse_args()
    cfg = load_config(args.config)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: Could not open video source: {args.source}")

    model = YOLO(args.model)
    names = model.names
    history = deque(maxlen=max(2, int(cfg["trend_window_seconds"] * 2)))
    last_sample = 0.0
    last_level = None
    last_risk = "INITIALIZING"
    last_event_time = 0.0
    os.makedirs(os.path.dirname(cfg["event_log"]) or ".", exist_ok=True)

    print("AquaVision AI started. Press 'q' to quit.")
    print("Tip: press 'r' to select/reset the water-monitoring region.")
    print("This is a prototype; calibrate the ROI and validate alerts before real deployment.")

    polygon = None
    frame_count = 0
    fps_t0 = time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_count += 1
        display = frame.copy()
        h, w = frame.shape[:2]

        # User selects the region of interest (ROI) on the first frame.
        if polygon is None:
            polygon = select_polygon(frame, cfg.get("roi_points", []))
            if polygon is None:
                print("No ROI selected. Exiting.")
                break

        # Object detection: default COCO weights detect common objects such as bottles,
        # but not all litter types. Custom training is needed for reliable drain-waste detection.
        results = model.predict(frame, conf=args.conf, verbose=False)
        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
                confidence = float(box.conf[0].item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append({
                    "label": str(label), "confidence": confidence,
                    "box": (x1, y1, x2, y2),
                    "inside_roi": point_in_polygon(((x1+x2)//2, (y1+y2)//2), polygon)
                })
                color = (0, 210, 255) if detections[-1]["inside_roi"] else (180, 180, 180)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                cv2.putText(display, f"{label} {confidence:.2f}", (x1, max(18, y1-6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Estimate visible water level from a calibrated ROI.
        # This HSV-based method is only a baseline and can fail with reflections/turbidity.
        level = water_level_percent(frame, polygon, cfg)
        now = time.time()
        if now - last_sample >= 0.5:
            history.append((now, level))
            last_sample = now

        rise_per_min = 0.0
        if len(history) >= 2:
            old_t, old_level = history[0]
            elapsed = max(1.0, now - old_t)
            rise_per_min = (level - old_level) * 60.0 / elapsed

        risk, reasons, score = calculate_risk(
            level=level,
            rise_per_min=rise_per_min,
            detections=detections,
            cfg=cfg
        )
        last_level, last_risk = level, risk

        # Draw ROI and status panel.
        cv2.polylines(display, [np.array(polygon, dtype=np.int32)], True, (255, 200, 0), 2)
        draw_status(display, level, rise_per_min, risk, score, reasons, fps)

        # Log state changes / high-risk alerts, rate-limited to avoid repeated spam.
        if risk in ("HIGH", "CRITICAL") and now - last_event_time > cfg["alert_cooldown_seconds"]:
            append_event(cfg["event_log"], level, rise_per_min, risk, score, reasons)
            print(f"[{datetime.now().isoformat(timespec='seconds')}] {risk}: " + "; ".join(reasons))
            last_event_time = now

        # Update approximate FPS.
        if now - fps_t0 >= 1.0:
            fps = frame_count / max(0.001, now - fps_t0)
            frame_count, fps_t0 = 0, now

        if not args.no_display:
            cv2.imshow("AquaVision AI - Drainage Monitoring", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                polygon = select_polygon(frame, [])
                if polygon is None:
                    print("ROI selection cancelled; retaining previous ROI.")
        else:
            # Headless mode: avoid an unbounded, silent run.
            if int(now) % 60 == 0:
                print(f"Level={level:.1f}% Risk={risk} Score={score} Rise={rise_per_min:.1f}%/min")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
