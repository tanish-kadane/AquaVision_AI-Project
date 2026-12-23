# AquaVision AI — Drainage Monitoring Prototype

A student mini-project prototype that combines:
- YOLO object detection
- A user-selected drainage monitoring region (ROI)
- A basic configurable HSV-based visual water indicator
- Short-term trend analysis
- Rule-based risk score and CSV event logging

## Important limitations

This is a **prototype, not a reliable flood prediction or public-safety system**.
The water indicator is based on pixel colors and is sensitive to lighting, reflections,
muddy water, shadows, and camera angle. It is not a physical water-depth measurement.
Default YOLO COCO weights do **not** reliably detect leaves, drain blockages, or all
plastic litter. For a proper final-year-quality result, collect and label local images
and train a custom detector/segmenter for classes such as `plastic_waste`, `leaves`,
`mud_debris`, `open_water`, and `overflow`.

Never install a camera over a live drain or near electrical hazards. Use recorded video
or a safe mock drainage setup for testing. Do not use this prototype as the sole basis
for emergency decisions.

## 1. Install

Use Python 3.10 or 3.11 in a virtual environment.

### Windows PowerShell
```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Run using laptop webcam

```bash
python main.py --source 0
```

On first run, YOLO downloads `yolov8n.pt` if it is not already present. A window will
ask you to select a rectangular region covering the visible water/drain area. Drag the
rectangle and press ENTER/SPACE. Press `q` to quit. Press `r` to select the region again.

## 3. Run on a video file

```bash
python main.py --source "sample_drainage.mp4"
```

Use a video file you are allowed to use. A camera feed is not required for development.

## 4. Change model weights

```bash
python main.py --source 0 --model "runs/detect/train/weights/best.pt"
```

Use your own trained YOLO weights for waste detection. The pretrained COCO model can
recognize a limited set of common objects (for example bottles), but it is not a drain
litter model.

## 5. Calibrate the water indicator

Edit `config.json`:
- `water_hue_low`, `water_hue_high`: HSV hue range that matches the water appearance.
- `water_saturation_low`, `water_value_low`: adjust for local lighting and water color.
- `water_pixel_ratio_min`, `water_pixel_ratio_max`: map matching pixel fraction to a
  0–100 visual indicator.
- `high_water_percent`, `critical_water_percent`: risk thresholds for that indicator.
- `high_rise_percent_per_min`, `critical_rise_percent_per_min`: thresholds for the rate
  of change.

The values supplied are placeholders. Record examples of low, medium, and high water
levels and tune them against manually measured reference values. A stronger method is
to mark a fixed vertical ruler/scale in the scene and detect its visible waterline, or
train a segmentation model with labelled water pixels.

## 6. Output

High/critical events are saved to `data/events.csv`. The CSV includes timestamp, visual
water indicator, change rate, risk label, score, and reasons.

## 7. Suggested evaluation for your report

1. Record or stage at least 30 short clips covering normal water, rising water, debris,
   shadows, and reflections.
2. Manually label whether each clip has visible obstruction, rising water, and overflow.
3. Measure precision, recall, false-alert rate, and average processing FPS.
4. Compare the water indicator with manually recorded reference levels.
5. Report failure cases honestly (night lighting, rain on lens, muddy water, occlusion).
6. Keep a separate test set of clips not used for tuning.

## 8. Suggested next upgrades

- Train a custom YOLO model for local debris classes.
- Replace HSV water estimation with waterline detection against a known reference scale
  or a segmentation model.
- Add an SMS/email notification service only after alert accuracy has been evaluated.
- Add a Streamlit dashboard that reads `data/events.csv`.
