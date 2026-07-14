# Wire-basket stack counter

An explainable OpenCV prototype for counting galvanized wire-frame baskets in a
fixed camera view. It does **not** treat every horizontal rail as a basket.

## Setup and command line

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python basket_counter.py \
  --image frame.jpg \
  --output-dir outputs/frame \
  --roi 70,330,1390,900 \
  --label-roi 320,380,860,870 \
  --method auto \
  --save-intermediate
```

Available methods are:

- `auto` (default): use label bands when sufficiently supported, otherwise fall
  back to grouped rail bands.
- `label`: force rectangular label/plate detection, even when its trust test fails.
- `rail`: force multi-rail basket-band grouping.
- `legacy`: preserve the original peak-per-layer detector for comparison only.

`--interactive-roi` selects and prints the rail ROI. `--label-roi` is independent
because it should cover only the narrow central zone in which the two front label
plates repeat. Coordinates refer to the optionally resized image. `--show` opens
the result windows; `--save-intermediate` saves every processing mask.

## Detection logic

### Primary: label plates

The label ROI is converted to grayscale, blurred, and CLAHE-enhanced. Canny edges
are morphologically closed to recover plate borders. Contours are filtered by
width, height, area, aspect ratio, rectangularity, and expected x-position.
Nested text/border contours are suppressed. The remaining rectangles are grouped
by center-y, so two plates and multiple contours at the same height become one
basket band. A spacing-constrained sequence chooses the final basket centers.

Auto mode trusts this result only when both `minimum_plate_detections` and
`minimum_label_bands` are satisfied. Otherwise it reports the reason and falls
back to rail bands.

### Fallback: rail bands

Sobel-Y, Canny, horizontal morphology, connected-component filtering, and a row
projection find individual rails. Nearby rails are packed into groups whose total
height cannot exceed `rail_cluster_height`; this deliberately prevents transitive
clustering across an entire stack. Groups with too few rails are rejected. Each
remaining group contributes one weighted center, and only a center sequence with
valid basket-to-basket spacing is retained.

The final count is always the number of validated label bands or rail groups—never
the number of raw horizontal peaks.

## Configuration and calibration

All thresholds are in `CounterConfig` in `config.py`, including:

- `roi` and `label_roi`
- label width, height, aspect-ratio, area, rectangularity, and x-position limits
- label vertical merge distance and minimum evidence needed to trust label mode
- minimum/maximum basket-center spacing
- rail-cluster height and minimum rails per group
- blur, CLAHE, Sobel/Canny, morphology, projection, and legacy parameters

For a fixed production camera, calibrate in this order:

1. Set a tight `label_roi` containing the repeated plates but little else.
2. Inspect `label_closed_edges.png` and `debug.jpg`, then measure valid plate
   boxes to set the geometry filters and expected local x-range.
3. Measure adjacent physical basket centers to set the center-spacing bounds.
4. Adjust `label_vertical_merge_distance` until two plates/text contours at one
   height form one band without merging adjacent baskets.
5. Tune the fallback `rail_cluster_height` to contain the rails belonging to one
   basket while remaining smaller than basket pitch.

Debug colors are cyan for plate boxes, red for raw evidence, orange for group
centers, and green for accepted basket centers. Diagnostics print all plate boxes,
label bands, raw rail rows, rail clusters, chosen method, spacing, and final count.

## Limitations

Strong geometric constraints are intentional and must be recalibrated if camera
scale or position changes. Label mode can fail when plates are occluded, reflective,
or outside the configured x-range. Rail grouping can fail if rails from adjacent
baskets overlap vertically or if perspective changes basket height substantially.
In those cases, perspective rectification or separate near/far spacing bands are
the next classical-vision improvements; no learned detector is used here.
