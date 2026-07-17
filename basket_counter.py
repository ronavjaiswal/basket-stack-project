"""Count stacked baskets using repeated label plates or grouped rail bands."""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from config import CounterConfig

Box = Tuple[int, int, int, int]


@dataclass
class PlateCandidate:
    box: Box
    center_y: int
    score: float


@dataclass
class DetectionResult:
    method: str
    candidates: List[int]
    groups: List[List[int]]
    centers: List[int]
    rejected: List[int]
    profile: np.ndarray
    raw_profile: np.ndarray
    plate_candidates: List[PlateCandidate] = field(default_factory=list)
    trusted: bool = True
    reason: str = ""

    # Compatibility names for callers of the original prototype.
    @property
    def accepted(self) -> List[int]:
        return self.centers

    @property
    def merged(self) -> List[int]:
        return [int(round(np.mean(group))) for group in self.groups]


def resize_if_needed(image: np.ndarray, max_width: int) -> Tuple[np.ndarray, float]:
    if max_width <= 0 or image.shape[1] <= max_width:
        return image, 1.0
    scale = max_width / image.shape[1]
    return cv2.resize(image, (max_width, int(round(image.shape[0] * scale))),
                      interpolation=cv2.INTER_AREA), scale


def parse_roi(text: str) -> Box:
    try:
        values = tuple(int(v.strip()) for v in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROI must contain four integers") from exc
    if len(values) != 4:
        raise argparse.ArgumentTypeError("ROI must be x1,y1,x2,y2")
    return values  # type: ignore[return-value]


def validate_roi(roi: Box, shape: Sequence[int]) -> None:
    x1, y1, x2, y2 = roi
    h, w = shape[:2]
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"invalid ROI {roi} for image size {w}x{h}")


def choose_interactive_roi(image: np.ndarray) -> Box:
    x, y, w, h = map(int, cv2.selectROI("Select basket front face", image, False, False))
    cv2.destroyWindow("Select basket front face")
    if w <= 0 or h <= 0:
        raise ValueError("ROI selection was cancelled or empty")
    roi = (x, y, x + w, y + h)
    print("Selected ROI: " + ",".join(map(str, roi)))
    return roi


def enhance_gray(roi_bgr: np.ndarray, cfg: CounterConfig) -> Tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    k = max(3, cfg.blur_size | 1)
    blurred = cv2.GaussianBlur(gray, (k, k), 0)
    clahe = cv2.createCLAHE(cfg.clahe_clip_limit, (cfg.clahe_grid_size,) * 2)
    return gray, clahe.apply(blurred)


def process_label_roi(roi_bgr: np.ndarray, cfg: CounterConfig) -> Dict[str, np.ndarray]:
    """Create masks designed to close plate borders/text into rectangles."""
    gray, enhanced = enhance_gray(roi_bgr, cfg)
    edges = cv2.Canny(enhanced, cfg.canny_low, cfg.canny_high)
    # Otsu catches light galvanized plates; edge closing also handles similar tones.
    _, bright = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, cfg.label_close_kernel)
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    bright_closed = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.bitwise_or(closed_edges, bright_closed)
    return {"label_gray": gray, "label_enhanced": enhanced,
            "label_edges": edges, "label_closed_edges": closed_edges,
            "label_mask": mask}


def find_plate_candidates(processed: Dict[str, np.ndarray],
                          cfg: CounterConfig) -> List[PlateCandidate]:
    """Filter closed contours using fixed-camera plate geometry."""
    # Closed edge contours preserve plate borders. The combined bright mask is
    # saved for diagnosis, but can fuse two plates via intervening bright rails.
    contours, _ = cv2.findContours(processed["label_closed_edges"], cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    candidates: List[PlateCandidate] = []
    xmin, xmax = cfg.expected_label_x_range
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = float(cv2.contourArea(contour))
        aspect = w / max(h, 1)
        rectangularity = area / max(float(w * h), 1.0)
        center_x = x + w // 2
        if not (cfg.min_label_width <= w <= cfg.max_label_width
                and cfg.min_label_height <= h <= cfg.max_label_height
                and cfg.min_label_aspect_ratio <= aspect <= cfg.max_label_aspect_ratio
                and area >= cfg.min_label_area
                and rectangularity >= cfg.minimum_rectangularity
                and xmin <= center_x <= xmax):
            continue
        size_score = min(1.0, area / max(cfg.min_label_area * 3.0, 1.0))
        candidates.append(PlateCandidate((x, y, w, h), y + h // 2,
                                         rectangularity + size_score))
    # Suppress near-identical nested contours while preserving two separate plates.
    kept: List[PlateCandidate] = []
    for candidate in sorted(candidates, key=lambda c: c.score, reverse=True):
        x, y, w, h = candidate.box
        if any(abs(candidate.center_y - other.center_y) <= 3
               and abs((x + w // 2) - (other.box[0] + other.box[2] // 2)) <= 6
               for other in kept):
            continue
        kept.append(candidate)
    return sorted(kept, key=lambda c: c.center_y)


def group_candidates_by_vertical_band(candidates: Sequence[PlateCandidate],
                                      merge_distance: int) -> List[List[PlateCandidate]]:
    groups: List[List[PlateCandidate]] = []
    for candidate in sorted(candidates, key=lambda c: c.center_y):
        if groups and candidate.center_y - int(np.mean([c.center_y for c in groups[-1]])) <= merge_distance:
            groups[-1].append(candidate)
        else:
            groups.append([candidate])
    return groups


def _best_regular_sequence(rows: Sequence[int], scores: Sequence[float],
                           min_spacing: int, max_spacing: int) -> List[int]:
    """Longest/strongest monotonic sequence satisfying center-to-center spacing."""
    if not rows:
        return []
    order = np.argsort(rows).tolist()
    ordered_rows = [int(rows[i]) for i in order]
    ordered_scores = [float(scores[i]) for i in order]
    states: List[Tuple[int, float, List[int]]] = []
    for i, row in enumerate(ordered_rows):
        state = (1, ordered_scores[i], [row])
        for j in range(i):
            gap = row - ordered_rows[j]
            if min_spacing <= gap <= max_spacing:
                option = (states[j][0] + 1, states[j][1] + ordered_scores[i],
                          states[j][2] + [row])
                if option[:2] > state[:2]:
                    state = option
        states.append(state)
    return max(states, key=lambda state: (state[0], state[1]))[2]


def validate_layer_spacing(rows: Sequence[int], scores: Sequence[float],
                           cfg: CounterConfig) -> List[int]:
    return _best_regular_sequence(rows, scores, cfg.min_basket_center_spacing,
                                  cfg.max_basket_center_spacing)


def detect_layers_from_labels(roi_bgr: np.ndarray, cfg: CounterConfig
                              ) -> Tuple[DetectionResult, Dict[str, np.ndarray]]:
    processed = process_label_roi(roi_bgr, cfg)
    plates = find_plate_candidates(processed, cfg)
    bands = group_candidates_by_vertical_band(plates, cfg.label_vertical_merge_distance)
    rows = [int(round(np.average([c.center_y for c in band],
                                 weights=[c.score for c in band]))) for band in bands]
    scores = [sum(c.score for c in band) for band in bands]
    accepted = validate_layer_spacing(rows, scores, cfg)
    trusted = (len(plates) >= cfg.minimum_plate_detections
               and len(accepted) >= cfg.minimum_label_bands)
    reason = (f"{len(plates)} plate contours, {len(bands)} vertical bands"
              if trusted else
              f"labels not trusted: need >= {cfg.minimum_plate_detections} plate contours "
              f"and >= {cfg.minimum_label_bands} spaced bands; got {len(plates)} and {len(accepted)}")
    return DetectionResult("label", rows, [[c.center_y for c in band] for band in bands],
                           accepted, sorted(set(rows) - set(accepted)),
                           np.zeros(roi_bgr.shape[0], np.float32),
                           np.zeros(roi_bgr.shape[0], np.float32), plates, trusted, reason), processed


def process_roi(roi_bgr: np.ndarray, cfg: CounterConfig) -> Dict[str, np.ndarray]:
    """Preprocess horizontal rails (also retained for legacy mode)."""
    gray, enhanced = enhance_gray(roi_bgr, cfg)
    sobel = cv2.convertScaleAbs(cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3))
    _, sobel_mask = cv2.threshold(sobel, cfg.sobel_threshold, 255, cv2.THRESH_BINARY)
    canny = cv2.Canny(enhanced, cfg.canny_low, cfg.canny_high)
    combined = cv2.bitwise_or(sobel_mask, canny)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,
                                       (max(3, cfg.horizontal_kernel_size), 1))
    horizontal = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    horizontal = cv2.morphologyEx(horizontal, cv2.MORPH_CLOSE, kernel,
                                  iterations=cfg.morphology_close_iterations)
    filtered = np.zeros_like(horizontal)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(horizontal, 8)
    for label in range(1, count):
        _, _, w, h, area = stats[label]
        if (w >= cfg.minimum_line_length and w / max(h, 1) >= cfg.minimum_component_aspect
                and area >= cfg.minimum_line_length):
            filtered[labels == label] = 255
    return {"gray": gray, "enhanced": enhanced, "sobel": sobel, "canny": canny,
            "horizontal": horizontal, "filtered": filtered}


def smooth_1d(values: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window) | 1)
    return (values.astype(np.float32) if window == 1 else
            np.convolve(values, np.ones(window, np.float32) / window,
                        mode="same").astype(np.float32))


def find_peaks(profile: np.ndarray, cfg: CounterConfig) -> List[int]:
    if len(profile) < 3 or float(profile.max()) <= 0:
        return []
    low, high = np.percentile(profile, [20, 95])
    threshold = low + cfg.minimum_peak_prominence * max(high - low, 1.0)
    local = [i for i in range(1, len(profile) - 1)
             if profile[i] >= threshold and profile[i] > profile[i - 1]
             and profile[i] >= profile[i + 1]]
    selected: List[int] = []
    for row in sorted(local, key=lambda i: float(profile[i]), reverse=True):
        if all(abs(row - other) >= cfg.minimum_peak_distance for other in selected):
            selected.append(row)
    return sorted(selected)


def detect_horizontal_rails(processed: Dict[str, np.ndarray], cfg: CounterConfig
                            ) -> Tuple[List[int], np.ndarray, np.ndarray]:
    filtered = processed["filtered"].astype(np.float32) / 255.0
    gradient = processed["sobel"].astype(np.float32) / 255.0
    raw = filtered.mean(axis=1) + 0.5 * (gradient * (filtered > 0)).mean(axis=1)
    profile = smooth_1d(raw, cfg.smoothing_window)
    return find_peaks(profile, cfg), profile, raw


def cluster_rails_into_baskets(rails: Sequence[int], profile: np.ndarray,
                               cfg: CounterConfig) -> List[List[int]]:
    """Pack rails into non-chaining bands limited by one basket's physical height."""
    groups: List[List[int]] = []
    for rail in sorted(rails):
        if groups and rail - groups[-1][0] <= cfg.rail_cluster_height:
            groups[-1].append(rail)
        else:
            groups.append([rail])
    return [group for group in groups if len(group) >= cfg.minimum_rails_per_cluster]


def detect_layers_from_rails(processed: Dict[str, np.ndarray], cfg: CounterConfig,
                             legacy: bool = False) -> DetectionResult:
    rails, profile, raw = detect_horizontal_rails(processed, cfg)
    if legacy:
        groups = [[row] for row in rails]
        centers = _best_regular_sequence(rails, [float(profile[r]) for r in rails],
                                         cfg.min_basket_spacing, cfg.max_basket_spacing)
        method = "legacy"
    else:
        groups = cluster_rails_into_baskets(rails, profile, cfg)
        centers_all = [int(round(np.average(group,
                                            weights=[profile[r] + 1e-6 for r in group])))
                       for group in groups]
        scores = [sum(float(profile[r]) for r in group) for group in groups]
        centers = validate_layer_spacing(centers_all, scores, cfg)
        method = "rail-band"
    return DetectionResult(method, rails, groups, centers,
                           sorted(set(rails) - set(centers)), profile, raw,
                           trusted=bool(centers),
                           reason=f"{len(rails)} rails grouped into {len(groups)} basket bands")


def choose_best_detection(label_result: DetectionResult,
                          rail_result: DetectionResult) -> DetectionResult:
    return label_result if label_result.trusted else rail_result


def ping_plc(ip: str, timeout_seconds: float) -> bool:
    """Send one ICMP echo request and return whether the PLC replied."""
    count_flag = "-n" if platform.system().lower() == "windows" else "-c"
    try:
        completed = subprocess.run(
            ["ping", count_flag, "1", ip],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=max(0.1, timeout_seconds),
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


# Backward-compatible name: now returns grouped rail bands, never raw peak count.
def detect_layers(processed: Dict[str, np.ndarray], cfg: CounterConfig) -> DetectionResult:
    return detect_layers_from_rails(processed, cfg)


def draw_debug(image: np.ndarray, roi: Box, result: DetectionResult,
               label_roi: Box | None = None) -> np.ndarray:
    canvas = image.copy()
    x1, y1, x2, y2 = roi
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 180, 0), 2)
    active_roi = label_roi if result.method == "label" and label_roi else roi
    ax1, ay1, ax2, ay2 = active_roi
    if label_roi is not None:
        cv2.rectangle(canvas, label_roi[:2], label_roi[2:], (255, 0, 255), 2)
    for plate in result.plate_candidates:
        px, py, pw, ph = plate.box
        cv2.rectangle(canvas, (ax1 + px, ay1 + py), (ax1 + px + pw, ay1 + py + ph),
                      (255, 255, 0), 2)
    accepted = set(result.centers)
    group_centers = {int(round(np.mean(group))) for group in result.groups if group}
    for row in result.candidates:
        cv2.line(canvas, (ax1, ay1 + row), (ax2, ay1 + row), (0, 0, 210), 1)
    for row in group_centers:
        cv2.line(canvas, (ax1, ay1 + row), (ax2, ay1 + row), (0, 165, 255), 2)
    for row in result.centers:
        cv2.line(canvas, (ax1, ay1 + row), (ax2, ay1 + row), (0, 220, 0), 3)
    title_y = max(30, ay1 - 12)
    cv2.putText(canvas, f"{result.method}: {len(result.centers)} baskets", (ax1, title_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    return canvas


def draw_profile(result: DetectionResult, width: int = 700) -> np.ndarray:
    height = max(240, len(result.profile))
    plot = np.full((height, width, 3), 245, np.uint8)
    maximum = max(float(result.profile.max()), 1e-6)
    scale_y = (height - 1) / max(len(result.profile) - 1, 1)
    if result.profile.any():
        points = np.array([(int(10 + v / maximum * (width - 30)), int(i * scale_y))
                           for i, v in enumerate(result.profile)], np.int32)
        cv2.polylines(plot, [points], False, (50, 50, 50), 2)
    for row in result.candidates:
        y = int(row * scale_y)
        x = int(10 + result.profile[row] / maximum * (width - 30))
        cv2.circle(plot, (x, y), 4, (0, 0, 220), -1)
    for row in result.centers:
        cv2.line(plot, (0, int(row * scale_y)), (width - 1, int(row * scale_y)),
                 (0, 180, 0), 2)
    cv2.putText(plot, f"{result.method}: red=rails, green=basket centers", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    return plot


def save_outputs(output_dir: Path, image: np.ndarray, roi: Box, label_roi: Box,
                 processed: Dict[str, np.ndarray], label_processed: Dict[str, np.ndarray],
                 result: DetectionResult, save_intermediate: bool) -> Tuple[np.ndarray, np.ndarray]:
    output_dir.mkdir(parents=True, exist_ok=True)
    debug = draw_debug(image, roi, result, label_roi)
    profile_plot = draw_profile(result)
    cv2.imwrite(str(output_dir / "debug.jpg"), debug)
    cv2.imwrite(str(output_dir / "projection_profile.png"), profile_plot)
    if save_intermediate:
        for name, data in {**processed, **label_processed}.items():
            cv2.imwrite(str(output_dir / f"{name}.png"), data)
        x1, y1, x2, y2 = roi
        cv2.imwrite(str(output_dir / "roi.png"), image[y1:y2, x1:x2])
        x1, y1, x2, y2 = label_roi
        cv2.imwrite(str(output_dir / "label_roi.png"), image[y1:y2, x1:x2])
    return debug, profile_plot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--interactive-roi", action="store_true")
    parser.add_argument("--roi", type=parse_roi, help="rail ROI x1,y1,x2,y2")
    parser.add_argument("--label-roi", type=parse_roi, help="label ROI x1,y1,x2,y2")
    parser.add_argument("--method", choices=("auto", "label", "rail", "legacy"),
                        default="auto", help="auto prefers labels, then rail bands")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save-intermediate", action="store_true")
    parser.add_argument("--plc-ip", help="PLC IP for the post-count ICMP ping")
    parser.add_argument("--no-plc-ping", action="store_true",
                        help="skip the post-count PLC reachability check")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    image = cv2.imread(str(args.image))
    if image is None:
        print(f"Error: cannot read image: {args.image}", file=sys.stderr)
        return 2
    cfg = CounterConfig()
    image, scale = resize_if_needed(image, cfg.max_image_width)
    if scale != 1.0:
        print(f"Resized image by {scale:.4f} to {image.shape[1]}x{image.shape[0]}")
    try:
        roi = choose_interactive_roi(image) if args.interactive_roi else (args.roi or cfg.roi)
        if roi is None:
            raise ValueError("rail ROI is not configured")
        label_roi = args.label_roi or cfg.label_roi or roi
        validate_roi(roi, image.shape)
        validate_roi(label_roi, image.shape)
    except (ValueError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    x1, y1, x2, y2 = roi
    rail_processed = process_roi(image[y1:y2, x1:x2], cfg)
    lx1, ly1, lx2, ly2 = label_roi
    label_result, label_processed = detect_layers_from_labels(
        image[ly1:ly2, lx1:lx2], cfg)
    rail_result = detect_layers_from_rails(rail_processed, cfg)
    if args.method == "label":
        result = label_result
    elif args.method == "rail":
        result = rail_result
    elif args.method == "legacy":
        result = detect_layers_from_rails(rail_processed, cfg, legacy=True)
    else:
        result = choose_best_detection(label_result, rail_result)

    debug, profile = save_outputs(args.output_dir, image, roi, label_roi,
                                  rail_processed, label_processed, result,
                                  args.save_intermediate)
    print(f"Rail ROI: {','.join(map(str, roi))}")
    print(f"Label ROI: {','.join(map(str, label_roi))}")
    print(f"Label candidates: {[c.box for c in label_result.plate_candidates]}")
    print(f"Label band rows: {label_result.candidates}")
    print(f"Label assessment: {label_result.reason}")
    print(f"Raw horizontal rail rows: {rail_result.candidates}")
    print(f"Rail clusters: {rail_result.groups}")
    print(f"Selected method: {result.method}")
    print(f"Accepted basket center rows: {result.centers}")
    print(f"Spacing between basket centers: {np.diff(result.centers).tolist()}")
    print(f"Final basket count: {len(result.centers)}")
    if not args.no_plc_ping:
        plc_ip = args.plc_ip or cfg.plc_ip
        reachable = ping_plc(plc_ip, cfg.plc_ping_timeout_seconds)
        state = "OK" if reachable else "FAIL"
        detail = "replied to ICMP ping" if reachable else "did not reply to ICMP ping"
        print(f"PLC communication [{state}]: {plc_ip} {detail}")
        print(f"Basket count for PLC: {len(result.centers)}")
    print(f"Debug outputs: {args.output_dir.resolve()}")
    if args.show:
        cv2.imshow("Basket detections", debug)
        cv2.imshow("Projection profile", profile)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
