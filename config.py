"""Tunable configuration for the basket counter."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class CounterConfig:
    """All production-tunable image-processing parameters."""

    # Tuned for IMG_3.png (1448x1086): full galvanized basket front face.
    roi: Optional[Tuple[int, int, int, int]] = (70, 330, 1390, 900)
    max_image_width: int = 1800
    blur_size: int = 5
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    sobel_threshold: int = 28
    canny_low: int = 45
    canny_high: int = 130
    horizontal_kernel_size: int = 25
    morphology_close_iterations: int = 1
    smoothing_window: int = 11
    minimum_peak_prominence: float = 0.16  # fraction of robust profile range
    minimum_peak_distance: int = 4
    min_basket_spacing: int = 50
    max_basket_spacing: int = 105
    peak_merge_distance: int = 20
    minimum_line_length: int = 45
    minimum_component_aspect: float = 3.0
    edge_band_percentile: float = 75.0

    # Primary detector: central zone containing repeated label/ID plates. All
    # coordinates are in the resized image. Set independently from the rail ROI.
    label_roi: Optional[Tuple[int, int, int, int]] = (320, 380, 860, 870)
    min_label_width: int = 28
    max_label_width: int = 190
    min_label_height: int = 12
    max_label_height: int = 80
    min_label_aspect_ratio: float = 1.4
    max_label_aspect_ratio: float = 8.0
    min_label_area: int = 450
    minimum_rectangularity: float = 0.45
    # Candidate center-x range relative to label_roi (not full-image x).
    expected_label_x_range: Tuple[int, int] = (20, 380)
    label_close_kernel: Tuple[int, int] = (11, 5)
    label_vertical_merge_distance: int = 22
    min_basket_center_spacing: int = 50
    max_basket_center_spacing: int = 110
    minimum_plate_detections: int = 3
    minimum_label_bands: int = 2

    # Fallback detector: cluster several nearby rails into one physical band.
    rail_cluster_height: int = 45
    minimum_rails_per_cluster: int = 2

    # PLC connectivity demonstration. ICMP verifies reachability only; it does
    # not write the count into a PLC tag or register.
    plc_ip: str = "10.138.12.2"
    plc_ping_timeout_seconds: float = 2.0
