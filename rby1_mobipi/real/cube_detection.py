"""Full-frame detection of the colored CubeInCup cubes in 224x224 head RGB."""

import cv2
import numpy as np

from rby1_mobipi.experiments.image_registration import Alignment


CUBE_COLORS = {
    "green": ((58, 65, 58), (90, 255, 255)),
    "yellow": ((17, 100, 100), (30, 255, 255)),
}


class CubeColorDetector:
    """Return all compact foreground components consistent with the named lab cube."""

    def __init__(self, color):
        self.lower, self.upper = CUBE_COLORS[color]
        self.key = ("lab_cube_hsv_v1", color)

    def __call__(self, rgb):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, self.lower, self.upper)
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        height, width = rgb.shape[:2]
        candidates = []
        for bounds, center in zip(stats[1:], centers[1:]):
            x, y, w, h, area = map(int, bounds)
            short, long = sorted((w, h))
            if (not 15 <= area <= 160 or short < 3 or long > 20 or long > 2.2 * short
                    or area < .54 * w * h or min(x, y) == 0 or x + w >= width or y + h >= height):
                continue
            candidates.append(dict(bbox_xywh=[x, y, w, h], center_xy_px=center.tolist(), area_px=area))
        return candidates


def align_cube(detector, target, rgb):
    candidates = detector(rgb)
    metrics = dict(cube_reference=target, cube_candidates=candidates)
    if len(candidates) != 1:
        return Alignment("cube_missing" if not candidates else "cube_ambiguous", metrics)
    flow = np.asarray(candidates[0]["center_xy_px"]) - target["center_xy_px"]
    return Alignment("ok", metrics, flow=flow)
