"""Color-based tracking of the CubeInCup cube in a head-camera search region."""

import cv2
import numpy as np

from rby1_mobipi.experiments.image_registration import Alignment


class CubeRegistration:
    """Learn the cube color from one reference pixel and track its image centroid."""

    def __init__(self, rgb, roi, seed):
        self.x, self.y, self.width, self.height = roi
        u, v = seed
        if not (self.x < u < self.x + self.width - 1 and self.y < v < self.y + self.height - 1):
            raise ValueError("Cube seed must be inside the search ROI")
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        saturation, value = np.median(hsv[v - 1:v + 2, u - 1:u + 2, 1:], axis=(0, 1))
        if saturation < 75 or value < 60:
            raise ValueError("Pick a bright, saturated pixel on the cube face")
        # Use the seed's hue to avoid ordinary medians across the red hue wraparound.
        self.hue = int(hsv[v, u, 0])
        self.min_saturation = max(55, .50 * saturation)
        self.min_value = max(40, .40 * value)
        labels, components = self._components(rgb)
        picked = labels[v - self.y, u - self.x]
        self.reference = next((entry for label, entry in components if label == picked), None)
        if self.reference is None:
            raise ValueError("Cube seed does not identify a complete, compact color component")

    def _components(self, rgb):
        crop = rgb[self.y:self.y + self.height, self.x:self.x + self.width]
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        hue_delta = (hsv[..., 0].astype(np.int16) - self.hue + 90) % 180 - 90
        mask = ((np.abs(hue_delta) <= 12) & (hsv[..., 1] >= self.min_saturation)
                & (hsv[..., 2] >= self.min_value))
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        components = []
        for label in range(1, count):
            x, y, width, height, area = map(int, stats[label])
            if (area < 12 or min(width, height) < 3 or area < .45 * width * height
                    or max(width, height) > 2.5 * min(width, height)
                    or min(x, y) == 0 or x + width >= self.width or y + height >= self.height):
                continue
            components.append((label, dict(
                bbox_xywh=[x + self.x, y + self.y, width, height],
                center_xy_px=(centers[label] + [self.x, self.y]).tolist(),
                area_px=area,
            )))
        return labels, components

    def align(self, rgb):
        _, components = self._components(rgb)
        area = self.reference["area_px"]
        candidates = [entry for _, entry in components if .35 * area <= entry["area_px"] <= 2.8 * area]
        metrics = dict(cube_reference=self.reference, cube_candidates=candidates)
        if len(candidates) != 1:
            return Alignment("cube_missing" if not candidates else "cube_ambiguous", metrics)
        flow = np.asarray(candidates[0]["center_xy_px"]) - self.reference["center_xy_px"]
        return Alignment("ok", metrics, flow=flow)
