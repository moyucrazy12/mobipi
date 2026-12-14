"""Common ROI and affine image error for the standalone visual-servo experiment."""

from dataclasses import dataclass, field

import cv2
import numpy as np


METHODS = ("ecc", "ransac", "combined")


@dataclass
class Alignment:
    status: str
    confidence: dict = field(default_factory=dict)
    warp: np.ndarray | None = None
    flow: np.ndarray | None = None
    residual: float | None = None

    @property
    def error_px(self):
        if self.flow is None:
            return None
        return float(np.sqrt(np.mean(np.sum(self.flow.reshape(-1, 2) ** 2, axis=1))))

    def metrics(self):
        return dict(
            registration=self.status, confidence=self.confidence,
            reference_to_current_affine_roi_px=None if self.warp is None else self.warp.tolist(),
            center_displacement_px=None if self.flow is None else self.flow[-2:].tolist(),
            image_error_px=self.error_px, aligned_gray_rmse=self.residual,
        )


class Registration:
    def __init__(self, reference, roi):
        self.x, self.y, self.width, self.height = roi
        self.reference_rgb = self.crop(reference)
        self.reference = cv2.cvtColor(self.reference_rgb, cv2.COLOR_RGB2GRAY)
        self.orb = cv2.ORB_create(nfeatures=2000, edgeThreshold=15, fastThreshold=7)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.keys, self.descriptors = self.orb.detectAndCompute(self.reference, None)
        self.points = np.float32([
            (self.width * x, self.height * y)
            for x, y in ((.25, .25), (.75, .25), (.25, .75), (.75, .75), (.5, .5))
        ])

    def crop(self, image):
        return image[self.y:self.y + self.height, self.x:self.x + self.width]

    def _ransac(self, current, confidence):
        keys, descriptors = self.orb.detectAndCompute(current, None)
        if self.descriptors is None or descriptors is None:
            return None, "missing_orb_descriptors"

        reverse = {match.queryIdx: match.trainIdx
                   for match in self.matcher.match(descriptors, self.descriptors)}
        matches = []
        for pair in self.matcher.knnMatch(self.descriptors, descriptors, k=2):
            if len(pair) != 2:
                continue
            best, second = pair
            if (best.distance < .8 * second.distance
                    and reverse.get(best.trainIdx) == best.queryIdx):
                matches.append(best)
        confidence["matches"] = len(matches)
        if len(matches) < 8:
            return None, "too_few_orb_matches"

        source = np.float32([self.keys[m.queryIdx].pt for m in matches])
        target = np.float32([keys[m.trainIdx].pt for m in matches])
        warp, inliers = cv2.estimateAffine2D(source, target, method=cv2.RANSAC,
                                             ransacReprojThreshold=3.0)
        if warp is None:
            return None, "ransac_fit_failed"
        inliers = inliers.ravel().astype(bool)
        count = int(inliers.sum())
        confidence.update(inliers=count, inlier_ratio=count / len(matches))
        if count < 8 or count / len(matches) < .35:
            return None, "low_ransac_confidence"
        points = source[inliers]
        coverage = cv2.contourArea(cv2.convexHull(points)) / (self.width * self.height)
        residual = cv2.transform(points[None], warp)[0] - target[inliers]
        confidence.update(inlier_coverage=coverage,
                          inlier_rmse_px=float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))))
        if coverage < .04:
            return None, "poor_ransac_spatial_coverage"
        return warp.astype(np.float32), "ok"

    def _ecc(self, current, warp, confidence):
        # OpenCV estimates a reference-to-current warp. Translation scales with the pyramid.
        levels = (4, 2, 1) if warp is None else (1,)
        warp = np.eye(2, 3, dtype=np.float32) if warp is None else warp.copy()
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 70, 1e-5)
        for level in levels:
            size = (self.width // level, self.height // level)
            scale = np.array(size) / (self.width, self.height)
            scaled = warp.copy()
            scaled[:, :2] *= scale[:, None] / scale[None, :]
            scaled[:, 2] *= scale
            score, scaled = cv2.findTransformECC(
                cv2.resize(self.reference, size, interpolation=cv2.INTER_AREA),
                cv2.resize(current, size, interpolation=cv2.INTER_AREA),
                scaled, cv2.MOTION_AFFINE, criteria, None, 5,
            )
            warp[:, :2] = scaled[:, :2] * (scale[None, :] / scale[:, None])
            warp[:, 2] = scaled[:, 2] / scale
        confidence["ecc"] = float(score) if np.isfinite(score) else None
        return warp, "ok" if np.isfinite(score) and score >= .8 else "low_ecc_confidence"

    def _warp_image(self, image, warp, interpolation=cv2.INTER_LINEAR):
        return cv2.warpAffine(image, warp, (self.width, self.height),
                              flags=interpolation | cv2.WARP_INVERSE_MAP)

    def align(self, image, method, previous=None):
        current = cv2.cvtColor(self.crop(image), cv2.COLOR_RGB2GRAY)
        confidence = {}
        warp = previous if method == "ecc" else None
        stage = "ransac"
        try:
            if method in ("ransac", "combined"):
                warp, status = self._ransac(current, confidence)
                if status != "ok":
                    return Alignment(status, confidence)
            if method in ("ecc", "combined"):
                stage = "ecc"
                warp, status = self._ecc(current, warp, confidence)
                if status != "ok":
                    return Alignment(status, confidence)
        except cv2.error as error:
            confidence["opencv_error"] = str(error).strip()
            return Alignment(f"{stage}_failed", confidence)

        if not np.all(np.isfinite(warp)):
            return Alignment("nonfinite_warp", confidence)
        stretch = np.linalg.svd(warp[:, :2], compute_uv=False)
        if np.linalg.det(warp[:, :2]) <= 0 or stretch.min() < .5 or stretch.max() > 2:
            return Alignment("implausible_warp", confidence)
        valid = self._warp_image(np.ones_like(current), warp, cv2.INTER_NEAREST) > 0
        confidence["overlap"] = float(valid.mean())
        if confidence["overlap"] < .55:
            return Alignment("low_roi_overlap", confidence)
        diff = (self._warp_image(current, warp)[valid].astype(float) - self.reference[valid]) / 255
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        flow = (cv2.transform(self.points[None], warp)[0] - self.points).ravel()
        return Alignment("ok", confidence, warp, flow, rmse)

    def overlay(self, image, alignment):
        # Unwarped overlay shows raw misalignment. Magenta and green edges disagree.
        ref = self.reference
        cur = cv2.cvtColor(self.crop(image), cv2.COLOR_RGB2GRAY)
        raw = np.stack((ref, cur, ref), axis=-1)
        if alignment.warp is None:
            return raw
        aligned = self._warp_image(cur, alignment.warp)
        return np.hstack((raw, np.stack((ref, aligned, ref), axis=-1)))


def bounded_correction(jacobian, flow, limits, gain=.7):
    """Solve for a forward/yaw increment and scale both axes together to fit."""
    increment = -gain * np.linalg.lstsq(jacobian, flow, rcond=None)[0]
    scale = float(max(1., np.max(np.abs(increment) / limits)))
    return increment / scale, scale
