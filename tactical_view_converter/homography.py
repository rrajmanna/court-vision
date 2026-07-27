"""
Homography: wraps cv2's perspective transform to convert between raw
camera pixel coordinates and real-world court coordinates (meters).

Uses cv2.findHomography with RANSAC rather than getPerspectiveTransform
so it's robust to a noisy keypoint or two -- getPerspectiveTransform needs
exactly 4 points and trusts all of them; findHomography can take more than
4 and will down-weight outliers.
"""

import cv2
import numpy as np

from configs.configs import MIN_KEYPOINTS_FOR_HOMOGRAPHY


class Homography:
    def __init__(self, image_points, court_points):
        """
        image_points: list of (x, y) pixel coordinates detected in the frame
        court_points: list of (x, y) real-world court coordinates (meters),
                      in the same order/indices as image_points
        """
        image_points = np.array(image_points, dtype=np.float32)
        court_points = np.array(court_points, dtype=np.float32)

        if len(image_points) < MIN_KEYPOINTS_FOR_HOMOGRAPHY:
            raise ValueError(
                f"Need at least {MIN_KEYPOINTS_FOR_HOMOGRAPHY} keypoint "
                f"correspondences for homography, got {len(image_points)}."
            )

        self.matrix, _ = cv2.findHomography(image_points, court_points, cv2.RANSAC, 5.0)
        if self.matrix is None:
            raise ValueError("Homography estimation failed (degenerate point set).")

    def transform_point(self, point):
        p = np.array([[point]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(p, self.matrix)
        return float(transformed[0, 0, 0]), float(transformed[0, 0, 1])

    def transform_points(self, points):
        pts = np.array([points], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pts, self.matrix)
        return [(float(x), float(y)) for x, y in transformed[0]]
