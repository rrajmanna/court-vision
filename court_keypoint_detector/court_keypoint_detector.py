"""
CourtKeypointDetector: runs a YOLO-pose model trained to output fixed
court landmarks (corners, key lines, etc.) instead of human joints.

Output format (one array per frame):
    keypoints[frame_idx] -> np.ndarray of shape (N, 2), or None entries
    for keypoints the model didn't detect in that frame (low confidence).
"""

import numpy as np
from ultralytics import YOLO

from utils.stubs_utils import read_stub, save_stub

KEYPOINT_CONF_THRESHOLD = 0.5


class CourtKeypointDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect_frames(self, frames, batch_size=20):
        results = []
        for i in range(0, len(frames), batch_size):
            batch = frames[i:i + batch_size]
            results.extend(self.model.predict(batch, verbose=False))
        return results

    def get_court_keypoints(self, frames, read_from_stub=False, stub_path=None):
        cached = read_stub(read_from_stub, stub_path)
        if cached is not None:
            return cached

        detections = self.detect_frames(frames)
        all_keypoints = []

        for result in detections:
            if result.keypoints is None or len(result.keypoints.xy) == 0:
                all_keypoints.append(None)
                continue

            # take the first (usually only) detected court instance
            xy = result.keypoints.xy[0].cpu().numpy()
            conf = result.keypoints.conf[0].cpu().numpy() if result.keypoints.conf is not None else None

            frame_kpts = []
            for i, point in enumerate(xy):
                if conf is not None and conf[i] < KEYPOINT_CONF_THRESHOLD:
                    frame_kpts.append(None)
                else:
                    frame_kpts.append((float(point[0]), float(point[1])))
            all_keypoints.append(frame_kpts)

        save_stub(stub_path, all_keypoints)
        return all_keypoints
