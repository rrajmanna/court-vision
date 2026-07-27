"""
BallTracker: detects the ball every frame and interpolates gaps.

The ball is small, fast, and frequently occluded (hands, rim, other
players), so straight per-frame detection leaves holes. We keep the
single highest-confidence detection per frame, then linearly interpolate
across missing frames so downstream possession/pass logic has a
continuous trajectory to work with.

Output format (one dict per frame):
    {1: {"bbox": [x1, y1, x2, y2]}}   # ball always keyed as track id 1
"""

import pandas as pd
from ultralytics import YOLO

from configs.configs import BALL_CLASS_NAMES, BALL_DETECTION_CONF
from utils.stubs_utils import read_stub, save_stub

BALL_TRACK_ID = 1


class BallTracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect_frames(self, frames, batch_size=20):
        results = []
        for i in range(0, len(frames), batch_size):
            batch = frames[i:i + batch_size]
            batch_results = self.model.predict(
                batch, conf=BALL_DETECTION_CONF, verbose=False
            )
            results.extend(batch_results)
        return results

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        cached = read_stub(read_from_stub, stub_path)
        if cached is not None:
            return cached

        detections = self.detect_frames(frames)
        tracks = []

        for frame_result in detections:
            names = frame_result.names
            frame_tracks = {}
            best_conf = -1.0
            best_bbox = None

            for box, conf, cls_id in zip(
                frame_result.boxes.xyxy.cpu().numpy(),
                frame_result.boxes.conf.cpu().tolist(),
                frame_result.boxes.cls.int().cpu().tolist(),
            ):
                if names[cls_id] not in BALL_CLASS_NAMES:
                    continue
                if conf > best_conf:
                    best_conf = conf
                    best_bbox = box.tolist()

            if best_bbox is not None:
                frame_tracks[BALL_TRACK_ID] = {"bbox": best_bbox}
            tracks.append(frame_tracks)

        tracks = self.interpolate_ball_positions(tracks)
        save_stub(stub_path, tracks)
        return tracks

    @staticmethod
    def interpolate_ball_positions(tracks):
        bboxes = [t.get(BALL_TRACK_ID, {}).get("bbox", [None] * 4) for t in tracks]
        df = pd.DataFrame(bboxes, columns=["x1", "y1", "x2", "y2"])
        df = df.interpolate(limit_direction="both")

        interpolated = []
        for row in df.to_numpy().tolist():
            if any(v is None or pd.isna(v) for v in row):
                interpolated.append({})
            else:
                interpolated.append({BALL_TRACK_ID: {"bbox": row}})
        return interpolated
