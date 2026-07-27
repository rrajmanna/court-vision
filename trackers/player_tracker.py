"""
PlayerTracker: runs YOLO detection + ByteTrack tracking to produce
persistent player IDs across frames.

Output format (one dict per frame):
    {track_id: {"bbox": [x1, y1, x2, y2], "class_name": "Player"}, ...}
"""

from ultralytics import YOLO

from configs.configs import PLAYER_CLASS_NAMES, PLAYER_DETECTION_CONF, TRACKER_CFG
from utils.stubs_utils import read_stub, save_stub


class PlayerTracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect_frames(self, frames, batch_size=20):
        """Runs tracking in batches (memory-friendly for long clips)."""
        results = []
        for i in range(0, len(frames), batch_size):
            batch = frames[i:i + batch_size]
            batch_results = self.model.track(
                batch,
                persist=True,
                conf=PLAYER_DETECTION_CONF,
                tracker=TRACKER_CFG,
                verbose=False,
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

            boxes = frame_result.boxes
            if boxes.id is None:
                tracks.append(frame_tracks)
                continue

            for box, track_id, cls_id in zip(
                boxes.xyxy.cpu().numpy(),
                boxes.id.int().cpu().tolist(),
                boxes.cls.int().cpu().tolist(),
            ):
                class_name = names[cls_id]
                if class_name not in PLAYER_CLASS_NAMES:
                    continue
                frame_tracks[track_id] = {
                    "bbox": box.tolist(),
                    "class_name": class_name,
                }
            tracks.append(frame_tracks)

        save_stub(stub_path, tracks)
        return tracks
