"""
SpeedAndDistanceCalculator: converts a sequence of per-player court
positions (meters) into cumulative distance covered and instantaneous
speed, using the video's fps to get real time deltas.

Speed is computed over a small rolling window (default 5 frames) rather
than frame-to-frame, since single-frame deltas are noisy (keypoint jitter
gets amplified once you divide by 1/fps).
"""

from utils.bbox_utils import euclidean_distance


class SpeedAndDistanceCalculator:
    def __init__(self, fps, window_frames=5):
        self.fps = fps
        self.window_frames = window_frames

    def calculate(self, court_positions):
        """
        court_positions: [{"players": {track_id: (x, y)}, "ball": (x, y) or None}, ...]

        Returns: {track_id: {"total_distance_m": float,
                              "speed_m_s": [per-frame speed, None where unknown]}}
        """
        n_frames = len(court_positions)
        track_ids = set()
        for frame in court_positions:
            track_ids.update(frame["players"].keys())

        results = {tid: {"total_distance_m": 0.0, "speed_m_s": [None] * n_frames} for tid in track_ids}

        for tid in track_ids:
            last_pos = None
            for i in range(n_frames):
                pos = court_positions[i]["players"].get(tid)
                if pos is not None and last_pos is not None:
                    results[tid]["total_distance_m"] += euclidean_distance(last_pos, pos)
                if pos is not None:
                    last_pos = pos

            for i in range(self.window_frames, n_frames):
                start_pos = court_positions[i - self.window_frames]["players"].get(tid)
                end_pos = court_positions[i]["players"].get(tid)
                if start_pos is None or end_pos is None:
                    continue
                dist = euclidean_distance(start_pos, end_pos)
                time_elapsed = self.window_frames / self.fps
                results[tid]["speed_m_s"][i] = round(dist / time_elapsed, 2)

        return results
