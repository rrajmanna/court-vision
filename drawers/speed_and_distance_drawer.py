"""Draws each tracked player's current speed and cumulative distance near their box."""

import cv2


class SpeedAndDistanceDrawer:
    def draw(self, frames, player_tracks, speed_distance_data):
        output = []
        for i, frame in enumerate(frames):
            frame = frame.copy()
            for track_id, det in player_tracks[i].items():
                data = speed_distance_data.get(track_id)
                if data is None:
                    continue
                speed = data["speed_m_s"][i] if i < len(data["speed_m_s"]) else None
                if speed is None:
                    continue
                x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
                text = f"{speed:.1f} m/s"
                cv2.putText(
                    frame, text, (x1, y2 + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1,
                )
            output.append(frame)
        return output
