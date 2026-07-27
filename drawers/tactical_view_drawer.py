"""
Renders a small top-down court mini-map in the corner of each frame,
using the court-coordinate positions from TacticalViewConverter. This is
the "coach's whiteboard" view -- flattened, camera-angle-independent.
"""

import cv2
import numpy as np

from configs.configs import COURT_LENGTH, COURT_WIDTH, TEAM_COLORS_BGR, BALL_COLOR_BGR

MAP_WIDTH_PX = 300
MAP_HEIGHT_PX = int(MAP_WIDTH_PX * COURT_WIDTH / COURT_LENGTH)
MARGIN = 10


class TacticalViewDrawer:
    def _court_to_map_px(self, point):
        x, y = point
        px = MARGIN + int((x / COURT_LENGTH) * (MAP_WIDTH_PX - 2 * MARGIN))
        py = MARGIN + int((1 - y / COURT_WIDTH) * (MAP_HEIGHT_PX - 2 * MARGIN))
        return px, py

    def draw(self, frames, court_positions, player_teams):
        output = []
        for i, frame in enumerate(frames):
            frame = frame.copy()
            mini_map = np.full((MAP_HEIGHT_PX, MAP_WIDTH_PX, 3), (30, 90, 30), dtype=np.uint8)
            cv2.rectangle(mini_map, (0, 0), (MAP_WIDTH_PX - 1, MAP_HEIGHT_PX - 1), (255, 255, 255), 1)

            frame_positions = court_positions[i] if i < len(court_positions) else {"players": {}, "ball": None}
            for track_id, pos in frame_positions.get("players", {}).items():
                team = player_teams[i].get(track_id, 1) if i < len(player_teams) else 1
                color = TEAM_COLORS_BGR.get(team, (255, 255, 255))
                cv2.circle(mini_map, self._court_to_map_px(pos), 4, color, cv2.FILLED)

            ball_pos = frame_positions.get("ball")
            if ball_pos is not None:
                cv2.circle(mini_map, self._court_to_map_px(ball_pos), 3, BALL_COLOR_BGR, cv2.FILLED)

            h, w = mini_map.shape[:2]
            fh, fw = frame.shape[:2]
            x_off, y_off = fw - w - 15, 15
            frame[y_off:y_off + h, x_off:x_off + w] = mini_map
            output.append(frame)
        return output
