"""Draws an ellipse + ID tag under each tracked player, colored by team."""

from configs.configs import REF_COLOR_BGR, TEAM_COLORS_BGR
from drawers.utils import draw_ellipse


class PlayerTracksDrawer:
    def draw(self, frames, player_tracks, player_teams, ball_holder_per_frame):
        output = []
        for i, frame in enumerate(frames):
            frame = frame.copy()
            holder = ball_holder_per_frame[i] if i < len(ball_holder_per_frame) else None

            for track_id, det in player_tracks[i].items():
                if det["class_name"] == "Ref":
                    color = REF_COLOR_BGR
                else:
                    team = player_teams[i].get(track_id, 1)
                    color = TEAM_COLORS_BGR.get(team, (255, 255, 255))

                if track_id == holder:
                    color = (0, 0, 255)  # highlight current ball handler

                draw_ellipse(frame, det["bbox"], color, track_id)
            output.append(frame)
        return output
