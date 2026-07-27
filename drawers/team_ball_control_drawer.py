"""Overlays a running possession-percentage panel (team A % vs team B %)."""

from configs.configs import TEAM_COLORS_BGR
from drawers.utils import draw_text_panel


class TeamBallControlDrawer:
    def draw(self, frames, team_ball_control):
        output = []
        for i, frame in enumerate(frames):
            frame = frame.copy()
            so_far = [t for t in team_ball_control[: i + 1] if t is not None]
            lines = ["Possession:"]
            if so_far:
                for team in sorted(TEAM_COLORS_BGR.keys()):
                    pct = 100 * so_far.count(team) / len(so_far)
                    lines.append(f"Team {team}: {pct:.1f}%")
            else:
                lines.append("--")
            draw_text_panel(frame, lines, origin=(20, 30))
            output.append(frame)
        return output
