"""Draws a triangle marker above the tracked ball."""

from configs.configs import BALL_COLOR_BGR
from drawers.utils import draw_triangle


class BallTracksDrawer:
    def draw(self, frames, ball_tracks):
        output = []
        for i, frame in enumerate(frames):
            frame = frame.copy()
            ball_det = ball_tracks[i].get(1)
            if ball_det is not None:
                draw_triangle(frame, ball_det["bbox"], BALL_COLOR_BGR)
            output.append(frame)
        return output
