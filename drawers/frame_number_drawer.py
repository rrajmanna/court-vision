"""Draws the current frame index -- handy for debugging/scrubbing to a moment."""

import cv2


class FrameNumberDrawer:
    def draw(self, frames):
        output = []
        for i, frame in enumerate(frames):
            frame = frame.copy()
            cv2.putText(
                frame, f"Frame: {i}", (frame.shape[1] - 160, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
            )
            output.append(frame)
        return output
