"""Overlays a running pass/interception counter."""

from drawers.utils import draw_text_panel


class PassAndInterceptionsDrawer:
    def draw(self, frames, events):
        output = []
        for i, frame in enumerate(frames):
            frame = frame.copy()
            passes = sum(1 for e in events if e["frame"] <= i and e["type"] == "pass")
            interceptions = sum(1 for e in events if e["frame"] <= i and e["type"] == "interception")
            draw_text_panel(
                frame, [f"Passes: {passes}", f"Interceptions: {interceptions}"],
                origin=(20, 130),
            )
            output.append(frame)
        return output
