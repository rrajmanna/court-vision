"""Low-level cv2 drawing primitives shared across the drawer classes."""

import cv2
import numpy as np


def draw_ellipse(frame, bbox, color, track_id=None):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    center_x = (x1 + x2) // 2

    cv2.ellipse(
        frame,
        center=(center_x, y2),
        axes=(int((x2 - x1) * 0.55), int((x2 - x1) * 0.18)),
        angle=0.0,
        startAngle=-45,
        endAngle=235,
        color=color,
        thickness=2,
        lineType=cv2.LINE_4,
    )

    if track_id is not None:
        rect_w, rect_h = 34, 18
        rect_x1 = center_x - rect_w // 2
        rect_y1 = y2 - rect_h // 2 + 12
        cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x1 + rect_w, rect_y1 + rect_h), color, cv2.FILLED)
        cv2.putText(
            frame, str(track_id), (rect_x1 + 5, rect_y1 + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2,
        )
    return frame


def draw_triangle(frame, bbox, color):
    x1, y1, x2, _ = [int(v) for v in bbox]
    center_x = (x1 + x2) // 2
    tip = (center_x, y1)
    pts = np.array([tip, (tip[0] - 9, tip[1] - 16), (tip[0] + 9, tip[1] - 16)])
    cv2.drawContours(frame, [pts], 0, color, cv2.FILLED)
    cv2.drawContours(frame, [pts], 0, (0, 0, 0), 2)
    return frame


def draw_text_panel(frame, lines, origin=(20, 20), color=(255, 255, 255), bg=(0, 0, 0)):
    x, y = origin
    line_height = 24
    max_width = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for line in lines)
    cv2.rectangle(
        frame, (x - 8, y - 18), (x + max_width + 8, y + line_height * len(lines) - 8),
        bg, cv2.FILLED,
    )
    for i, line in enumerate(lines):
        cv2.putText(
            frame, line, (x, y + i * line_height),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA,
        )
    return frame
