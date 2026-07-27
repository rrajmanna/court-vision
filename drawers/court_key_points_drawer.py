"""Draws small circles on every detected court keypoint (useful for
sanity-checking your keypoint model and homography before trusting the
tactical view)."""

import cv2


class CourtKeyPointsDrawer:
    def draw(self, frames, all_keypoints):
        output = []
        for i, frame in enumerate(frames):
            frame = frame.copy()
            frame_kpts = all_keypoints[i] if i < len(all_keypoints) else None
            if frame_kpts:
                for idx, pt in enumerate(frame_kpts):
                    if pt is None:
                        continue
                    x, y = int(pt[0]), int(pt[1])
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), cv2.FILLED)
                    cv2.putText(
                        frame, str(idx), (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1,
                    )
            output.append(frame)
        return output
