"""
TacticalViewConverter: turns per-frame detected court keypoints into a
per-frame homography, then uses it to map player foot positions (and the
ball) from camera pixels into real-world court coordinates (meters).

Because the broadcast camera pans/zooms, a single global homography
doesn't hold for the whole clip -- we rebuild it every frame from
whichever keypoints were confidently detected in that frame.
"""

from configs.configs import COURT_KEYPOINTS, MIN_KEYPOINTS_FOR_HOMOGRAPHY
from tactical_view_converter.homography import Homography
from utils.bbox_utils import get_foot_position


class TacticalViewConverter:
    def transform_frame(self, frame_keypoints, player_tracks_frame, ball_tracks_frame):
        """
        frame_keypoints: list where index i is (x, y) pixel coords for
                         COURT_KEYPOINTS[i], or None if not detected
        Returns: (player_positions, ball_position) in court meters, or
                 (None, None) if this frame can't be resolved (camera cut,
                 too few keypoints visible, etc.)
        """
        if frame_keypoints is None:
            return None, None

        image_pts, court_pts = [], []
        for i, pt in enumerate(frame_keypoints):
            if pt is not None and i < len(COURT_KEYPOINTS):
                image_pts.append(pt)
                court_pts.append(COURT_KEYPOINTS[i])

        if len(image_pts) < MIN_KEYPOINTS_FOR_HOMOGRAPHY:
            return None, None

        try:
            homography = Homography(image_pts, court_pts)
        except ValueError:
            return None, None

        player_positions = {}
        for track_id, det in player_tracks_frame.items():
            foot = get_foot_position(det["bbox"])
            player_positions[track_id] = homography.transform_point(foot)

        ball_position = None
        ball_det = ball_tracks_frame.get(1)
        if ball_det is not None:
            foot = get_foot_position(ball_det["bbox"])
            ball_position = homography.transform_point(foot)

        return player_positions, ball_position

    def transform_all_frames(self, all_keypoints, player_tracks, ball_tracks):
        court_positions = []
        for i in range(len(all_keypoints)):
            players, ball = self.transform_frame(
                all_keypoints[i], player_tracks[i], ball_tracks[i]
            )
            court_positions.append({"players": players or {}, "ball": ball})
        return court_positions
