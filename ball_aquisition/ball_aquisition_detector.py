"""
BallAcquisitionDetector: decides which player (if any) has the ball each
frame.

Logic: find the player whose bbox center is closest to the ball center.
If that distance is under BALL_POSSESSION_MAX_DISTANCE_PX, they're the
candidate holder. To avoid flicker (a defender's hand brushing the ball
for one frame shouldn't count as a steal), possession only changes hands
after BALL_POSSESSION_MIN_FRAMES consecutive frames pointing to the new
player.
"""

from configs.configs import BALL_POSSESSION_MAX_DISTANCE_PX, BALL_POSSESSION_MIN_FRAMES
from utils.bbox_utils import get_center, euclidean_distance


class BallAcquisitionDetector:
    def __init__(self):
        self.current_holder = None
        self.candidate_holder = None
        self.candidate_streak = 0

    def get_ball_holder(self, player_tracks_frame, ball_tracks_frame):
        ball_det = ball_tracks_frame.get(1)
        if ball_det is None or not player_tracks_frame:
            self.candidate_streak = 0
            return self.current_holder

        ball_center = get_center(ball_det["bbox"])

        closest_id, closest_dist = None, float("inf")
        for track_id, det in player_tracks_frame.items():
            dist = euclidean_distance(get_center(det["bbox"]), ball_center)
            if dist < closest_dist:
                closest_dist = dist
                closest_id = track_id

        if closest_id is None or closest_dist > BALL_POSSESSION_MAX_DISTANCE_PX:
            self.candidate_streak = 0
            return self.current_holder

        if closest_id == self.candidate_holder:
            self.candidate_streak += 1
        else:
            self.candidate_holder = closest_id
            self.candidate_streak = 1

        if self.candidate_streak >= BALL_POSSESSION_MIN_FRAMES:
            self.current_holder = self.candidate_holder

        return self.current_holder

    def detect_frames(self, player_tracks, ball_tracks):
        holders = []
        for frame_players, frame_ball in zip(player_tracks, ball_tracks):
            holders.append(self.get_ball_holder(frame_players, frame_ball))
        return holders
