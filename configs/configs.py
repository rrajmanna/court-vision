"""
Central configuration: model paths, thresholds, and court geometry.

Court geometry uses meters, origin at the bottom-left corner of the full
court as seen from a standard broadcast top-down (tactical) view.
NBA full court: 94ft x 50ft = 28.65m x 15.24m (FIBA is slightly smaller,
28.0m x 15.0m -- swap COURT_LENGTH/COURT_WIDTH below if you trained on
FIBA markings instead).
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR = os.path.join(ROOT_DIR, "models")
PLAYER_DETECTOR_PATH = os.path.join(MODELS_DIR, "player_detector.pt")
BALL_DETECTOR_PATH = os.path.join(MODELS_DIR, "ball_detector.pt")
COURT_KEYPOINT_DETECTOR_PATH = os.path.join(MODELS_DIR, "court_keypoint_detector.pt")

DEFAULT_STUB_DIR = os.path.join(ROOT_DIR, "stubs")
DEFAULT_OUTPUT_DIR = os.path.join(ROOT_DIR, "output_videos")

# ---------------------------------------------------------------------------
# Detection / tracking
# ---------------------------------------------------------------------------
PLAYER_DETECTION_CONF = 0.35
BALL_DETECTION_CONF = 0.25
TRACKER_CFG = "bytetrack.yaml"  # ships with ultralytics

# Class names as annotated in the Roboflow player/ball dataset
# (basketball-players-fy4c2-vfsuv): Ball, Player, Clock, Hoop, Overlay, Ref, Scoreboard
PLAYER_CLASS_NAMES = {"Player", "Ref"}
BALL_CLASS_NAMES = {"Ball"}

# ---------------------------------------------------------------------------
# Ball possession / passes
# ---------------------------------------------------------------------------
BALL_POSSESSION_MAX_DISTANCE_PX = 60       # pixel distance in the raw frame
BALL_POSSESSION_MIN_FRAMES = 3             # frames required to confirm possession

# ---------------------------------------------------------------------------
# Court geometry (meters) -- NBA full court
# ---------------------------------------------------------------------------
COURT_LENGTH = 28.65
COURT_WIDTH = 15.24

# Reference keypoints in real-world court coordinates (meters), origin at
# bottom-left corner. INDEX ORDER MUST MATCH your trained keypoint model's
# output order -- this is the single most important thing to get right.
# The 12-point layout below is a common minimal set (four corners, halfway
# line ends, and the four free-throw/key corners on each end). If you train
# on a richer dataset (e.g. a 33-point layout), replace this list with the
# matching real-world coordinates in the same order as your annotations.
COURT_KEYPOINTS = [
    (0.0, 0.0),                                    # 0: bottom-left corner
    (0.0, COURT_WIDTH),                            # 1: top-left corner
    (COURT_LENGTH, 0.0),                            # 2: bottom-right corner
    (COURT_LENGTH, COURT_WIDTH),                    # 3: top-right corner
    (COURT_LENGTH / 2, 0.0),                        # 4: halfway line, bottom
    (COURT_LENGTH / 2, COURT_WIDTH),                # 5: halfway line, top
    (5.79, (COURT_WIDTH - 4.9) / 2),                # 6: left key, bottom corner
    (5.79, (COURT_WIDTH - 4.9) / 2 + 4.9),          # 7: left key, top corner
    (COURT_LENGTH - 5.79, (COURT_WIDTH - 4.9) / 2),         # 8: right key, bottom corner
    (COURT_LENGTH - 5.79, (COURT_WIDTH - 4.9) / 2 + 4.9),   # 9: right key, top corner
    (5.79, COURT_WIDTH / 2),                        # 10: left free-throw circle center
    (COURT_LENGTH - 5.79, COURT_WIDTH / 2),         # 11: right free-throw circle center
]
MIN_KEYPOINTS_FOR_HOMOGRAPHY = 4

# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
TEAM_COLORS_BGR = {
    1: (255, 191, 0),
    2: (0, 90, 240),
}
BALL_COLOR_BGR = (0, 215, 255)
REF_COLOR_BGR = (200, 200, 200)
