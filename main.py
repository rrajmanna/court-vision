"""
Court Vision -- basketball broadcast video analysis pipeline.

Usage:
    python main.py path/to/input_video.mp4 --output_video output_videos/out.mp4
    python main.py path/to/input_video.mp4 --no_stubs   # force fresh inference
"""

import argparse
import os

from configs.configs import (
    PLAYER_DETECTOR_PATH, BALL_DETECTOR_PATH, COURT_KEYPOINT_DETECTOR_PATH,
    DEFAULT_STUB_DIR, DEFAULT_OUTPUT_DIR,
)
from utils.video_utils import read_video, save_video
from trackers.player_tracker import PlayerTracker
from trackers.ball_tracker import BallTracker
from team_assigner.team_assigner import TeamAssigner
from court_keypoint_detector.court_keypoint_detector import CourtKeypointDetector
from tactical_view_converter.tactical_view_converter import TacticalViewConverter
from ball_aquisition.ball_aquisition_detector import BallAcquisitionDetector
from pass_and_interception_detector.pass_and_interception_detector import PassAndInterceptionDetector
from speed_and_distance_calculator.speed_and_distance_calculator import SpeedAndDistanceCalculator

from drawers.player_tracks_drawer import PlayerTracksDrawer
from drawers.ball_tracks_drawer import BallTracksDrawer
from drawers.team_ball_control_drawer import TeamBallControlDrawer
from drawers.pass_and_interceptions_drawer import PassAndInterceptionsDrawer
from drawers.speed_and_distance_drawer import SpeedAndDistanceDrawer
from drawers.tactical_view_drawer import TacticalViewDrawer
from drawers.frame_number_drawer import FrameNumberDrawer


def parse_args():
    parser = argparse.ArgumentParser(description="Court Vision basketball analysis pipeline")
    parser.add_argument("input_video", help="Path to the input broadcast clip")
    parser.add_argument("--output_video", default=os.path.join(DEFAULT_OUTPUT_DIR, "output.mp4"))
    parser.add_argument("--stub_path", default=DEFAULT_STUB_DIR)
    parser.add_argument("--no_stubs", action="store_true", help="Force fresh inference, ignore cached stubs")
    parser.add_argument("--show_keypoints", action="store_true", help="Debug overlay: draw raw court keypoints")
    return parser.parse_args()


def main():
    args = parse_args()
    use_stubs = not args.no_stubs
    stub = lambda name: os.path.join(args.stub_path, name)  # noqa: E731

    print("Reading video...")
    frames, fps = read_video(args.input_video)
    print(f"{len(frames)} frames @ {fps:.1f} fps")

    print("Tracking players...")
    player_tracker = PlayerTracker(PLAYER_DETECTOR_PATH)
    player_tracks = player_tracker.get_object_tracks(
        frames, read_from_stub=use_stubs, stub_path=stub("player_tracks.pkl")
    )

    print("Tracking ball...")
    ball_tracker = BallTracker(BALL_DETECTOR_PATH)
    ball_tracks = ball_tracker.get_object_tracks(
        frames, read_from_stub=use_stubs, stub_path=stub("ball_tracks.pkl")
    )

    print("Detecting court keypoints...")
    keypoint_detector = CourtKeypointDetector(COURT_KEYPOINT_DETECTOR_PATH)
    all_keypoints = keypoint_detector.get_court_keypoints(
        frames, read_from_stub=use_stubs, stub_path=stub("court_keypoints.pkl")
    )

    print("Assigning teams...")
    team_assigner = TeamAssigner()
    player_teams = []
    for i, frame in enumerate(frames):
        players_only = {tid: d for tid, d in player_tracks[i].items() if d["class_name"] == "Player"}
        if team_assigner.kmeans is None:
            team_assigner.fit(frame, players_only)
        frame_teams = {tid: team_assigner.get_player_team(frame, d["bbox"], tid) for tid, d in players_only.items()}
        player_teams.append(frame_teams)

    print("Mapping to tactical (top-down) view...")
    converter = TacticalViewConverter()
    court_positions = converter.transform_all_frames(all_keypoints, player_tracks, ball_tracks)

    print("Detecting ball possession...")
    acquisition_detector = BallAcquisitionDetector()
    ball_holder_per_frame = acquisition_detector.detect_frames(player_tracks, ball_tracks)

    print("Detecting passes and interceptions...")
    pass_detector = PassAndInterceptionDetector()
    events, team_ball_control = pass_detector.detect(ball_holder_per_frame, player_teams)
    summary = pass_detector.summarize(events, team_ball_control)
    print("Summary:", summary)

    print("Calculating speed and distance...")
    speed_calc = SpeedAndDistanceCalculator(fps=fps)
    speed_distance_data = speed_calc.calculate(court_positions)

    print("Drawing overlays...")
    output_frames = frames
    output_frames = PlayerTracksDrawer().draw(output_frames, player_tracks, player_teams, ball_holder_per_frame)
    output_frames = BallTracksDrawer().draw(output_frames, ball_tracks)
    output_frames = TeamBallControlDrawer().draw(output_frames, team_ball_control)
    output_frames = PassAndInterceptionsDrawer().draw(output_frames, events)
    output_frames = SpeedAndDistanceDrawer().draw(output_frames, player_tracks, speed_distance_data)
    output_frames = TacticalViewDrawer().draw(output_frames, court_positions, player_teams)
    output_frames = FrameNumberDrawer().draw(output_frames)

    if args.show_keypoints:
        from drawers.court_key_points_drawer import CourtKeyPointsDrawer
        output_frames = CourtKeyPointsDrawer().draw(output_frames, all_keypoints)

    os.makedirs(os.path.dirname(args.output_video), exist_ok=True)
    save_video(output_frames, args.output_video, fps=fps)
    print(f"Saved: {args.output_video}")


if __name__ == "__main__":
    main()
