"""Video I/O helpers built on OpenCV."""

import cv2


def read_video(video_path):
    """Reads an entire video into a list of frames (BGR numpy arrays) and
    returns (frames, fps). Fine for short clips; for long footage, switch
    main.py to a streaming frame-by-frame loop instead of loading it all."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def save_video(frames, output_path, fps=30.0):
    if not frames:
        raise ValueError("No frames to save.")
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()
