"""
Stub caching: pickle intermediate results (detections, tracks, keypoints)
to disk so you're not re-running YOLO inference every time you tweak a
drawer or an analytics module. This is the single biggest iteration-speed
win in the whole project -- inference is slow, drawing code is fast, so
don't pay the slow cost twice.
"""

import os
import pickle


def read_stub(read_from_stub, stub_path):
    if read_from_stub and stub_path is not None and os.path.exists(stub_path):
        with open(stub_path, "rb") as f:
            return pickle.load(f)
    return None


def save_stub(stub_path, data):
    if stub_path is None:
        return
    os.makedirs(os.path.dirname(stub_path), exist_ok=True)
    with open(stub_path, "wb") as f:
        pickle.dump(data, f)
