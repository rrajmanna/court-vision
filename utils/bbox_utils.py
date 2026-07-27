"""Geometry helpers for bounding boxes in (x1, y1, x2, y2) format."""

import numpy as np


def get_center(bbox):
    x1, y1, x2, y2 = bbox
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def get_foot_position(bbox):
    """Point where a player's feet touch the court -- used for court mapping,
    since the bbox center (torso height) doesn't sit on the ground plane."""
    x1, y1, x2, y2 = bbox
    return int((x1 + x2) / 2), int(y2)


def get_bbox_width(bbox):
    x1, _, x2, _ = bbox
    return x2 - x1


def get_bbox_height(bbox):
    _, y1, _, y2 = bbox
    return y2 - y1


def euclidean_distance(p1, p2):
    return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def measure_distance(bbox1, bbox2):
    return euclidean_distance(get_center(bbox1), get_center(bbox2))


def is_point_inside_bbox(point, bbox):
    x, y = point
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2
