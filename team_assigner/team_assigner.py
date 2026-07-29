"""
TeamAssigner: clusters players into two teams by jersey color, with no
hardcoded team colors.

Approach:
  1. Crop each player's bbox from the frame, take the top half (torso/
     jersey, avoiding shorts/shoes which are noisier), and further crop to
     the central region to avoid background bleeding in at the edges.
  2. Run a 2-cluster K-Means over every player's average jersey color,
     once, on a handful of early frames -- this gives two stable "team
     color" centroids for the whole clip.
  3. For every subsequent frame, assign each player to whichever centroid
     their jersey color is closest to.
"""

import numpy as np
from sklearn.cluster import KMeans


class TeamAssigner:
    def __init__(self):
        self.team_colors = {}          # {1: [r,g,b], 2: [r,g,b]}
        self.player_team_cache = {}    # {track_id: team_id} -- smooths flicker
        self.kmeans = None

    @staticmethod
    def _get_jersey_crop(frame, bbox):
        x1, y1, x2, y2 = [int(v) for v in bbox]
        top_half = frame[y1: y1 + max(1, (y2 - y1) // 2), x1:x2]
        h, w = top_half.shape[:2]
        if h == 0 or w == 0:
            return None
        # trim 20% off each side to reduce background contamination
        return top_half[:, int(w * 0.2): int(w * 0.8)]

    def _average_color(self, frame, bbox):
        crop = self._get_jersey_crop(frame, bbox)
        if crop is None or crop.size == 0:
            return None
        pixels = crop.reshape(-1, 3).astype(np.float32)
        # k=2 within the crop to separate jersey color from skin/background,
        # then take the more common cluster as "the jersey"
        if len(pixels) < 2:
            return pixels.mean(axis=0)
        local_km = KMeans(n_clusters=2, n_init=3, random_state=0).fit(pixels)
        counts = np.bincount(local_km.labels_)
        return local_km.cluster_centers_[np.argmax(counts)]

    def fit(self, frame, player_detections):
        """Call once on an early frame with several players visible to
        establish the two team-color centroids."""
        colors = []
        for det in player_detections.values():
            color = self._average_color(frame, det["bbox"])
            if color is not None:
                colors.append(color)

        if len(colors) < 2:
            return  # not enough players visible yet, try again next frame

        self.kmeans = KMeans(n_clusters=2, n_init=10, random_state=0)
        self.kmeans.fit(colors)
        self.team_colors = {
            1: self.kmeans.cluster_centers_[0],
            2: self.kmeans.cluster_centers_[1],
        }

    def get_player_team(self, frame, bbox, track_id):
        if track_id in self.player_team_cache:
            return self.player_team_cache[track_id]

        if self.kmeans is None:
            return 1  # not fitted yet -- shouldn't normally happen

        color = self._average_color(frame, bbox)
        if color is None:
            return 1

        color_input = color.reshape(1, -1).astype(self.kmeans.cluster_centers_.dtype)
        team_id = int(self.kmeans.predict(color_input)[0]) + 1
        self.player_team_cache[track_id] = team_id
        return team_id
