"""
PassAndInterceptionDetector: turns a per-frame sequence of ball holders
(track IDs) plus team assignments into discrete pass/interception events.

A "pass" is a possession change between two players on the same team.
An "interception" is a possession change between players on different
teams. Frames where nobody holds the ball (loose ball, rebound scramble)
don't count as a change -- we only compare the last two *known* holders.
"""


class PassAndInterceptionDetector:
    def detect(self, ball_holder_per_frame, player_team_per_frame):
        """
        ball_holder_per_frame: [track_id_or_None, ...]
        player_team_per_frame: [{track_id: team_id}, ...]  (same length)

        Returns: events, team_ball_control
          events: list of dicts {"frame": i, "type": "pass"|"interception",
                                  "from": track_id, "to": track_id,
                                  "team_from": t, "team_to": t}
          team_ball_control: [team_id_or_None, ...] -- which team controls
                              the ball each frame (for possession %)
        """
        events = []
        team_ball_control = []
        last_holder = None
        last_team = None

        for i, holder in enumerate(ball_holder_per_frame):
            team = player_team_per_frame[i].get(holder) if holder is not None else None
            team_ball_control.append(team)

            if holder is not None and last_holder is not None and holder != last_holder:
                event_type = "pass" if team == last_team else "interception"
                events.append({
                    "frame": i,
                    "type": event_type,
                    "from": last_holder,
                    "to": holder,
                    "team_from": last_team,
                    "team_to": team,
                })

            if holder is not None:
                last_holder = holder
                last_team = team

        return events, team_ball_control

    @staticmethod
    def summarize(events, team_ball_control):
        passes = sum(1 for e in events if e["type"] == "pass")
        interceptions = sum(1 for e in events if e["type"] == "interception")
        total = len([t for t in team_ball_control if t is not None])
        possession_pct = {}
        for team in set(t for t in team_ball_control if t is not None):
            possession_pct[team] = round(
                100 * sum(1 for t in team_ball_control if t == team) / total, 1
            ) if total else 0.0
        return {
            "passes": passes,
            "interceptions": interceptions,
            "possession_pct": possession_pct,
        }
