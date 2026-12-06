"""Translate hand landmarks into continuous steering and one-shot actions."""

from dataclasses import dataclass, field
from math import exp, hypot

from .game import Action, PLAYER_LEFT, PLAYER_RIGHT
from .tf_gesture import TFGestureClassifier


FINGER_JOINTS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
START_HOLD_SECONDS = 0.9
HOLD_SECONDS = {Action.JUMP: 0.0, Action.SLIDE: 0.0, Action.PAUSE: 0.22}
NEUTRAL_RELEASE = 0.065
MAX_FRAME_GAP = 0.18


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    # The tracker supplies coordinates normalized by image width and height.
    return hypot((a[0] - b[0]) * (4 / 3), a[1] - b[1])


def classify(points: list[tuple[float, float]]) -> tuple[Action | None, bool]:
    wrist = points[0]
    palm_size = max(0.025, distance(wrist, points[9]))
    extended = []
    for base, joint, tip in FINGER_JOINTS:
        straight = distance(points[tip], points[base]) > 1.35 * distance(points[joint], points[base])
        outward = distance(points[tip], wrist) > distance(points[joint], wrist) + 0.13 * palm_size
        extended.append(straight and outward)

    index_reach = distance(points[8], wrist) / palm_size
    thumb_spread = distance(points[4], points[5]) / palm_size
    thumb_tucked = thumb_spread < 0.63
    if all(extended) and thumb_spread > 0.35:
        return Action.PAUSE, False
    if not any(extended) and thumb_tucked and index_reach < 1.17:
        return Action.SLIDE, False
    index_and_middle = extended[:2] == [True, True] and not any(extended[2:])
    if index_and_middle and distance(points[8], points[12]) >= 0.26 * palm_size:
        return Action.JUMP, False
    # An in-between pose holds the current target.
    steering = extended[0] and not any(extended[1:])
    return None, steering


@dataclass
class GestureInput:
    left: float = 0.31
    right: float = 0.69
    candidate: Action | None = None
    candidate_since: float = 0.0
    latched: Action | None = None
    neutral_since: float | None = None
    steering: bool = False
    target: float | None = None
    last_seen: float = 0.0
    confidence: float = 0.0
    classifier: TFGestureClassifier = field(default_factory=TFGestureClassifier, repr=False)

    def feed(self, points: list[tuple[float, float]], now: float) -> Action | None:
        self.steering = False
        if len(points) != 21:
            self.candidate = None
            if now - self.last_seen > 0.35:
                self.latched = None
                self.neutral_since = None
                self.classifier.reset()
            return None

        gap = now - self.last_seen
        if gap > MAX_FRAME_GAP:
            self.candidate = None
            self.neutral_since = None
            self.classifier.reset()
        self.last_seen = now
        if self.classifier.ready:
            action, self.steering, self.confidence = self.classifier.predict(points)
        else:
            action, self.steering = classify(points)
            self.confidence = 1.0 if (action is not None or self.steering) else 0.0
        if self.steering:
            fraction = max(0.0, min(1.0, (points[8][0] - self.left) / (self.right - self.left)))
            position = PLAYER_LEFT + (PLAYER_RIGHT - PLAYER_LEFT) * fraction
            if self.target is None or gap > MAX_FRAME_GAP:
                self.target = position
            else:
                delta = position - self.target
                if abs(delta) > 1.5:
                    # Small changes are usually jitter. Intentional moves track quickly.
                    smoothing = 0.032 if abs(delta) < 22 else 0.009
                    self.target += delta * (1 - exp(-max(gap, 0.001) / smoothing))

        if action is None:
            self.candidate = None
            if self.neutral_since is None:
                self.neutral_since = now
            if now - self.neutral_since >= NEUTRAL_RELEASE:
                self.latched = None
            return None

        self.neutral_since = None
        if action is not self.candidate:
            self.candidate = action
            self.candidate_since = now
        if action is not self.latched and now - self.candidate_since >= HOLD_SECONDS[action]:
            self.latched = action
            return action
        return None
