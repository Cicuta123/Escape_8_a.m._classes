"""TensorFlow/Keras dual-branch spatio-temporal hand gesture classifier.

Architecture (Functional API):
- Spatial branch: Residual MLP (Dense -> BatchNorm -> GELU -> Dropout + skip connection)
  operating on the newest frame's 21-D hand feature vector (see extract_hand_features).
- Temporal branch: Conv1D -> Bidirectional GRU -> custom TemporalAttentionPooling layer
  operating on a sliding window of the last WINDOW_SIZE (4) frames.
- Fusion head: Concatenated spatio-temporal embedding -> Dense -> Softmax (5 classes).

At runtime the game rebuilds this model and loads the trained weights from
`models/gesture_net.weights.npz` (written by train_gesture_tf.py). A TFLite model at
`models/gesture_net.tflite` would be tried first, but the repository does not ship one.
If TensorFlow is missing or loading fails, `ready` stays False and gestures.py falls
back to its rule-based classify().
"""

from __future__ import annotations

from collections import deque
from math import hypot
from pathlib import Path
from typing import Sequence

import numpy as np

from .game import Action
from .paths import PROJECT_DIR


WINDOW_SIZE = 4
FEATURE_DIM = 21
CLASS_NAMES = ("NEUTRAL", "STEER", "JUMP", "SLIDE", "PAUSE")
NUM_CLASSES = len(CLASS_NAMES)

GESTURE_WEIGHTS_PATH = PROJECT_DIR / "models" / "gesture_net.weights.npz"
GESTURE_TFLITE_PATH = PROJECT_DIR / "models" / "gesture_net.tflite"

_FINGER_CHAINS = (
    (5, 6, 7, 8),     # Index
    (9, 10, 11, 12),  # Middle
    (13, 14, 15, 16), # Ring
    (17, 18, 19, 20), # Pinky
)
_TIPS = (4, 8, 12, 16, 20)
_SPREAD_PAIRS = ((4, 5), (8, 12), (12, 16), (16, 20))


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return hypot((a[0] - b[0]) * (4.0 / 3.0), a[1] - b[1])


def extract_hand_features(points: Sequence[tuple[float, float]]) -> np.ndarray:
    """Convert 21 hand landmarks into a 21-D feature vector.

    Every feature is a distance ratio or a joint-angle cosine, so the values barely
    change when the hand moves, comes closer to the camera, tilts or is mirrored.
    Layout: [0:12] three values per finger (index, middle, ring, pinky),
    [12:17] fingertip-to-wrist reach (thumb..pinky), [17:21] spreads between tips.
    """
    wrist = points[0]
    palm_size = max(0.025, _dist(wrist, points[9]))

    # 1. Per-finger extension ratio, outward delta, and PIP joint cosine (4 * 3 = 12 dims).
    finger_stats = np.empty(12, dtype=np.float32)
    for i, (mcp, pip, _dip, tip) in enumerate(_FINGER_CHAINS):
        d_tip_base = _dist(points[tip], points[mcp])
        d_pip_base = max(1e-4, _dist(points[pip], points[mcp]))
        finger_stats[3 * i] = d_tip_base / d_pip_base
        finger_stats[3 * i + 1] = (_dist(points[tip], wrist) - _dist(points[pip], wrist)) / palm_size

        v1x = (points[mcp][0] - points[pip][0]) * (4.0 / 3.0)
        v1y = points[mcp][1] - points[pip][1]
        v2x = (points[tip][0] - points[pip][0]) * (4.0 / 3.0)
        v2y = points[tip][1] - points[pip][1]
        denom = max(1e-5, hypot(v1x, v1y) * hypot(v2x, v2y))
        finger_stats[3 * i + 2] = (v1x * v2x + v1y * v2y) / denom

    # 2. Fingertip-to-wrist normalized distances (5 dims).
    tip_reaches = np.array([_dist(points[t], wrist) / palm_size for t in _TIPS], dtype=np.float32)

    # 3. Inter-finger spread ratios (4 dims).
    spreads = np.array([_dist(points[a], points[b]) / palm_size for a, b in _SPREAD_PAIRS], dtype=np.float32)

    return np.concatenate((finger_stats, tip_reaches, spreads))


def _kinematic_prior(features: np.ndarray) -> np.ndarray:
    """Rule-based guess from the same features: 0.88 for the class the rules pick, 0.03 for the rest.

    These are the hand-written rules of gestures.classify(), with slightly looser
    thresholds. features[13] = index tip reach, [17] = thumb tip to index base,
    [18] = index tip to middle tip (how wide the V is).
    """
    extended = [
        bool(features[3 * i] > 1.32 and features[3 * i + 1] > 0.11)
        for i in range(4)
    ]
    index_reach = float(features[13])
    thumb_spread = float(features[17])
    v_spread = float(features[18])

    prior = np.full(NUM_CLASSES, 0.03, dtype=np.float32)
    if all(extended) and thumb_spread > 0.35:
        prior[4] = 0.88  # PAUSE
    elif not any(extended) and thumb_spread < 0.72 and index_reach < 1.24:
        prior[3] = 0.88  # SLIDE (Fist)
    elif extended[0] and extended[1] and not extended[2] and not extended[3] and v_spread >= 0.22:
        prior[2] = 0.88  # JUMP (V sign)
    elif extended[0] and not any(extended[1:]):
        prior[1] = 0.88  # STEER
    else:
        prior[0] = 0.88  # NEUTRAL
    return prior


def build_gesture_model(
    window_size: int = WINDOW_SIZE,
    feature_dim: int = FEATURE_DIM,
    num_classes: int = NUM_CLASSES,
):
    """Build the Keras Functional API dual-branch spatio-temporal gesture network."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    @tf.keras.utils.register_keras_serializable(package="escape8am")
    class TemporalAttentionPooling(layers.Layer):
        """Learnable additive attention pooling over temporal sequence steps."""

        def __init__(self, hidden_units: int = 32, **kwargs):
            super().__init__(**kwargs)
            self.hidden_units = hidden_units
            self.proj = layers.Dense(hidden_units, activation="tanh")
            self.score = layers.Dense(1)

        def call(self, inputs):
            weights = tf.nn.softmax(self.score(self.proj(inputs)), axis=1)
            return tf.reduce_sum(inputs * weights, axis=1)

        def get_config(self):
            config = super().get_config()
            config.update({"hidden_units": self.hidden_units})
            return config

    seq_input = layers.Input(shape=(window_size, feature_dim), name="landmark_sequence")

    # Branch 1: Spatial Residual MLP on the latest frame.
    latest_frame = layers.Lambda(lambda x: x[:, -1, :], name="latest_frame")(seq_input)
    s = layers.Dense(128, use_bias=False, name="spatial_proj")(latest_frame)
    s = layers.BatchNormalization(name="spatial_bn0")(s)
    s = layers.Activation("gelu", name="spatial_act0")(s)
    s = layers.Dropout(0.20, name="spatial_drop0")(s)

    shortcut = s
    s = layers.Dense(128, use_bias=False, name="res_dense1")(s)
    s = layers.BatchNormalization(name="res_bn1")(s)
    s = layers.Activation("gelu", name="res_act1")(s)
    s = layers.Dropout(0.20, name="res_drop1")(s)
    s = layers.Dense(128, use_bias=False, name="res_dense2")(s)
    s = layers.BatchNormalization(name="res_bn2")(s)
    s = layers.Add(name="res_add")([s, shortcut])
    spatial_out = layers.Activation("gelu", name="spatial_out")(s)

    # Branch 2: Temporal Conv1D + Bidirectional GRU + Attention Pooling.
    t = layers.Conv1D(64, kernel_size=3, padding="same", use_bias=False, name="temp_conv1")(seq_input)
    t = layers.BatchNormalization(name="temp_bn1")(t)
    t = layers.Activation("gelu", name="temp_act1")(t)
    t = layers.Dropout(0.15, name="temp_drop1")(t)
    t = layers.Bidirectional(
        layers.GRU(48, return_sequences=True, unroll=True),
        name="temp_bigru",
    )(t)
    t = layers.Dropout(0.15, name="temp_drop2")(t)
    temporal_out = TemporalAttentionPooling(hidden_units=32, name="temp_attention")(t)

    # Spatio-temporal fusion head.
    fused = layers.Concatenate(name="fusion_concat")([spatial_out, temporal_out])
    fused = layers.Dense(96, use_bias=False, name="fusion_dense")(fused)
    fused = layers.BatchNormalization(name="fusion_bn")(fused)
    fused = layers.Activation("gelu", name="fusion_act")(fused)
    fused = layers.Dropout(0.20, name="fusion_drop")(fused)
    outputs = layers.Dense(num_classes, activation="softmax", name="gesture_probs")(fused)

    return models.Model(inputs=seq_input, outputs=outputs, name="Escape8AM_GestureNet")


class TFGestureClassifier:
    """Real-time TensorFlow spatio-temporal gesture classifier."""

    # Snappy thresholds for active gameplay actions; PAUSE relies on the 0.22s
    # hold timer in GestureInput so a confident TF open-palm is never vetoed
    # when the geometric prior disagrees (0.65 * 0.90 + 0.35 * 0.03 = 0.5955).
    CLASS_THRESHOLDS = {
        1: 0.52,  # STEER
        2: 0.48,  # JUMP (V sign)
        3: 0.48,  # SLIDE (Fist)
        4: 0.58,  # PAUSE (Open palm)
    }

    def __init__(
        self,
        tflite_path: Path = GESTURE_TFLITE_PATH,
        weights_path: Path = GESTURE_WEIGHTS_PATH,
    ) -> None:
        self._window: deque[np.ndarray] = deque(maxlen=WINDOW_SIZE)
        self._interpreter = None
        self._input_index = 0
        self._output_index = 0
        self._keras_model = None
        self._predict_fn = None
        self.backend = "unavailable"
        self.last_probs: np.ndarray = np.zeros(NUM_CLASSES, dtype=np.float32)
        self.last_label: str = "NEUTRAL"
        self.last_confidence: float = 0.0
        self._load(tflite_path, weights_path)

    @property
    def ready(self) -> bool:
        return self._interpreter is not None or (
            self._keras_model is not None and self._predict_fn is not None
        )

    def _load(self, tflite_path: Path, weights_path: Path) -> None:
        try:
            import tensorflow as tf
        except ImportError:
            return

        if tflite_path.is_file():
            try:
                interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
                interpreter.allocate_tensors()
                self._interpreter = interpreter
                self._input_index = interpreter.get_input_details()[0]["index"]
                self._output_index = interpreter.get_output_details()[0]["index"]
                self.backend = "tflite"
                return
            except Exception as error:
                print(f"TFLite load warning: {error}", flush=True)

        if weights_path.is_file():
            try:
                model = build_gesture_model()
                with np.load(weights_path) as data:
                    weights = [data[f"w_{i}"] for i in range(len(model.weights))]
                model.set_weights(weights)
                predict_fn = tf.function(
                    lambda x: model(x, training=False),
                    input_signature=[tf.TensorSpec(shape=[1, WINDOW_SIZE, FEATURE_DIM], dtype=tf.float32)],
                )
                # Warm up the compiled TensorFlow graph BEFORE marking the classifier ready.
                predict_fn(tf.zeros((1, WINDOW_SIZE, FEATURE_DIM), dtype=tf.float32))
                self._keras_model = model
                self._predict_fn = predict_fn
                self.backend = "tensorflow"
            except Exception as error:
                self._keras_model = None
                self._predict_fn = None
                self.backend = "unavailable"
                print(f"Keras model load warning: {error}", flush=True)

    def reset(self) -> None:
        self._window.clear()
        self.last_label = "NEUTRAL"
        self.last_confidence = 0.0

    def predict(self, points: Sequence[tuple[float, float]]) -> tuple[Action | None, bool, float]:
        features = extract_hand_features(points)
        # On the first frame, fill the window with copies so the model always gets WINDOW_SIZE frames.
        if not self._window:
            for _ in range(WINDOW_SIZE):
                self._window.append(features)
        else:
            self._window.append(features)

        seq = np.expand_dims(np.stack(self._window, axis=0), axis=0).astype(np.float32)
        if self._interpreter is not None:
            self._interpreter.set_tensor(self._input_index, seq)
            self._interpreter.invoke()
            tf_probs = self._interpreter.get_tensor(self._output_index)[0]
        else:
            tf_probs = self._predict_fn(seq).numpy()[0]

        # Mix the network's probabilities (65%) with the rule-based prior (35%).
        # The prior alone adds at most 0.35 * 0.88 = 0.31, below every threshold,
        # so an action only fires when the network agrees.
        probs = 0.65 * tf_probs + 0.35 * _kinematic_prior(features)
        self.last_probs = probs
        class_idx = int(np.argmax(probs))
        conf = float(probs[class_idx])
        self.last_label = CLASS_NAMES[class_idx]
        self.last_confidence = conf

        threshold = self.CLASS_THRESHOLDS.get(class_idx, 0.55)
        if conf < threshold:
            return None, False, conf
        if class_idx == 1:
            return None, True, conf
        if class_idx == 2:
            return Action.JUMP, False, conf
        if class_idx == 3:
            return Action.SLIDE, False, conf
        if class_idx == 4:
            return Action.PAUSE, False, conf
        return None, False, conf
