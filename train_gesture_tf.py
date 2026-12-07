"""Train and export the TensorFlow/Keras dual-branch hand gesture classifier.

Usage:
    .venv-macos/bin/python train_gesture_tf.py      (macOS)
    .venv/Scripts/python.exe train_gesture_tf.py    (Windows)

All training data is synthetic: _make_hand_pose() draws hand shapes for each
gesture from hand-picked finger ranges. No real webcam recordings are used.

Outputs:
    models/gesture_net.weights.npz Compressed weights for the in-game Keras model
    reports/training_curves.png     Train/Validation Loss & Accuracy curves
    reports/confusion_matrix.png    Held-out Test Set confusion matrix
"""

from __future__ import annotations

import math
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from escape8am.paths import PROJECT_DIR
from escape8am.tf_gesture import (
    CLASS_NAMES,
    FEATURE_DIM,
    GESTURE_WEIGHTS_PATH,
    NUM_CLASSES,
    WINDOW_SIZE,
    build_gesture_model,
    extract_hand_features,
)


REPORTS_DIR = PROJECT_DIR / "reports"
SEED = 42


def _make_hand_pose(
    rng: np.random.Generator,
    finger_ext: tuple[float, float, float, float],
    thumb_spread: float,
    v_spread: float,
    tilt_rad: float,
    mirror: bool,
    scale: float,
    jitter: float,
) -> list[tuple[float, float]]:
    """Generate a kinematically plausible 21-landmark 2D hand pose in normalized coords."""
    # Base palm frame in palm-size units (wrist at origin, middle MCP at (0, -1)).
    pts = np.zeros((21, 2), dtype=np.float32)

    # MCP base anchors (index, middle, ring, pinky) in palm-normalized space.
    mcp_x = np.array([-0.34, -0.02, 0.28, 0.54], dtype=np.float32) + rng.normal(0, 0.025, 4)
    mcp_y = np.array([-0.94, -1.00, -0.94, -0.82], dtype=np.float32) + rng.normal(0, 0.025, 4)
    base_splay = np.array([-0.20, -0.02, 0.14, 0.30], dtype=np.float32)
    # Apply extra V-spread between index and middle fingers when requested.
    base_splay[0] -= v_spread * 0.55
    base_splay[1] += v_spread * 0.45

    seg_lens = (
        (0.38, 0.26, 0.22),  # Index
        (0.42, 0.28, 0.24),  # Middle
        (0.39, 0.26, 0.22),  # Ring
        (0.31, 0.21, 0.18),  # Pinky
    )

    for f_idx, (mcp, pip, dip, tip) in enumerate(((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))):
        pts[mcp] = (mcp_x[f_idx], mcp_y[f_idx])
        ext = float(np.clip(finger_ext[f_idx], 0.0, 1.0))
        l1, l2, l3 = (length * rng.uniform(0.92, 1.08) for length in seg_lens[f_idx])
        ang = base_splay[f_idx] + rng.normal(0, 0.05)

        if ext > 0.55:
            # Extended finger pointing upward/outward with gentle natural curve.
            stretch = 0.72 + 0.32 * ext
            dx, dy = math.sin(ang), -math.cos(ang)
            pts[pip] = pts[mcp] + np.array([dx * l1 * stretch, dy * l1 * stretch])
            pts[dip] = pts[pip] + np.array([dx * l2 * stretch, dy * l2 * stretch])
            pts[tip] = pts[dip] + np.array([dx * l3 * stretch, dy * l3 * stretch])
        else:
            # Curled/folded finger toward the palm (including camera-facing Z-axis foreshortening).
            curl = 1.0 - ext
            foreshorten = rng.uniform(-0.18, 0.28)
            pts[pip] = pts[mcp] + np.array([math.sin(ang) * l1 * 0.42, -l1 * (0.36 - 0.28 * curl) + foreshorten * 0.15])
            pts[dip] = pts[pip] + np.array([-math.sin(ang) * 0.08, l2 * (0.35 + 0.45 * curl) + foreshorten * 0.25])
            pts[tip] = pts[dip] + np.array([-math.sin(ang) * 0.06, l3 * (0.35 + 0.48 * curl) + foreshorten * 0.20])

    # Thumb chain (1: CMC, 2: MCP, 3: IP, 4: TIP).
    pts[1] = (-0.28 + rng.normal(0, 0.02), -0.26 + rng.normal(0, 0.02))
    pts[2] = (-0.48 + rng.normal(0, 0.02), -0.52 + rng.normal(0, 0.02))
    if thumb_spread > 0.65:
        pts[3] = pts[2] + np.array([-0.26 * thumb_spread, -0.22])
        pts[4] = pts[3] + np.array([-0.24 * thumb_spread, -0.18])
    else:
        # Tucked thumb across index/middle palm area.
        pts[3] = pts[2] + np.array([0.16 * (1.0 - thumb_spread), -0.24])
        pts[4] = pts[3] + np.array([0.24 * (1.0 - thumb_spread), -0.05])

    # Mirror for left/right hand symmetry, rotate, scale, translate into [0, 1] image space.
    if mirror:
        pts[:, 0] *= -1.0
    c, s = math.cos(tilt_rad), math.sin(tilt_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    pts = pts @ rot.T
    pts *= scale
    pts[:, 0] /= (4.0 / 3.0)  # Convert back into 4:3 normalized image coordinates.
    pts[:, 0] += rng.uniform(0.28, 0.72)
    pts[:, 1] += rng.uniform(0.45, 0.80)
    pts += rng.normal(0.0, jitter, pts.shape).astype(np.float32)
    return [(float(x), float(y)) for x, y in pts]


def _sample_class_params(rng: np.random.Generator, cls: int) -> tuple[tuple[float, float, float, float], float, float]:
    if cls == 1:  # STEER: index extended, others curled
        return (
            (rng.uniform(0.82, 1.0), rng.uniform(0.0, 0.30), rng.uniform(0.0, 0.28), rng.uniform(0.0, 0.28)),
            rng.uniform(0.20, 0.72),
            0.0,
        )
    if cls == 2:  # JUMP: V sign (index + middle extended & spread; tolerant to real webcam poses)
        return (
            (rng.uniform(0.76, 1.0), rng.uniform(0.76, 1.0), rng.uniform(0.0, 0.36), rng.uniform(0.0, 0.36)),
            rng.uniform(0.15, 0.74),
            rng.uniform(0.17, 0.62),
        )
    if cls == 3:  # SLIDE: closed fist (tolerant to thumb tucked or resting beside index)
        return (
            (rng.uniform(0.0, 0.32), rng.uniform(0.0, 0.32), rng.uniform(0.0, 0.32), rng.uniform(0.0, 0.32)),
            rng.uniform(0.08, 0.78),
            0.0,
        )
    if cls == 4:  # PAUSE: open palm, all 4 fingers + thumb spread
        return (
            (rng.uniform(0.80, 1.0), rng.uniform(0.80, 1.0), rng.uniform(0.80, 1.0), rng.uniform(0.78, 1.0)),
            rng.uniform(0.72, 1.15),
            rng.uniform(0.06, 0.22),
        )
    # NEUTRAL: ambiguous / relaxed / three-finger / thumb-only / closed-V poses
    variant = int(rng.integers(0, 4))
    if variant == 0:  # Three fingers up
        return ((0.9, 0.9, 0.9, 0.15), rng.uniform(0.3, 0.8), rng.uniform(0.05, 0.2))
    if variant == 1:  # Relaxed half-curled hand
        return (tuple(rng.uniform(0.38, 0.56, 4)), rng.uniform(0.35, 0.75), 0.05)
    if variant == 2:  # Pinky / rock / thumb-up non-game pose
        return ((0.15, 0.15, 0.15, 0.92), rng.uniform(0.7, 1.0), 0.0)
    # Index + middle pressed tightly together (not a wide V)
    return ((0.9, 0.9, 0.12, 0.12), rng.uniform(0.2, 0.6), rng.uniform(-0.14, 0.02))


def generate_dataset(samples_per_class: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize labelled sequences of WINDOW_SIZE (4) frames, each a 21-D feature vector."""
    # Each sample is one generated hand pose per frame, run through the same
    # extract_hand_features() the game uses. In about 55% of samples the hand
    # starts in another gesture and switches partway, so the model learns transitions.
    rng = np.random.default_rng(SEED)
    total = samples_per_class * NUM_CLASSES
    X = np.empty((total, WINDOW_SIZE, FEATURE_DIM), dtype=np.float32)
    y = np.empty(total, dtype=np.int32)

    idx = 0
    for cls in range(NUM_CLASSES):
        for _ in range(samples_per_class):
            target_ext, target_thumb, target_v = _sample_class_params(rng, cls)
            if rng.random() < 0.55:
                prev_cls = 1 if (cls in (2, 3) and rng.random() < 0.65) else int(rng.integers(0, NUM_CLASSES))
                prev_ext, prev_thumb, prev_v = _sample_class_params(rng, prev_cls)
                switch_step = int(rng.integers(1, WINDOW_SIZE))
            else:
                prev_ext, prev_thumb, prev_v = target_ext, target_thumb, target_v
                switch_step = 0

            base_tilt = float(rng.uniform(-0.62, 0.62))
            tilt_vel = float(rng.uniform(-0.025, 0.025))
            mirror = bool(rng.integers(0, 2))
            scale = float(rng.uniform(0.10, 0.28))
            jitter = float(rng.uniform(0.002, 0.009))

            for t in range(WINDOW_SIZE):
                alpha = 1.0 if t >= switch_step else 0.0
                ext = tuple(prev_ext[k] * (1.0 - alpha) + target_ext[k] * alpha for k in range(4))
                thumb = prev_thumb * (1.0 - alpha) + target_thumb * alpha
                v_sp = prev_v * (1.0 - alpha) + target_v * alpha
                pose = _make_hand_pose(rng, ext, thumb, v_sp, base_tilt + tilt_vel * t, mirror, scale, jitter)
                X[idx, t] = extract_hand_features(pose)
            y[idx] = cls
            idx += 1

    perm = rng.permutation(total)
    return X[perm], y[perm]


def save_plots(history: dict, cm: np.ndarray) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Training & Validation Curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
    epochs = range(1, len(history["loss"]) + 1)
    axes[0].plot(epochs, history["loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Loss Curve (Label Smoothing = 0.05)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Categorical Cross-Entropy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["accuracy"], label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs, history["val_accuracy"], label="Val Accuracy", linewidth=2)
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.5, 1.01)
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "training_curves.png")
    plt.close(fig)

    # 2. Confusion Matrix
    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=140)
    im = ax.imshow(cm, cmap="YlGnBu")
    ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=25)
    ax.set_yticks(range(NUM_CLASSES), CLASS_NAMES)
    ax.set_xlabel("Predicted Gesture")
    ax.set_ylabel("True Gesture")
    ax.set_title("Escape8AM GestureNet — Test Confusion Matrix")
    thresh = cm.max() * 0.5
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png")
    plt.close(fig)


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    print("Generating spatio-temporal hand gesture dataset...", flush=True)
    X, y = generate_dataset(samples_per_class=1200)
    y_oh = tf.keras.utils.to_categorical(y, NUM_CLASSES)

    n = len(X)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    X_train, y_train = X[:n_train], y_oh[:n_train]
    X_val, y_val = X[n_train:n_train + n_val], y_oh[n_train:n_train + n_val]
    X_test, y_test = X[n_train + n_val:], y_oh[n_train + n_val:]
    y_test_idx = y[n_train + n_val:]

    # tf.data pipeline with online Gaussian feature noise augmentation.
    def augment(seq, label):
        noise = tf.random.normal(tf.shape(seq), stddev=0.015, dtype=tf.float32)
        return seq + noise, label

    batch_size = 64
    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(4096, seed=SEED)
        .batch(batch_size)
        .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    model = build_gesture_model()
    model.summary()

    epochs = 26
    steps_per_epoch = max(1, math.ceil(len(X_train) / batch_size))
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=2.2e-3,
        decay_steps=epochs * steps_per_epoch,
        alpha=0.05,
    )
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
    ]

    print("Training Escape8AM_GestureNet...", flush=True)
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=2)

    test_loss, test_acc = model.evaluate(X_test, y_test, batch_size=batch_size, verbose=0)
    preds = np.argmax(model.predict(X_test, batch_size=batch_size, verbose=0), axis=1)
    cm = tf.math.confusion_matrix(y_test_idx, preds, num_classes=NUM_CLASSES).numpy()
    print(f"\nHeld-out Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%", flush=True)
    for i, name in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        prec = tp / max(1, cm[:, i].sum())
        rec = tp / max(1, cm[i, :].sum())
        f1 = 2 * prec * rec / max(1e-6, prec + rec)
        print(f"  {name:8s}  Precision={prec:.3f}  Recall={rec:.3f}  F1={f1:.3f}", flush=True)

    # Save portable TensorFlow/Keras weights for fast compiled @tf.function inference.
    GESTURE_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        GESTURE_WEIGHTS_PATH,
        **{f"w_{i}": w.numpy() for i, w in enumerate(model.weights)},
    )
    print(f"Saved TensorFlow model weights ({GESTURE_WEIGHTS_PATH.stat().st_size / 1024:.1f} KB) to {GESTURE_WEIGHTS_PATH}", flush=True)

    save_plots(hist.history, cm)
    print(f"Saved evaluation plots to {REPORTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
