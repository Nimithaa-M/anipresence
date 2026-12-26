"""Shared settings for recording, training and using the head gesture model."""
import numpy as np

LABELS = ["other", "nod", "shake"]
SECONDS = 1.6  # length of movement the model looks at
STEPS = 32     # samples in that length, whatever the webcam speed is


def make_clip(times, values):
    """Resample (turn, tilt, roll) readings to STEPS evenly spaced samples."""
    times, values = np.asarray(times), np.asarray(values)
    wanted = np.linspace(times[-1] - SECONDS, times[-1], STEPS)
    clip = np.stack([np.interp(wanted, times, values[:, i]) for i in range(3)], axis=1)
    clip -= clip.mean(axis=0)  # only movement matters, not where your head is
    return (clip * [10.0, 10.0, 0.1]).astype("float32")


def features(clips):
    """Model input: boost the small up/down signal, then add how fast each value changes."""
    x = clips * np.array([1.0, 5.0, 1.0], dtype="float32")
    speed = np.diff(x, axis=1, prepend=x[:, :1]) * 4
    return np.concatenate([x, speed], axis=2).astype("float32")


def back_and_forth(clip, column=0, step=1.0):
    """True if the head changed direction twice (column 0 = left/right, 1 = up/down).
    A single glance or bow, out and back, changes direction only once."""
    turn = clip[:, column]
    changes, direction, high, low = 0, 0, turn[0], turn[0]
    for value in turn[1:]:
        high, low = max(high, value), min(low, value)
        if direction >= 0 and high - value > step:
            changes += direction == 1
            direction, low = -1, value
        elif direction <= 0 and value - low > step:
            changes += direction == -1
            direction, high = 1, value
    return changes >= 2
