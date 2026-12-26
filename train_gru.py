"""Train the GRU and compare it with a simple rule.

    python train_gru.py          test on your newest round of each gesture
    python train_gru.py friend   test on a person left out of training
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from gestures import LABELS, STEPS, features


def load(paths):
    parts = [np.load(p) for p in paths]
    return np.concatenate([p["x"] for p in parts]), np.concatenate([p["y"] for p in parts])


def split(files, person):
    if person:
        test = [f for f in files if f.name.startswith(person + "_")]
        train = [f for f in files if f not in test]
    else:
        test, train = [], []
        for label in LABELS:
            rounds = [f for f in files if f.stem.endswith("_" + label)]
            rounds.sort(key=lambda f: int(f.stem.split("_")[-2]))
            if len(rounds) < 2:
                raise SystemExit(f"Record at least 2 rounds of '{label}' (you have {len(rounds)}).")
            test.append(rounds[-1])
            train += rounds[:-1]
    if not test or {f.stem.split("_")[-1] for f in train} != set(LABELS):
        raise SystemExit("Not enough recordings: need all three gestures to train, plus test data.")
    return train, test


def augment(x, y, copies=8):
    rng = np.random.default_rng(1)
    xs, ys = [x], [y]
    for _ in range(copies):
        new = x * rng.uniform(0.7, 1.3, (len(x), 1, 1))
        new = np.stack([np.roll(clip, rng.integers(-4, 5), axis=0) for clip in new])
        xs.append((new + rng.normal(0, 0.03, new.shape)).astype("float32"))
        ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)


def rule(x, size):
    """Simple baseline: the bigger head movement decides, if it is big enough."""
    across, down = np.ptp(x[:, :, 0], axis=1), np.ptp(x[:, :, 1], axis=1)
    return np.where(np.maximum(across, down) < size, 0, np.where(down > across, 1, 2))


def main():
    files = sorted(Path("data").glob("*.npz"))
    train_files, test_files = split(files, sys.argv[1] if len(sys.argv) > 1 else None)
    x_train, y_train = load(train_files)
    x_test, y_test = load(test_files)

    tf.keras.utils.set_random_seed(1)
    model = tf.keras.Sequential([
        tf.keras.layers.Input((STEPS, 6)),
        tf.keras.layers.GRU(32),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(len(LABELS), activation="softmax"),
    ])
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    x_more, y_more = augment(x_train, y_train)
    model.fit(features(x_more), y_more, epochs=40, batch_size=32, verbose=2)

    size = max(np.linspace(0.1, 6, 120),
               key=lambda s: np.mean(rule(features(x_train), s) == y_train))
    guess = model.predict(features(x_test), verbose=0).argmax(axis=1)
    gru_score, rule_score = np.mean(guess == y_test), np.mean(rule(features(x_test), size) == y_test)

    table = np.zeros((3, 3), int)
    for real, said in zip(y_test, guess):
        table[real, said] += 1
    plt.imshow(table, cmap="Blues")
    for i in range(3):
        for j in range(3):
            plt.text(j, i, table[i, j], ha="center", va="center",
                     color="white" if table[i, j] > table.max() / 2 else "black")
    plt.xticks(range(3), LABELS)
    plt.yticks(range(3), LABELS)
    plt.xlabel("Model said")
    plt.ylabel("Actually")
    plt.title(f"GRU accuracy {gru_score:.0%}, simple rule {rule_score:.0%}")
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")

    Path("models").mkdir(exist_ok=True)
    model.save("models/gru.keras")
    print(f"\nTest clips: {len(y_test)} from {[f.name for f in test_files]}")
    print(f"GRU accuracy:         {gru_score:.1%}")
    print(f"Simple rule accuracy: {rule_score:.1%}")


if __name__ == "__main__":
    main()
