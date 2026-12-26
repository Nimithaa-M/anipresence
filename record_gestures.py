"""Record nods, head shakes and ordinary movement.

    python record_gestures.py me

Keys: 1 = record 10 nods, 2 = record 10 shakes, 0 = record 10 ordinary movements, Esc = quit
"""
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from gestures import LABELS, SECONDS, make_clip
from miko import measure

name = sys.argv[1] if len(sys.argv) > 1 else "me"
Path("data").mkdir(exist_ok=True)
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise SystemExit("Could not open the webcam. Close other camera apps and try again.")
face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

label, clips, times, values = None, [], [], []
start = 0.0
message = "Press 1 = nod, 2 = shake, 0 = other"

while True:
    ok, frame = camera.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    height, width = frame.shape[:2]
    result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    now = time.time()
    text, colour = message, (0, 0, 0)

    if label is not None:
        wait = start - now
        if wait > 0:
            text = f"{LABELS[label]} {len(clips) + 1}/10: get ready"
        else:
            text, colour = f"{LABELS[label]} {len(clips) + 1}/10: GO", (0, 140, 0)
            if result.multi_face_landmarks:
                m = measure(result.multi_face_landmarks[0].landmark, width, height)
                times.append(now)
                values.append((m["turn"], m["tilt"], m["roll"]))
            if -wait >= SECONDS:
                if len(times) >= 8 and times[-1] - times[0] > SECONDS * 0.8:
                    clips.append(make_clip(times, values))
                times, values = [], []
                start = now + 1.0
                if len(clips) == 10:
                    path = f"data/{name}_{int(now)}_{LABELS[label]}.npz"
                    np.savez(path, x=np.stack(clips), y=np.full(10, label))
                    message = f"Saved 10 {LABELS[label]}. Press 1, 2 or 0"
                    print("Saved", path)
                    label = None

    cv2.rectangle(frame, (0, 0), (width, 45), (255, 255, 255), -1)
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    cv2.imshow("Record gestures", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    if label is None and key in (ord("0"), ord("1"), ord("2")):
        label, clips, times, values = key - ord("0"), [], [], []
        start = time.time() + 1.5

camera.release()
cv2.destroyAllWindows()
face_mesh.close()
