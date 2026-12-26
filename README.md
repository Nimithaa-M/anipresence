# AniPresence

Respond in online classes through an original anime avatar, Miko, without showing your face.

## The problem

Many students keep their cameras off, so teachers get no visual response. Miko shows deliberate responses while the webcam picture stays private.

## Features

| You do | Miko shows |
|---|---|
| Blink, talk, move your head | The same movement |
| Nod twice | "Yes" |
| Shake your head (left, right, left) | "No" |
| Raise an open hand beside your face | "Question!" |
| Leave the frame for 3 seconds | "Be right back" with a timer |

It also plays short sounds and saves a session log (`logs/*.csv`).

## How it works

1. OpenCV reads the webcam.
2. Pretrained MediaPipe Face Mesh and Hands find face and hand landmarks.
3. A GRU (TensorFlow/Keras), trained on my own recordings, classifies 1.6 seconds of head movement as nod, shake or other. Its inputs are head turn, up/down tilt, roll and their speeds.
4. Simple rules handle hand raising and reduce false alarms.
5. Pygame draws Miko.

## Setup (Windows, Python 3.11)

```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

No trained model or recordings are included, so record and train first:

```
python record_gestures.py me
python train_gru.py
python miko.py
```

In the recorder, press 1 (nods), 2 (shakes) or 0 (other movement). Each press records 10 clips. Record at least 3 rounds of each.

`train_gru.py` tests on the newest round. To test on another person, record them with `python record_gestures.py friend`, then run `python train_gru.py friend`.

## Controls

| Key | Action |
|---|---|
| Up / Down | Make nod detection more or less sensitive |
| C | Recentre |
| V | Show or hide your webcam |
| S | Session summary |
| M | Mute |
| Esc | Quit |

## Results

Data: 120 clips of one person, recorded in one day (4 rounds of 10 for each class).

Each round was held out in turn and the model trained on the other three. GRU scores are averaged over 3 training runs.

| Method | Average accuracy |
|---|---|
| GRU | 86.9% |
| Simple movement-size rule | 77.5% |

The rule did better than the GRU on one of the four rounds. The input features were chosen using part of this data, so these figures are likely optimistic. `train_gru.py` runs a single train/test split, so its numbers will differ.

These scores measure the classifier alone, not the live app with its extra rules.

## Limitations

- Not tested on any other person.
- Lighting, distance and camera angle can affect detection.
- It recognises deliberate movements only. It does not read emotions or measure attention.

## Using it in video calls

Capture the Miko window in OBS Studio, start the Virtual Camera and select it in your meeting app.
