"""AniPresence step 3: face, hand raising, and Yes / No from your own GRU.

Keys: Up / Down = nods more / less sensitive, V = webcam on or off,
C = recentre, S = session summary, Esc = quit
"""
import math
import time
from pathlib import Path

import cv2
import mediapipe as mp
import pygame

from gestures import LABELS, SECONDS, back_and_forth, features, make_clip

SIZE = 600
TEAL, TEAL_DARK = (38, 166, 154), (23, 120, 112)
SKIN, BLUSH = (255, 221, 196), (244, 160, 150)
EYE, WHITE, DARK = (235, 130, 30), (255, 255, 255), (60, 35, 40)
HOODIE, HOODIE_DARK = (245, 190, 40), (205, 150, 20)
BACKGROUND = (238, 240, 250)


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def measure(points, width, height):
    """Turn face mesh points into eye openness, mouth openness and head pose."""
    def p(i):
        return points[i].x * width, points[i].y * height

    def gap(a, b):
        return math.dist(p(a), p(b))

    left_eye = gap(159, 145) / (gap(33, 133) + 1e-6)
    right_eye = gap(386, 374) / (gap(362, 263) + 1e-6)
    mouth = gap(13, 14) / (gap(78, 308) + 1e-6)

    a, b = p(33), p(263)
    roll = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    face_width = gap(234, 454) + 1e-6
    nose = p(1)
    turn = (nose[0] - (p(234)[0] + p(454)[0]) / 2) / face_width
    tilt = (nose[1] - (p(10)[1] + p(152)[1]) / 2) / (gap(10, 152) + 1e-6)

    return {
        "raw_turn": turn,
        "raw_tilt": tilt,
        "raw_roll": roll,
        "eye": clamp(((left_eye + right_eye) / 2 - 0.10) / 0.16),
        "mouth": clamp((mouth - 0.04) / 0.45),
        "roll": roll,
        "turn": turn,
        "tilt": tilt,
    }


def hand_is_up(points):
    """True for an upright hand: all four fingers pointing up, above the knuckles."""
    fingers = ((8, 6), (12, 10), (16, 14), (20, 18))  # (fingertip, middle joint)
    return all(points[tip].y < points[joint].y < points[0].y for tip, joint in fingers)


def beside_face(hand, face):
    """True if the whole hand is to one side of the face, not on or in front of it."""
    face_left, face_right = face[234].x, face[454].x
    margin = 0.15 * (face_right - face_left)
    xs = [point.x for point in hand]
    return max(xs) < face_left - margin or min(xs) > face_right + margin


def draw_bubble(screen, font, text):
    pygame.draw.rect(screen, WHITE, (360, 20, 220, 60), border_radius=20)
    screen.blit(font.render(text, True, DARK), (442, 37))


AWAY_AFTER = 3.0  # seconds without a face before "Be right back"
EVENTS = ("Question", "Yes", "No", "Away")
EYES_AFTER = 5.0  # seconds with eyes closed before the message


class SessionLog:
    """Counts responses and saves each one, with its time, to a CSV file."""

    def __init__(self):
        Path("logs").mkdir(exist_ok=True)
        self.path = Path("logs") / time.strftime("session_%Y-%m-%d_%H-%M-%S.csv")
        self.path.write_text("time,event,seconds\n")
        self.counts = dict.fromkeys(EVENTS, 0)
        self.away_total = 0.0
        self.recent = []

    def add(self, event, seconds=""):
        clock = time.strftime("%H:%M:%S")
        with self.path.open("a") as file:
            file.write(f"{clock},{event},{seconds}\n")
        if event in self.counts:
            self.counts[event] += 1
            self.recent = (self.recent + [f"{clock}  {event}"])[-5:]

    def back(self, seconds):
        self.away_total += round(seconds)
        self.add("Back", round(seconds))

    def summary(self):
        return [f"Questions: {self.counts['Question']}",
                f"Yes: {self.counts['Yes']}     No: {self.counts['No']}",
                f"Times away: {self.counts['Away']} ({minutes(self.away_total)} total)"]


def minutes(seconds):
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def draw_centred(screen, font, text, y, colour=DARK):
    image = font.render(text, True, colour)
    screen.blit(image, image.get_rect(center=(SIZE // 2, y)))


def draw_away(screen, font, seconds):
    screen.fill(BACKGROUND)
    draw_centred(screen, font, "Be right back", 230, TEAL_DARK)
    draw_centred(screen, font, minutes(seconds), 300)
    draw_centred(screen, font, "z z z", 370, TEAL)


def draw_summary(screen, font, log):
    screen.fill(WHITE)
    draw_centred(screen, font, "Session summary", 80, TEAL_DARK)
    for i, line in enumerate(log.summary()):
        draw_centred(screen, font, line, 160 + i * 50)
    for i, line in enumerate(log.recent):
        draw_centred(screen, font, line, 340 + i * 38, TEAL)
    draw_centred(screen, font, "Press S to go back", 560)


def load_model():
    if not Path("models/gru.keras").exists():
        print("No trained model yet, so Yes / No is off.")
        return None
    import tensorflow as tf
    return tf.keras.models.load_model("models/gru.keras")


def draw_question(screen, font):
    """Miko's raised hand and a speech bubble."""
    pygame.draw.line(screen, HOODIE, (440, 520), (525, 340), 55)
    pygame.draw.circle(screen, SKIN, (532, 315), 34)
    for x, y in ((505, 260), (525, 248), (547, 251), (567, 268)):
        pygame.draw.line(screen, SKIN, (532, 315), (x, y), 17)
        pygame.draw.circle(screen, SKIN, (x, y), 8)
    pygame.draw.rect(screen, WHITE, (20, 20, 220, 60), border_radius=20)
    screen.blit(font.render("Question!", True, DARK), (55, 37))


def draw_eyes_closed(screen, font):
    pygame.draw.rect(screen, WHITE, (130, 520, 340, 60), border_radius=20)
    draw_centred(screen, font, "Focus check!", 550)


def draw_head(state):
    """Draw Miko's head on its own surface so it can be rotated."""
    s = pygame.Surface((SIZE, SIZE), pygame.SRCALPHA)
    cx, cy = 300, 270
    dx, dy = state["turn"] * 130, state["tilt"] * 130  # features slide with the head

    # hair behind the face: a short wavy bob
    pygame.draw.ellipse(s, TEAL_DARK, (cx - 165, cy - 170, 330, 320))
    for x in (-135, -75, 75, 135):
        pygame.draw.circle(s, TEAL_DARK, (cx + x, cy + 110), 40)

    # face
    pygame.draw.ellipse(s, SKIN, (cx - 122, cy - 115, 244, 250))

    # eyes
    for side in (-1, 1):
        ex, ey = cx + side * 55 + dx, cy + 10 + dy
        if state["eye"] < 0.25:
            pygame.draw.arc(s, DARK, (ex - 27, ey - 18, 54, 30), math.pi, 2 * math.pi, 5)
        else:
            h = 20 + 44 * state["eye"]
            pygame.draw.ellipse(s, WHITE, (ex - 27, ey - h / 2, 54, h))
            pygame.draw.ellipse(s, EYE, (ex - 18, ey - h * 0.42, 36, h * 0.84))
            pygame.draw.ellipse(s, DARK, (ex - 8, ey - h * 0.22, 16, h * 0.44))
            pygame.draw.circle(s, WHITE, (ex + 8, ey - h * 0.2), 6)
            pygame.draw.arc(s, DARK, (ex - 30, ey - h / 2 - 4, 60, h), 0.3, math.pi - 0.3, 5)
        pygame.draw.ellipse(s, BLUSH, (ex - 22 + side * 18, ey + 38, 44, 16))

    # mouth
    mx, my = cx + dx, cy + 82 + dy
    if state["mouth"] < 0.12:
        pygame.draw.arc(s, DARK, (mx - 22, my - 22, 44, 32), math.pi + 0.3, 2 * math.pi - 0.3, 4)
    else:
        h = 8 + 36 * state["mouth"]
        pygame.draw.ellipse(s, DARK, (mx - 24, my - 8, 48, h))

    # fringe
    fringe = [(-128, -45), (-120, -120), (-55, -160), (40, -162), (112, -125),
              (130, -45), (85, -70), (60, -40), (25, -82), (-10, -48),
              (-45, -86), (-85, -38), (-100, -75)]
    pygame.draw.polygon(s, TEAL, [(cx + x + dx * 0.3, cy + y) for x, y in fringe])

    # headphones with a star
    pygame.draw.arc(s, DARK, (cx - 160, cy - 190, 320, 320), 0.15, math.pi - 0.15, 16)
    for side in (-1, 1):
        pygame.draw.ellipse(s, DARK, (cx + side * 150 - 30, cy - 45, 60, 100))
    star = []
    for i in range(10):
        r = 20 if i % 2 == 0 else 9
        angle = -math.pi / 2 + i * math.pi / 5
        star.append((cx + 150 + r * math.cos(angle), cy + 5 + r * math.sin(angle)))
    pygame.draw.polygon(s, HOODIE, star)
    return s


def draw_miko(screen, state):
    screen.fill(BACKGROUND)
    # hoodie
    pygame.draw.ellipse(screen, HOODIE, (115, 390, 370, 420))
    pygame.draw.ellipse(screen, HOODIE_DARK, (205, 375, 190, 85))
    head = pygame.transform.rotate(draw_head(state), -state["roll"])
    screen.blit(head, head.get_rect(center=(300, 270)))
    for x in (265, 335):
        pygame.draw.line(screen, WHITE, (x, 445), (x, 525), 6)


def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Could not open the webcam. Close other camera apps and try again.")

    pygame.init()
    screen = pygame.display.set_mode((SIZE, SIZE))
    pygame.display.set_caption("AniPresence - Miko")
    font = pygame.font.SysFont(None, 44)
    clock = pygame.time.Clock()
    face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.6)
    raised_frames = 0
    model = load_model()
    times, values = [], []
    frames, last_guess, answer, answer_until = 0, 0, "", 0.0

    state = {"eye": 1.0, "mouth": 0.0, "roll": 0.0, "turn": 0.0, "tilt": 0.0}
    centre = None
    show_camera = True
    nod_step, nod_sure = 0.18, 0.65  # smaller numbers = smaller nods count
    running = True
    log = SessionLog()
    lost_at, is_away, hand_logged, show_summary = None, False, False, False
    closed_at, last_closed = None, 0.0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_c:
                    centre = None
                elif event.key in (pygame.K_UP, pygame.K_DOWN):
                    change = -1 if event.key == pygame.K_UP else 1
                    nod_step = clamp(nod_step + change * 0.04, 0.06, 0.5)
                    nod_sure = clamp(nod_sure + change * 0.07, 0.45, 0.9)
                    print(f"Nod size needed: {nod_step:.2f}, confidence needed: {nod_sure:.2f}")
                elif event.key == pygame.K_s:
                    show_summary = not show_summary
                elif event.key == pygame.K_v:
                    show_camera = not show_camera

        ok, frame = camera.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)
        hand_result = hands.process(rgb)

        # count up while the hand is raised, down when it is not, to avoid flicker
        found = hand_result.multi_hand_landmarks
        if (found and result.multi_face_landmarks and hand_is_up(found[0].landmark)
                and beside_face(found[0].landmark, result.multi_face_landmarks[0].landmark)):
            raised_frames = min(raised_frames + 1, 30)
        else:
            raised_frames = max(raised_frames - 1, 0)

        away = not result.multi_face_landmarks
        if not away:
            now = measure(result.multi_face_landmarks[0].landmark, width, height)
            if centre is None:
                centre = (now["turn"], now["tilt"])
            now["turn"] -= centre[0]
            now["tilt"] -= centre[1]
            for key in state:
                speed = 0.8 if key in ("eye", "mouth") else 0.35
                state[key] += speed * (now[key] - state[key])

        # keep the last SECONDS of head movement and ask the GRU what it was
        seen = time.time()
        if away:
            times, values = [], []
        else:
            times.append(seen)
            values.append((now["raw_turn"], now["raw_tilt"], now["raw_roll"]))
            while times[0] < seen - SECONDS - 0.2:
                times.pop(0)
                values.pop(0)
        frames += 1
        if (model is not None and frames % 3 == 0 and seen > answer_until
                and len(times) >= 8 and seen - times[0] >= SECONDS):
            clip = make_clip(times, values)
            chances = model(features(clip[None]), training=False).numpy()[0]
            guess = int(chances.argmax())
            if chances[guess] <= (nod_sure if LABELS[guess] == "nod" else 0.85):
                guess = 0
            if LABELS[guess] == "shake" and not back_and_forth(clip):
                guess = 0  # only looked to the side
            if LABELS[guess] == "nod" and not back_and_forth(clip, column=1, step=nod_step):
                guess = 0  # only bowed or looked down once
            if guess and guess == last_guess:  # two agreeing guesses in a row
                answer = "Yes" if LABELS[guess] == "nod" else "No"
                answer_until = seen + 1.5
                log.add(answer)
                times, values, guess = [], [], 0
            last_guess = guess

        # time how long the eyes stay closed; ignore flickers under 0.3 seconds
        if not away and now["eye"] < 0.25:
            closed_at = closed_at or seen
            last_closed = seen
        elif away or seen - last_closed > 0.3:
            closed_at = None

        # "Away" only after a few seconds, so briefly looking down does not count
        if away:
            lost_at = lost_at or seen
            if not is_away and seen - lost_at >= AWAY_AFTER:
                is_away = True
                log.add("Away")
        else:
            if is_away:
                log.back(seen - lost_at)
            lost_at, is_away = None, False

        # log each raised hand once, until it is lowered again
        if raised_frames >= 20 and not hand_logged:
            hand_logged = True
            log.add("Question")
        elif raised_frames < 5:
            hand_logged = False

        draw_miko(screen, state)
        if seen < answer_until:
            draw_bubble(screen, font, answer)
        if raised_frames >= 20:
            draw_question(screen, font)
        if closed_at and seen - closed_at >= EYES_AFTER:
            draw_eyes_closed(screen, font)
        if is_away:
            draw_away(screen, font, seen - lost_at)
        if show_summary:
            draw_summary(screen, font, log)
        pygame.display.flip()

        if show_camera:
            cv2.imshow("You (V to hide)", cv2.resize(frame, (360, int(360 * height / width))))
        else:
            cv2.destroyAllWindows()
        cv2.waitKey(1)
        clock.tick(30)

    if is_away:
        log.back(time.time() - lost_at)
    print("\nSession summary")
    print("\n".join(log.summary()))
    print("Saved", log.path)
    camera.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    hands.close()
    pygame.quit()


if __name__ == "__main__":
    main()
