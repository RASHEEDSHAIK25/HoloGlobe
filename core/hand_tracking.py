
import cv2
import mediapipe as mp
from pathlib import Path


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


class HandTracker:

    def __init__(self):

        model_path = (
            Path(__file__).resolve().parent.parent
            / "assets"
            / "hand_landmarker.task"
        )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6
        )

        self.detector = (
            mp.tasks.vision.HandLandmarker
            .create_from_options(options)
        )

        self.last_timestamp = -1

    def detect(self, frame, timestamp_ms):

        # Convert OpenCV BGR image to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Ensure strictly increasing timestamps
        timestamp_ms = max(
            timestamp_ms,
            self.last_timestamp + 1
        )

        self.last_timestamp = timestamp_ms

        result = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        hands = []

        height, width = frame.shape[:2]

        for index, landmarks in enumerate(
            result.hand_landmarks
        ):

            points = []

            for landmark in landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append({
                    "x": x,
                    "y": y,
                    "z": landmark.z
                })

            handedness = result.handedness[index][0]

            hands.append({
                "label": handedness.category_name,
                "confidence": handedness.score,
                "landmarks": points
            })

        return hands

    def draw(self, frame, hands):

        for hand in hands:

            points = hand["landmarks"]

            # Draw landmark connections
            for start, end in HAND_CONNECTIONS:

                p1 = points[start]
                p2 = points[end]

                cv2.line(
                    frame,
                    (p1["x"], p1["y"]),
                    (p2["x"], p2["y"]),
                    (0, 255, 150),
                    2
                )

            # Draw individual landmarks
            for index, point in enumerate(points):

                position = (
                    point["x"],
                    point["y"]
                )

                color = (
                    (0, 200, 255)
                    if index in [4, 8, 12, 16, 20]
                    else (0, 0, 255)
                )

                cv2.circle(
                    frame,
                    position,
                    5,
                    color,
                    -1
                )

                cv2.putText(
                    frame,
                    str(index),
                    (position[0] + 6, position[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 255, 255),
                    1
                )

            wrist = points[0]

            cv2.putText(
                frame,
                hand["label"],
                (wrist["x"], wrist["y"] + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

        return frame

    def close(self):
        self.detector.close()
