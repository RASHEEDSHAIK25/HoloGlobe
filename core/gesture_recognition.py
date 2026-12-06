
import cv2
import math


class GestureRecognizer:

    def __init__(self):

        # Pinch detection thresholds
        self.pinch_threshold = 0.28

        self.release_threshold = 0.40

        # Store pinch state for each hand
        self.pinch_states = {}


    # ==========================================
    # 1. CALCULATE DISTANCE
    # ==========================================

    @staticmethod
    def distance(point1, point2):

        return math.hypot(
            point2["x"] - point1["x"],
            point2["y"] - point1["y"]
        )


    # ==========================================
    # 2. CALCULATE MIDPOINT
    # ==========================================

    @staticmethod
    def midpoint(point1, point2):

        return (
            int((point1["x"] + point2["x"]) / 2),
            int((point1["y"] + point2["y"]) / 2)
        )


    # ==========================================
    # 3. CALCULATE FINGER JOINT ANGLE
    # ==========================================

    @staticmethod
    def angle(point1, point2, point3):

        vector1_x = point1["x"] - point2["x"]

        vector1_y = point1["y"] - point2["y"]

        vector2_x = point3["x"] - point2["x"]

        vector2_y = point3["y"] - point2["y"]

        dot_product = (
            vector1_x * vector2_x
            + vector1_y * vector2_y
        )

        magnitude1 = math.hypot(
            vector1_x,
            vector1_y
        )

        magnitude2 = math.hypot(
            vector2_x,
            vector2_y
        )

        if magnitude1 == 0 or magnitude2 == 0:

            return 0.0

        cosine_angle = (
            dot_product
            / (magnitude1 * magnitude2)
        )

        cosine_angle = max(
            -1.0,
            min(1.0, cosine_angle)
        )

        return math.degrees(
            math.acos(cosine_angle)
        )


    # ==========================================
    # 4. DETECT EXTENDED FINGERS
    # ==========================================

    def fingers_extended(self, landmarks):

        thumb = self.angle(
            landmarks[2],
            landmarks[3],
            landmarks[4]
        ) > 150

        index = self.angle(
            landmarks[5],
            landmarks[6],
            landmarks[8]
        ) > 160

        middle = self.angle(
            landmarks[9],
            landmarks[10],
            landmarks[12]
        ) > 160

        ring = self.angle(
            landmarks[13],
            landmarks[14],
            landmarks[16]
        ) > 160

        little = self.angle(
            landmarks[17],
            landmarks[18],
            landmarks[20]
        ) > 160

        return {
            "thumb": thumb,
            "index": index,
            "middle": middle,
            "ring": ring,
            "little": little
        }


    # ==========================================
    # 5. RECOGNIZE HAND GESTURES
    # ==========================================

    def recognize(self, hands):

        gestures = []

        active_labels = set()

        for hand in hands:

            label = hand["label"]

            landmarks = hand["landmarks"]

            if len(landmarks) < 21:

                continue

            active_labels.add(label)


            # ----------------------------------
            # A. CALCULATE PALM SIZE
            # ----------------------------------

            palm_size = max(
                self.distance(
                    landmarks[0],
                    landmarks[9]
                ),
                1.0
            )


            # ----------------------------------
            # B. CALCULATE PINCH DISTANCE
            # ----------------------------------

            pinch_distance = self.distance(
                landmarks[4],
                landmarks[8]
            )

            pinch_ratio = (
                pinch_distance / palm_size
            )


            # ----------------------------------
            # C. PINCH HYSTERESIS
            # ----------------------------------

            previous_pinch = (
                self.pinch_states.get(
                    label,
                    False
                )
            )

            if previous_pinch:

                is_pinching = (
                    pinch_ratio
                    < self.release_threshold
                )

            else:

                is_pinching = (
                    pinch_ratio
                    < self.pinch_threshold
                )

            self.pinch_states[label] = (
                is_pinching
            )

            pinch_center = self.midpoint(
                landmarks[4],
                landmarks[8]
            )


            # ----------------------------------
            # D. DETECT EXTENDED FINGERS
            # ----------------------------------

            fingers = self.fingers_extended(
                landmarks
            )

            finger_count = sum(
                fingers.values()
            )


            # ----------------------------------
            # E. CLASSIFY GESTURE
            # ----------------------------------

            gesture = "NEUTRAL"


            # Existing pinch gesture

            if is_pinching:

                gesture = "PINCH"


            # Existing open palm gesture

            elif finger_count == 5:

                gesture = "OPEN PALM"


            # Existing closed fist gesture

            elif finger_count == 0:

                gesture = "CLOSED FIST"


            # NEW: Two-finger V sign

            elif (

                fingers["index"]

                and fingers["middle"]

                and not fingers["ring"]

                and not fingers["little"]

            ):

                gesture = "V_SIGN"


            # Existing pointing gesture

            elif (

                fingers["index"]

                and not fingers["middle"]

                and not fingers["ring"]

                and not fingers["little"]

            ):

                gesture = "POINTING"


            # ----------------------------------
            # F. STORE GESTURE INFORMATION
            # ----------------------------------

            gestures.append({

                "label": label,

                "gesture": gesture,

                "is_pinching": is_pinching,

                "pinch_ratio": pinch_ratio,

                "pinch_center": pinch_center,

                "finger_count": finger_count,

                "fingers": fingers,

                "palm_size": palm_size,

                "landmarks": landmarks

            })


        # --------------------------------------
        # G. REMOVE LOST HAND STATES
        # --------------------------------------

        for label in list(
            self.pinch_states.keys()
        ):

            if label not in active_labels:

                del self.pinch_states[label]

        return gestures


    # ==========================================
    # 6. DETECT TWO-HAND GESTURES
    # ==========================================

    def detect_two_hand_gesture(
        self,
        gestures
    ):

        if len(gestures) != 2:

            return None

        hand1 = gestures[0]

        hand2 = gestures[1]

        if (

            hand1["is_pinching"]

            and hand2["is_pinching"]

        ):

            point1 = hand1["pinch_center"]

            point2 = hand2["pinch_center"]

            distance = math.hypot(
                point2[0] - point1[0],
                point2[1] - point1[1]
            )

            center = (

                (point1[0] + point2[0]) // 2,

                (point1[1] + point2[1]) // 2

            )

            return {

                "gesture": "DOUBLE PINCH",

                "distance": distance,

                "center": center,

                "point1": point1,

                "point2": point2

            }

        return None


    # ==========================================
    # 7. DRAW GESTURE VISUAL FEEDBACK
    # ==========================================

    def draw(
        self,
        frame,
        gestures,
        two_hand=None
    ):

        colors = {

            "PINCH": (0, 255, 100),

            "OPEN PALM": (255, 255, 0),

            "CLOSED FIST": (0, 165, 255),

            "POINTING": (0, 165, 255),

            "V_SIGN": (255, 100, 180),

            "NEUTRAL": (255, 255, 255)

        }

        for gesture_data in gestures:

            landmarks = (
                gesture_data["landmarks"]
            )

            label = gesture_data["label"]

            gesture = gesture_data["gesture"]

            color = colors.get(
                gesture,
                (255, 255, 255)
            )

            wrist = landmarks[0]

            x = max(
                10,
                int(wrist["x"]) - 70
            )

            y = max(
                25,
                int(wrist["y"]) + 35
            )


            # Display recognized gesture

            cv2.putText(
                frame,
                f"{label}: {gesture}",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA
            )


            # Display extended finger count

            cv2.putText(
                frame,
                f"Fingers: {gesture_data['finger_count']}",
                (x, y + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA
            )


            # ----------------------------------
            # A. PINCH FEEDBACK
            # ----------------------------------

            if gesture == "PINCH":

                center = (
                    gesture_data["pinch_center"]
                )

                thumb_tip = (

                    int(landmarks[4]["x"]),

                    int(landmarks[4]["y"])

                )

                index_tip = (

                    int(landmarks[8]["x"]),

                    int(landmarks[8]["y"])

                )

                cv2.line(
                    frame,
                    thumb_tip,
                    index_tip,
                    color,
                    2,
                    cv2.LINE_AA
                )

                cv2.circle(
                    frame,
                    center,
                    8,
                    color,
                    -1
                )


            # ----------------------------------
            # B. POINTING FEEDBACK
            # ----------------------------------

            elif gesture == "POINTING":

                index_tip = (

                    int(landmarks[8]["x"]),

                    int(landmarks[8]["y"])

                )

                cv2.circle(
                    frame,
                    index_tip,
                    10,
                    color,
                    2,
                    cv2.LINE_AA
                )


            # ----------------------------------
            # C. NEW V SIGN FEEDBACK
            # ----------------------------------

            elif gesture == "V_SIGN":

                index_tip = (

                    int(landmarks[8]["x"]),

                    int(landmarks[8]["y"])

                )

                middle_tip = (

                    int(landmarks[12]["x"]),

                    int(landmarks[12]["y"])

                )

                cv2.circle(
                    frame,
                    index_tip,
                    10,
                    color,
                    2,
                    cv2.LINE_AA
                )

                cv2.circle(
                    frame,
                    middle_tip,
                    10,
                    color,
                    2,
                    cv2.LINE_AA
                )

                cv2.line(
                    frame,
                    index_tip,
                    middle_tip,
                    color,
                    2,
                    cv2.LINE_AA
                )


        # --------------------------------------
        # D. TWO-HAND PINCH FEEDBACK
        # --------------------------------------

        if two_hand is not None:

            if (
                two_hand["gesture"]
                == "DOUBLE PINCH"
            ):

                point1 = two_hand["point1"]

                point2 = two_hand["point2"]

                center = two_hand["center"]

                cv2.line(
                    frame,
                    point1,
                    point2,
                    (255, 200, 0),
                    2,
                    cv2.LINE_AA
                )

                cv2.circle(
                    frame,
                    center,
                    6,
                    (255, 200, 0),
                    -1
                )

                cv2.putText(
                    frame,
                    "DOUBLE PINCH",
                    (
                        max(10, center[0] - 80),
                        max(25, center[1] - 20)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 200, 0),
                    2,
                    cv2.LINE_AA
                )

        return frame
