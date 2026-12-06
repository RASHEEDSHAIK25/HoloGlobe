
import math
import numpy as np

from core.transformations import GlobeState
from core.gesture_recognition import GestureRecognizer


class CatchingController:

    # ======================================
    # 1. INITIALIZATION
    # ======================================

    def __init__(self):

        self.recognizer = GestureRecognizer()

        self.catching = False
        self.caught = False

        # Catching gesture settings

        self.hit_tolerance = 1.65

        self.minimum_separation_ratio = 0.60

        self.minimum_side_ratio = 0.20

        self.maximum_vertical_ratio = 0.90

        # Gesture must be held briefly

        self.hold_time = 0.15

        self.catch_timer = 0.0

        # Visual feedback duration

        self.feedback_duration = 0.80

        self.feedback_timer = 0.0

        # Store palm positions

        self.palm_points = []


    # ======================================
    # 2. CALCULATE PALM CENTER
    # ======================================

    def get_palm_center(self, gesture):

        landmarks = gesture["landmarks"]

        # Wrist and finger base landmarks

        palm_indices = [0, 5, 9, 13, 17]

        points = np.array(
            [
                [
                    landmarks[index]["x"],
                    landmarks[index]["y"]
                ]

                for index in palm_indices
            ],
            dtype=np.float32
        )

        return np.mean(
            points,
            axis=0
        )


    # ======================================
    # 3. VALIDATE CATCHING GESTURE
    # ======================================

    def valid_catching_gesture(
        self,
        gestures,
        globe
    ):

        self.palm_points = []

        # Exactly two hands required

        if len(gestures) != 2:

            return False

        first = gestures[0]
        second = gestures[1]

        # Both must represent distinct hands

        if first["label"] == second["label"]:

            return False

        # Both hands must be open palms

        if first["gesture"] != "OPEN PALM":

            return False

        if second["gesture"] != "OPEN PALM":

            return False

        # Calculate palm positions

        palm1 = self.get_palm_center(first)

        palm2 = self.get_palm_center(second)

        if not (
            np.all(np.isfinite(palm1))
            and np.all(np.isfinite(palm2))
        ):

            return False

        center = np.asarray(
            globe.center,
            dtype=np.float32
        )

        radius = float(globe.radius)

        if (
            not math.isfinite(radius)
            or radius <= 0
            or not np.all(np.isfinite(center))
        ):

            return False

        # Sort palms by screen X coordinate

        left_palm, right_palm = sorted(
            [palm1, palm2],
            key=lambda point: point[0]
        )

        # Check distance from Earth center

        left_distance = np.linalg.norm(
            left_palm - center
        )

        right_distance = np.linalg.norm(
            right_palm - center
        )

        maximum_distance = (
            radius * self.hit_tolerance
        )

        if left_distance > maximum_distance:

            return False

        if right_distance > maximum_distance:

            return False

        # Check opposite sides of Earth

        minimum_side_distance = (
            radius * self.minimum_side_ratio
        )

        if left_palm[0] > (
            center[0] - minimum_side_distance
        ):

            return False

        if right_palm[0] < (
            center[0] + minimum_side_distance
        ):

            return False

        # Check horizontal separation

        separation = (
            right_palm[0] - left_palm[0]
        )

        minimum_separation = (
            radius
            * self.minimum_separation_ratio
        )

        if separation < minimum_separation:

            return False

        # Check vertical alignment

        maximum_vertical_distance = (
            radius
            * self.maximum_vertical_ratio
        )

        if abs(
            left_palm[1] - center[1]
        ) > maximum_vertical_distance:

            return False

        if abs(
            right_palm[1] - center[1]
        ) > maximum_vertical_distance:

            return False

        # Save positions for visual feedback

        self.palm_points = [

            left_palm.copy(),

            right_palm.copy()

        ]

        return True


    # ======================================
    # 4. CANCEL CATCHING ATTEMPT
    # ======================================

    def cancel_attempt(self):

        self.catching = False

        self.catch_timer = 0.0

        self.palm_points = []


    # ======================================
    # 5. UPDATE CATCHING CONTROLLER
    # ======================================

    def update(
        self,
        hands,
        globe,
        inertia,
        dt,
        blocked=False
    ):

        # Validate frame timing

        dt = float(dt)

        if not math.isfinite(dt) or dt <= 0:

            return False

        dt = min(dt, 0.1)

        # Update caught feedback timer

        if self.feedback_timer > 0:

            self.feedback_timer = max(
                0.0,
                self.feedback_timer - dt
            )

        self.caught = (
            self.feedback_timer > 0
        )

        # Check Earth state

        if (
            globe.state != GlobeState.ACTIVE
            or not globe.visible
        ):

            self.reset()

            return False

        # Respect other interactions

        if blocked:

            self.reset()

            return False

        # Catching is only available
        # during inertial spinning

        if not inertia.spinning:

            self.cancel_attempt()

            return False

        # Clear previous caught feedback
        # when a new spin is active

        self.caught = False

        self.feedback_timer = 0.0

        # Recognize current hand gestures

        gestures = self.recognizer.recognize(
            hands
        )

        # Validate two-hand catching gesture

        if not self.valid_catching_gesture(
            gestures,
            globe
        ):

            self.cancel_attempt()

            return False

        # Start or continue catching timer

        self.catching = True

        self.catch_timer += dt

        # Wait until gesture is stable

        if self.catch_timer < self.hold_time:

            return False

        # Stop inertial rotation

        success = inertia.catch(globe)

        if success:

            self.caught = True

            self.feedback_timer = (
                self.feedback_duration
            )

            self.cancel_attempt()

            print("Earth caught successfully")

            return True

        self.cancel_attempt()

        return False


    # ======================================
    # 6. CATCHING PROGRESS
    # ======================================

    def get_progress(self):

        if self.caught:

            return 1.0

        progress = (
            self.catch_timer / self.hold_time
        )

        return max(
            0.0,
            min(1.0, progress)
        )


    # ======================================
    # 7. RESET CONTROLLER
    # ======================================

    def reset(self):

        self.catching = False

        self.caught = False

        self.catch_timer = 0.0

        self.feedback_timer = 0.0

        self.palm_points = []

        self.recognizer.pinch_states.clear()


    # ======================================
    # 8. USER INSTRUCTIONS
    # ======================================

    def get_instruction(self):

        if self.caught:

            return "Earth caught successfully"

        if self.catching:

            return "Hold both palms to catch Earth"

        return "Place both open palms beside Earth"
