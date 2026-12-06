
import math
import numpy as np

from core.transformations import GlobeState


class ScalingController:

    def __init__(self):

        # Scaling state
        self.scaling = False
        self.ready_to_scale = False

        # Initial scaling properties
        self.initial_distance = 0.0
        self.initial_radius = 0.0

        self.initial_midpoint = np.zeros(
            2, dtype=np.float32
        )

        self.initial_center = np.zeros(
            2, dtype=np.float32
        )

        self.center_offset = np.zeros(
            2, dtype=np.float32
        )

        # Current scaling information
        self.scale_factor = 1.0
        self.current_distance = 0.0
        self.pinch_points = []

        # Size limits relative to frame
        self.minimum_radius_ratio = 0.06
        self.maximum_radius_ratio = 0.42

        # Pinch detection thresholds
        self.pinch_enter = 0.30
        self.pinch_exit = 0.45

        self.pinch_states = {}

        # Activation settings
        self.minimum_hand_distance = 40.0
        self.hit_tolerance = 1.25

        # Timing
        self.activation_hold_time = 0.12
        self.activation_timer = 0.0

        self.release_grace_time = 0.15
        self.release_timer = 0.0

        # Smoothing
        self.radius_response = 14.0
        self.position_response = 14.0

    @staticmethod
    def distance(a, b):

        return float(
            np.linalg.norm(a - b)
        )

    @staticmethod
    def smoothing_factor(response, dt):

        return 1.0 - math.exp(
            -response * dt
        )

    @staticmethod
    def get_point(landmarks, index):

        return np.array(
            [
                landmarks[index]["x"],
                landmarks[index]["y"]
            ],
            dtype=np.float32
        )

    def get_pinch_data(self, hand):

        landmarks = hand["landmarks"]
        label = hand["label"]

        thumb = self.get_point(
            landmarks, 4
        )

        index = self.get_point(
            landmarks, 8
        )

        index_mcp = self.get_point(
            landmarks, 5
        )

        pinky_mcp = self.get_point(
            landmarks, 17
        )

        palm_width = max(
            self.distance(
                index_mcp,
                pinky_mcp
            ),
            1.0
        )

        ratio = (
            self.distance(thumb, index)
            / palm_width
        )

        previous = self.pinch_states.get(
            label, False
        )

        threshold = (
            self.pinch_exit
            if previous
            else self.pinch_enter
        )

        pinching = ratio < threshold

        self.pinch_states[label] = pinching

        return {
            "label": label,
            "center": (thumb + index) / 2.0,
            "pinching": pinching,
            "ratio": ratio
        }

    def valid_scaling_gesture(
        self,
        pinches,
        globe
    ):

        if len(pinches) != 2:
            return False

        if pinches[0]["label"] == pinches[1]["label"]:
            return False

        if not all(
            p["pinching"] for p in pinches
        ):
            return False

        p1 = pinches[0]["center"]
        p2 = pinches[1]["center"]

        distance = self.distance(p1, p2)

        if distance < self.minimum_hand_distance:
            return False

        # Both pinch points must be near Earth
        hit_radius = (
            globe.radius * self.hit_tolerance
        )

        if self.distance(
            p1, globe.center
        ) > hit_radius:

            return False

        if self.distance(
            p2, globe.center
        ) > hit_radius:

            return False

        return True

    def start_scaling(
        self,
        pinches,
        globe
    ):

        p1 = pinches[0]["center"]
        p2 = pinches[1]["center"]

        midpoint = (p1 + p2) / 2.0

        self.initial_distance = max(
            self.distance(p1, p2),
            1.0
        )

        self.initial_radius = float(
            globe.radius
        )

        self.initial_midpoint = midpoint.copy()

        self.initial_center = globe.center.copy()

        # Preserve Earth position at activation
        self.center_offset = (
            globe.center - midpoint
        )

        self.current_distance = (
            self.initial_distance
        )

        self.pinch_points = [
            p1.copy(),
            p2.copy()
        ]

        self.scale_factor = 1.0

        self.scaling = True

        self.activation_timer = 0.0
        self.release_timer = 0.0

        print("Two-hand scaling activated")

    @staticmethod
    def constrain_center(
        center,
        radius,
        frame_width,
        frame_height
    ):

        margin = radius * 1.12

        margin_x = min(
            margin,
            frame_width / 2.0
        )

        margin_y = min(
            margin,
            frame_height / 2.0
        )

        center[0] = np.clip(
            center[0],
            margin_x,
            frame_width - margin_x
        )

        center[1] = np.clip(
            center[1],
            margin_y,
            frame_height - margin_y
        )

        return center

    def release(self):

        if self.scaling:

            print(
                "Scaling completed: "
                f"{self.scale_factor:.2f}x"
            )

        self.scaling = False
        self.ready_to_scale = False

        self.activation_timer = 0.0
        self.release_timer = 0.0

        self.pinch_points = []

    def reset(self):

        self.release()

        self.pinch_states.clear()

        self.initial_distance = 0.0
        self.initial_radius = 0.0

        self.current_distance = 0.0
        self.scale_factor = 1.0

        self.initial_midpoint[:] = 0.0
        self.initial_center[:] = 0.0
        self.center_offset[:] = 0.0

    def update(
        self,
        hands,
        globe,
        frame_width,
        frame_height,
        dt
    ):

        dt = min(max(dt, 0.0), 0.1)

        # Scaling is only available after creation
        if (
            globe.state != GlobeState.ACTIVE
            or not globe.visible
        ):

            self.reset()

            return

        pinches = [
            self.get_pinch_data(hand)
            for hand in hands
        ]

        detected_labels = {
            p["label"] for p in pinches
        }

        # Remove stale hand states
        for label in list(self.pinch_states):

            if label not in detected_labels:

                del self.pinch_states[label]

        # Require an observed open-hand state
        # before starting a new scaling gesture
        if not self.ready_to_scale:

            if pinches and not any(
                p["pinching"] for p in pinches
            ):

                self.ready_to_scale = True

            return

        # STATE 1: Wait for valid double pinch
        if not self.scaling:

            if self.valid_scaling_gesture(
                pinches,
                globe
            ):

                self.activation_timer += dt

                if (
                    self.activation_timer
                    >= self.activation_hold_time
                ):

                    self.start_scaling(
                        pinches,
                        globe
                    )

            else:

                self.activation_timer = 0.0

            return

        # STATE 2: Handle tracking loss
        if (
            len(pinches) != 2
            or len(detected_labels) != 2
        ):

            self.release_timer += dt

            if (
                self.release_timer
                >= self.release_grace_time
            ):

                self.release()

            return

        # STATE 3: Intentional release
        if not all(
            p["pinching"] for p in pinches
        ):

            self.release()

            return

        self.release_timer = 0.0

        # STATE 4: Update Earth scaling
        p1 = pinches[0]["center"]
        p2 = pinches[1]["center"]

        self.pinch_points = [
            p1.copy(),
            p2.copy()
        ]

        distance = self.distance(p1, p2)

        self.current_distance = distance

        raw_scale = (
            distance / self.initial_distance
        )

        screen_size = min(
            frame_width,
            frame_height
        )

        minimum_radius = (
            screen_size
            * self.minimum_radius_ratio
        )

        maximum_radius = (
            screen_size
            * self.maximum_radius_ratio
        )

        target_radius = float(
            np.clip(
                self.initial_radius * raw_scale,
                minimum_radius,
                maximum_radius
            )
        )

        # Smooth radius changes
        radius_alpha = self.smoothing_factor(
            self.radius_response,
            dt
        )

        globe.radius += (
            target_radius - globe.radius
        ) * radius_alpha

        globe.radius = float(
            np.clip(
                globe.radius,
                minimum_radius,
                maximum_radius
            )
        )

        # Actual scale after smoothing and limits
        self.scale_factor = (
            globe.radius / self.initial_radius
        )

        # Two-hand midpoint positioning
        midpoint = (p1 + p2) / 2.0

        target_center = (
            midpoint + self.center_offset
        )

        target_center = self.constrain_center(
            target_center,
            globe.radius,
            frame_width,
            frame_height
        )

        # Smooth Earth position
        position_alpha = self.smoothing_factor(
            self.position_response,
            dt
        )

        globe.center += (
            target_center - globe.center
        ) * position_alpha

        globe.center = self.constrain_center(
            globe.center,
            globe.radius,
            frame_width,
            frame_height
        )

    def get_instruction(self):

        if self.scaling:

            return (
                "Spread to enlarge | "
                "Close to shrink | Release to finish"
            )

        return "Pinch Earth with both hands to scale"
