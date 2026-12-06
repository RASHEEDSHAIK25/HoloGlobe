
import math
import numpy as np


class MovementController:

    def __init__(self):

        # Grab state
        self.grabbed = False
        self.active_hand = None

        # Offset between Earth and pinch center
        self.grab_offset = np.zeros(
            2,
            dtype=np.float32
        )

        self.pinch_center = None

        # Pinch hysteresis thresholds
        self.pinch_enter = 0.30
        self.pinch_exit = 0.45

        # Previous pinch states
        self.pinch_states = {}

        # Require a fresh pinch after creation
        self.ready_to_grab = False

        # Movement smoothing
        self.position_response = 18.0

        # Tracking loss tolerance
        self.release_grace_time = 0.15
        self.release_timer = 0.0

    @staticmethod
    def distance(point_a, point_b):

        return float(
            np.linalg.norm(
                point_a - point_b
            )
        )

    @staticmethod
    def smoothing_factor(response, dt):

        return 1.0 - math.exp(
            -response * dt
        )

    def get_pinch_data(self, hand):

        landmarks = hand["landmarks"]

        label = hand["label"]

        thumb = np.array(
            [
                landmarks[4]["x"],
                landmarks[4]["y"]
            ],
            dtype=np.float32
        )

        index = np.array(
            [
                landmarks[8]["x"],
                landmarks[8]["y"]
            ],
            dtype=np.float32
        )

        index_mcp = np.array(
            [
                landmarks[5]["x"],
                landmarks[5]["y"]
            ],
            dtype=np.float32
        )

        pinky_mcp = np.array(
            [
                landmarks[17]["x"],
                landmarks[17]["y"]
            ],
            dtype=np.float32
        )

        # Normalize pinch distance using palm width
        palm_width = self.distance(
            index_mcp,
            pinky_mcp
        )

        palm_width = max(palm_width, 1.0)

        pinch_distance = self.distance(
            thumb,
            index
        )

        pinch_ratio = (
            pinch_distance / palm_width
        )

        # Midpoint of thumb and index finger
        center = (thumb + index) / 2.0

        previous_state = self.pinch_states.get(
            label,
            False
        )

        # Hysteresis prevents rapid state switching
        if previous_state:

            pinching = (
                pinch_ratio < self.pinch_exit
            )

        else:

            pinching = (
                pinch_ratio < self.pinch_enter
            )

        just_pinched = (
            pinching and not previous_state
        )

        self.pinch_states[label] = pinching

        return {
            "label": label,
            "center": center,
            "pinching": pinching,
            "just_pinched": just_pinched,
            "ratio": pinch_ratio
        }

    def is_inside_globe(
        self,
        point,
        globe_center,
        globe_radius
    ):

        distance = self.distance(
            point,
            globe_center
        )

        return distance <= globe_radius

    def start_grab(self, pinch, globe):

        self.grabbed = True

        self.active_hand = pinch["label"]

        self.pinch_center = (
            pinch["center"].copy()
        )

        # Preserve relative grab position
        self.grab_offset = (
            globe.center - self.pinch_center
        )

        self.release_timer = 0.0

        print(
            f"Earth grabbed using "
            f"{self.active_hand} hand"
        )

    def release(self):

        if self.grabbed:

            print("Earth released")

        self.grabbed = False

        self.active_hand = None

        self.pinch_center = None

        self.grab_offset[:] = 0.0

        self.release_timer = 0.0

        self.ready_to_grab = False

    def reset(self):

        self.release()

        self.pinch_states.clear()

    @staticmethod
    def constrain_center(
        center,
        radius,
        frame_width,
        frame_height
    ):

        # Keep the entire globe and glow on screen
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

    def update(
        self,
        hands,
        globe,
        frame_width,
        frame_height,
        dt
    ):

        dt = min(max(dt, 0.0), 0.1)

        # Calculate pinch information
        pinch_data = [
            self.get_pinch_data(hand)
            for hand in hands
        ]

        detected_labels = {
            pinch["label"]
            for pinch in pinch_data
        }

        # Remove stale pinch states
        for label in list(self.pinch_states):

            if (
                label not in detected_labels
                and label != self.active_hand
            ):

                del self.pinch_states[label]

        # Movement is allowed only after creation
        if globe.state.value != "ACTIVE":

            self.release()

            return

        if not globe.visible:

            self.release()

            return

        # Require release before a new grab
        if not self.ready_to_grab:

            if (
                pinch_data
                and not any(
                    pinch["pinching"]
                    for pinch in pinch_data
                )
            ):

                self.ready_to_grab = True

            return

        # -------------------------------------
        # STATE 1: WAITING FOR GRAB
        # -------------------------------------
        if not self.grabbed:

            # Reserve two-hand gestures
            # for future scaling functionality
            if len(pinch_data) != 1:

                return

            pinch = pinch_data[0]

            if not pinch["just_pinched"]:

                return

            inside = self.is_inside_globe(
                pinch["center"],
                globe.center,
                globe.radius
            )

            if inside:

                self.start_grab(
                    pinch,
                    globe
                )

            return

        # -------------------------------------
        # STATE 2: EARTH IS GRABBED
        # -------------------------------------

        active_pinch = next(
            (
                pinch
                for pinch in pinch_data
                if pinch["label"] == self.active_hand
            ),
            None
        )

        # Pause dragging during tracking loss
        if active_pinch is None:

            self.release_timer += dt

            if (
                self.release_timer
                >= self.release_grace_time
            ):

                self.release()

            return

        # Intentional release
        if not active_pinch["pinching"]:

            self.release()

            return

        self.release_timer = 0.0

        self.pinch_center = (
            active_pinch["center"].copy()
        )

        # Calculate target Earth position
        target_center = (
            self.pinch_center
            + self.grab_offset
        )

        # Prevent Earth from leaving the screen
        target_center = self.constrain_center(
            target_center,
            globe.radius,
            frame_width,
            frame_height
        )

        # Smooth movement
        alpha = self.smoothing_factor(
            self.position_response,
            dt
        )

        globe.center += (
            target_center - globe.center
        ) * alpha

        # Final boundary protection
        globe.center = self.constrain_center(
            globe.center,
            globe.radius,
            frame_width,
            frame_height
        )

    def get_instruction(self):

        if self.grabbed:

            return "Move hand | Release pinch to drop"

        if not self.ready_to_grab:

            return "Open your fingers before grabbing"

        return "Pinch inside Earth to grab and move"
