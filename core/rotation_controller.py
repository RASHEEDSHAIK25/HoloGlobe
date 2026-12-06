
import math
import numpy as np

from core.transformations import GlobeState
from core.gesture_recognition import GestureRecognizer


class RotationController:

    # ======================================
    # 1. INITIALIZATION
    # ======================================

    def __init__(self):

        self.rotating = False

        self.active_hand = None

        self.previous_point = None
        self.finger_point = None

        # Rotation settings

        self.sensitivity = 1.5

        self.hit_tolerance = 1.10

        self.dead_zone = 1.5

        self.max_frame_movement = 100.0

        # Gesture recognition

        self.recognizer = GestureRecognizer()

        # Current angular velocity

        self.angular_velocity_x = 0.0
        self.angular_velocity_y = 0.0

        # Angular velocity at release

        self.release_velocity_x = 0.0
        self.release_velocity_y = 0.0

        # Velocity smoothing

        self.velocity_response = 12.0

        # Swipe detection

        self.swipe_threshold = 120.0

        self.swipe_detected = False

        self.swipe_pending = False

        # Release information

        self.release_reason = None

        self.intentional_release = False

        # Automatic rotation setting

        self.saved_auto_rotate = None


    # ======================================
    # 2. CLEAR SWIPE DATA
    # ======================================

    def clear_swipe(self):

        self.release_velocity_x = 0.0
        self.release_velocity_y = 0.0

        self.swipe_detected = False

        self.swipe_pending = False


    # ======================================
    # 3. START MANUAL ROTATION
    # ======================================

    def start_rotation(self, gesture, globe):

        self.rotating = True

        self.active_hand = gesture["label"]

        fingertip = gesture["landmarks"][8]

        self.finger_point = np.array(
            [
                fingertip["x"],
                fingertip["y"]
            ],
            dtype=np.float32
        )

        self.previous_point = (
            self.finger_point.copy()
        )

        # Reset angular velocity

        self.angular_velocity_x = 0.0
        self.angular_velocity_y = 0.0

        self.clear_swipe()

        self.release_reason = None

        self.intentional_release = False

        # Temporarily disable auto rotation

        self.saved_auto_rotate = (
            globe.auto_rotate
        )

        globe.auto_rotate = False

        print("Rotation activated")


    # ======================================
    # 4. RELEASE MANUAL ROTATION
    # ======================================

    def release(
        self,
        globe,
        intentional=True,
        reason="Gesture released"
    ):

        if not self.rotating:

            return

        self.clear_swipe()

        self.release_reason = reason

        self.intentional_release = intentional

        # Only intentional releases can
        # generate an inertial swipe

        if intentional:

            self.release_velocity_x = (
                self.angular_velocity_x
            )

            self.release_velocity_y = (
                self.angular_velocity_y
            )

            speed = math.hypot(
                self.release_velocity_x,
                self.release_velocity_y
            )

            self.swipe_detected = (

                math.isfinite(speed)

                and speed >= self.swipe_threshold

            )

            self.swipe_pending = (
                self.swipe_detected
            )

            if self.swipe_detected:

                print(
                    f"Fast swipe detected: "
                    f"{speed:.1f} deg/s"
                )

        # Restore automatic rotation setting

        if self.saved_auto_rotate is not None:

            globe.auto_rotate = (
                self.saved_auto_rotate
            )

        # Clear manual rotation state

        self.rotating = False

        self.active_hand = None

        self.previous_point = None
        self.finger_point = None

        self.angular_velocity_x = 0.0
        self.angular_velocity_y = 0.0

        self.saved_auto_rotate = None

        print(f"Rotation released: {reason}")


    # ======================================
    # 5. CANCEL ROTATION
    # ======================================

    def cancel(
        self,
        globe,
        reason="Rotation cancelled"
    ):

        if self.rotating:

            self.release(
                globe,
                intentional=False,
                reason=reason
            )

        self.clear_swipe()

        self.intentional_release = False

        self.release_reason = reason


    # ======================================
    # 6. TRANSFER SWIPE VELOCITY
    # ======================================

    def consume_swipe(self):

        # No valid swipe available

        if not self.swipe_pending:

            return None

        # Store the release velocity

        velocity = (

            self.release_velocity_x,

            self.release_velocity_y

        )

        # Prevent the same swipe from
        # activating inertia again

        self.clear_swipe()

        return velocity


    # ======================================
    # 7. RESET CONTROLLER
    # ======================================

    def reset(self, globe):

        self.cancel(
            globe,
            reason="Reset"
        )

        self.release_reason = None

        self.recognizer.pinch_states.clear()


    # ======================================
    # 8. UPDATE MANUAL ROTATION
    # ======================================

    def update(
        self,
        hands,
        globe,
        dt,
        blocked=False
    ):

        # ----------------------------------
        # A. CHECK INTERACTION PRIORITY
        # ----------------------------------

        if blocked:

            self.cancel(
                globe,
                reason="Another interaction active"
            )

            self.recognizer.pinch_states.clear()

            return


        # ----------------------------------
        # B. CHECK EARTH STATE
        # ----------------------------------

        if (
            globe.state != GlobeState.ACTIVE
            or not globe.visible
        ):

            self.reset(globe)

            return


        # ----------------------------------
        # C. RECOGNIZE HAND GESTURES
        # ----------------------------------

        gestures = self.recognizer.recognize(
            hands
        )


        # ----------------------------------
        # D. HANDLE TRACKING LOSS
        # ----------------------------------

        if len(gestures) == 0:

            self.cancel(
                globe,
                reason="Hand tracking lost"
            )

            return


        # ----------------------------------
        # E. HANDLE MULTIPLE HANDS
        # ----------------------------------

        if len(gestures) != 1:

            self.cancel(
                globe,
                reason="Multiple hands detected"
            )

            return

        gesture = gestures[0]


        # ----------------------------------
        # F. CHECK ACTIVE HAND
        # ----------------------------------

        if self.rotating:

            if gesture["label"] != self.active_hand:

                self.cancel(
                    globe,
                    reason="Active hand changed"
                )

                return


        # ----------------------------------
        # G. CHECK RELEASE GESTURE
        # ----------------------------------

        if gesture["gesture"] != "POINTING":

            if self.rotating:

                # A closed fist or open palm
                # represents intentional release

                if gesture["gesture"] in (
                    "CLOSED FIST",
                    "OPEN PALM"
                ):

                    self.release(
                        globe,
                        intentional=True,
                        reason="Intentional release"
                    )

                else:

                    # Pinch or uncertain gestures
                    # must not trigger inertia

                    self.cancel(
                        globe,
                        reason="Gesture changed"
                    )

            return


        # ----------------------------------
        # H. GET INDEX FINGERTIP
        # ----------------------------------

        fingertip = gesture["landmarks"][8]

        current_point = np.array(
            [
                fingertip["x"],
                fingertip["y"]
            ],
            dtype=np.float32
        )

        if not np.all(
            np.isfinite(current_point)
        ):

            self.cancel(
                globe,
                reason="Invalid fingertip coordinates"
            )

            return


        # ----------------------------------
        # I. ACTIVATE ROTATION
        # ----------------------------------

        if not self.rotating:

            distance = np.linalg.norm(

                current_point - globe.center

            )

            if distance <= (

                globe.radius * self.hit_tolerance

            ):

                self.start_rotation(
                    gesture,
                    globe
                )

            return


        # ----------------------------------
        # J. CALCULATE FINGER MOVEMENT
        # ----------------------------------

        delta = (

            current_point - self.previous_point

        )

        self.previous_point = (
            current_point.copy()
        )

        self.finger_point = (
            current_point.copy()
        )

        movement = np.linalg.norm(delta)


        # ----------------------------------
        # K. REJECT TRACKING JUMPS
        # ----------------------------------

        if movement > self.max_frame_movement:

            self.angular_velocity_x = 0.0

            self.angular_velocity_y = 0.0

            return


        # ----------------------------------
        # L. APPLY DEAD ZONE
        # ----------------------------------

        if movement < self.dead_zone:

            delta[:] = 0.0

        dx = float(delta[0])

        dy = float(delta[1])


        # ----------------------------------
        # M. VALIDATE FRAME TIMING
        # ----------------------------------

        dt = float(dt)

        if not math.isfinite(dt) or dt <= 0:

            self.angular_velocity_x = 0.0

            self.angular_velocity_y = 0.0

            return

        dt = max(
            0.001,
            min(dt, 0.1)
        )


        # ----------------------------------
        # N. CALCULATE ROTATION ANGLES
        # ----------------------------------

        radius = max(
            float(globe.radius),
            1.0
        )

        rotation_y = math.degrees(

            dx / radius * self.sensitivity

        )

        rotation_x = math.degrees(

            dy / radius * self.sensitivity

        )


        # ----------------------------------
        # O. UPDATE EARTH ORIENTATION
        # ----------------------------------

        globe.angle_x = (

            globe.angle_x + rotation_x

        ) % 360.0

        globe.angle_y = (

            globe.angle_y + rotation_y

        ) % 360.0


        # ----------------------------------
        # P. CALCULATE ANGULAR VELOCITY
        # ----------------------------------

        target_velocity_x = rotation_x / dt

        target_velocity_y = rotation_y / dt


        # ----------------------------------
        # Q. SMOOTH ANGULAR VELOCITY
        # ----------------------------------

        alpha = 1.0 - math.exp(

            -self.velocity_response * dt

        )

        self.angular_velocity_x += (

            target_velocity_x
            - self.angular_velocity_x

        ) * alpha

        self.angular_velocity_y += (

            target_velocity_y
            - self.angular_velocity_y

        ) * alpha


    # ======================================
    # 9. USER INSTRUCTIONS
    # ======================================

    def get_instruction(self):

        if self.rotating:

            return "Move index finger to rotate Earth"

        return "Point at Earth to rotate"
