
import math

from core.transformations import GlobeState
from core.gesture_recognition import GestureRecognizer


class InertiaController:

    def __init__(self):

        # ==================================
        # 1. INERTIA STATE
        # ==================================

        self.spinning = False

        self.velocity_x = 0.0

        self.velocity_y = 0.0


        # ==================================
        # 2. PHYSICS SETTINGS
        # ==================================

        self.friction = 0.65

        self.minimum_speed = 5.0

        self.maximum_speed = 720.0

        self.swipe_threshold = 120.0

        self.initial_speed = 0.0

        self.elapsed_time = 0.0

        self.saved_auto_rotate = None


        # ==================================
        # 3. V SIGN RECOGNITION
        # ==================================

        self.recognizer = GestureRecognizer()

        self.activation_hold_time = 0.30

        self.activation_timer = 0.0

        self.activation_speed = 300.0

        self.hit_tolerance = 1.50

        self.ready_to_spin = False

        self.gesture_locked = False

        self.active_hand = None

        self.activation_point = None


    # ======================================
    # 4. CALCULATE ANGULAR SPEED
    # ======================================

    def get_speed(self):

        return math.hypot(
            self.velocity_x,
            self.velocity_y
        )


    # ======================================
    # 5. START INERTIAL SPINNING
    # ======================================

    def start(
        self,
        globe,
        velocity_x,
        velocity_y
    ):

        if globe.state != GlobeState.ACTIVE:

            return False

        if not globe.visible:

            return False

        velocity_x = float(velocity_x)

        velocity_y = float(velocity_y)

        if not (

            math.isfinite(velocity_x)

            and math.isfinite(velocity_y)

        ):

            return False

        speed = math.hypot(
            velocity_x,
            velocity_y
        )

        if speed < self.swipe_threshold:

            return False


        # Limit maximum angular velocity

        if speed > self.maximum_speed:

            scale = (
                self.maximum_speed / speed
            )

            velocity_x *= scale

            velocity_y *= scale


        # Preserve previous auto rotation

        if not self.spinning:

            self.saved_auto_rotate = (
                globe.auto_rotate
            )


        # Disable automatic rotation

        globe.auto_rotate = False


        # Initialize inertia state

        self.velocity_x = velocity_x

        self.velocity_y = velocity_y

        self.initial_speed = self.get_speed()

        self.elapsed_time = 0.0

        self.spinning = True

        print(
            f"Inertia activated: "
            f"{self.initial_speed:.1f} deg/s"
        )

        return True


    # ======================================
    # 6. GET V SIGN CENTER
    # ======================================

    def get_v_sign_center(
        self,
        gesture
    ):

        landmarks = gesture["landmarks"]

        index_tip = landmarks[8]

        middle_tip = landmarks[12]

        center_x = (

            index_tip["x"]

            + middle_tip["x"]

        ) / 2.0

        center_y = (

            index_tip["y"]

            + middle_tip["y"]

        ) / 2.0

        return (
            center_x,
            center_y
        )


    # ======================================
    # 7. CHECK V SIGN LOCATION
    # ======================================

    def valid_activation_gesture(
        self,
        gesture,
        globe
    ):

        if gesture["gesture"] != "V_SIGN":

            return False

        point = self.get_v_sign_center(
            gesture
        )

        center_x, center_y = point

        if not (

            math.isfinite(center_x)

            and math.isfinite(center_y)

        ):

            return False

        globe_x = float(globe.center[0])

        globe_y = float(globe.center[1])

        radius = float(globe.radius)

        if not (

            math.isfinite(globe_x)

            and math.isfinite(globe_y)

            and math.isfinite(radius)

        ):

            return False

        if radius <= 0:

            return False

        distance = math.hypot(
            center_x - globe_x,
            center_y - globe_y
        )

        allowed_distance = (

            radius * self.hit_tolerance

        )

        if distance > allowed_distance:

            return False

        self.activation_point = point

        return True


    # ======================================
    # 8. CANCEL PENDING ACTIVATION
    # ======================================

    def cancel_activation(self):

        self.activation_timer = 0.0

        self.ready_to_spin = False

        self.active_hand = None

        self.activation_point = None


    # ======================================
    # 9. UPDATE V SIGN ACTIVATION
    # ======================================

    def update_activation(
        self,
        hands,
        globe,
        dt,
        blocked=False
    ):

        dt = float(dt)

        if not math.isfinite(dt):

            self.cancel_activation()

            return False

        if dt <= 0:

            return False

        dt = min(dt, 0.1)


        # Earth must already exist

        if (

            globe.state != GlobeState.ACTIVE

            or not globe.visible

        ):

            self.cancel_activation()

            self.gesture_locked = False

            self.recognizer.pinch_states.clear()

            return False


        # Recognize current gestures

        gestures = self.recognizer.recognize(
            hands
        )

        v_signs = [

            gesture

            for gesture in gestures

            if gesture["gesture"] == "V_SIGN"

        ]


        # Unlock only after releasing V sign

        if not v_signs:

            self.gesture_locked = False

            self.cancel_activation()

            return False


        # Prevent repeated activation

        if self.gesture_locked:

            self.cancel_activation()

            return False


        # Do not interrupt other interactions

        if blocked or self.spinning:

            self.cancel_activation()

            return False


        # Exactly one hand is required

        if len(gestures) != 1:

            self.cancel_activation()

            return False

        gesture = gestures[0]


        # V sign must be near Earth

        if not self.valid_activation_gesture(
            gesture,
            globe
        ):

            self.cancel_activation()

            return False


        # Restart timer if active hand changes

        if self.active_hand != gesture["label"]:

            self.activation_timer = 0.0

            self.active_hand = gesture["label"]


        # Accumulate gesture hold duration

        self.ready_to_spin = True

        self.activation_timer += dt


        # Wait until hold duration is reached

        if (

            self.activation_timer

            < self.activation_hold_time

        ):

            return False


        # Start horizontal inertial rotation

        activated = self.start(
            globe=globe,
            velocity_x=0.0,
            velocity_y=self.activation_speed
        )

        if activated:

            self.gesture_locked = True

            self.cancel_activation()

            print("V sign spinning activated")

            return True

        self.cancel_activation()

        return False


    # ======================================
    # 10. GET ACTIVATION PROGRESS
    # ======================================

    def get_activation_progress(self):

        if not self.ready_to_spin:

            return 0.0

        return max(
            0.0,
            min(
                1.0,
                self.activation_timer
                / self.activation_hold_time
            )
        )


    # ======================================
    # 11. UPDATE INERTIAL PHYSICS
    # ======================================

    def update(
        self,
        globe,
        dt,
        blocked=False
    ):

        if not self.spinning:

            return

        if blocked:

            self.stop(
                globe,
                reason="Manual interaction"
            )

            return

        if (

            globe.state != GlobeState.ACTIVE

            or not globe.visible

        ):

            self.reset(globe)

            return

        dt = float(dt)

        if not math.isfinite(dt):

            return

        if dt <= 0:

            return

        dt = min(dt, 0.1)


        # Calculate exponential friction

        damping = self.friction ** dt


        # Integrate angular velocity

        rotation_factor = (

            (damping - 1.0)

            / math.log(self.friction)

        )


        # Update Earth orientation

        globe.angle_x = (

            globe.angle_x

            + self.velocity_x * rotation_factor

        ) % 360.0

        globe.angle_y = (

            globe.angle_y

            + self.velocity_y * rotation_factor

        ) % 360.0


        # Reduce angular velocity

        self.velocity_x *= damping

        self.velocity_y *= damping

        self.elapsed_time += dt


        # Stop when angular speed is too low

        if self.get_speed() <= self.minimum_speed:

            self.stop(
                globe,
                reason="Friction"
            )


    # ======================================
    # 12. STOP INERTIAL SPINNING
    # ======================================

    def stop(
        self,
        globe,
        reason="Manual stop",
        restore_auto_rotate=True
    ):

        was_spinning = self.spinning

        if was_spinning:

            if restore_auto_rotate:

                if self.saved_auto_rotate is not None:

                    globe.auto_rotate = (
                        self.saved_auto_rotate
                    )

            else:

                globe.auto_rotate = False


        # Clear angular velocity

        self.spinning = False

        self.velocity_x = 0.0

        self.velocity_y = 0.0

        self.saved_auto_rotate = None

        self.cancel_activation()

        if was_spinning:

            print(
                f"Inertia stopped: {reason}"
            )


    # ======================================
    # 13. CATCH EARTH
    # ======================================

    def catch(self, globe):

        if not self.spinning:

            return False

        self.stop(
            globe,
            reason="Earth caught",
            restore_auto_rotate=False
        )

        return True


    # ======================================
    # 14. GET REMAINING SPEED PERCENTAGE
    # ======================================

    def get_speed_percentage(self):

        if self.initial_speed <= 0:

            return 0.0

        percentage = (

            self.get_speed()

            / self.initial_speed

        ) * 100.0

        return max(
            0.0,
            min(100.0, percentage)
        )


    # ======================================
    # 15. RESET CONTROLLER
    # ======================================

    def reset(self, globe):

        self.stop(
            globe,
            reason="Reset"
        )

        self.initial_speed = 0.0

        self.elapsed_time = 0.0

        self.gesture_locked = False

        self.cancel_activation()

        self.recognizer.pinch_states.clear()


    # ======================================
    # 16. USER INSTRUCTIONS
    # ======================================

    def get_instruction(self):

        if self.spinning:

            return (
                "Earth spinning - "
                "Use both hands to catch"
            )

        if self.ready_to_spin:

            return "Hold V sign to start spinning"

        if self.gesture_locked:

            return "Release V sign before spinning again"

        return "Show V sign near Earth to start spinning"
