
import cv2
import time
import math

from core.hand_tracking import HandTracker
from core.gesture_recognition import GestureRecognizer
from core.globe_renderer import GlobeRenderer
from core.transformations import GlobeController, GlobeState
from core.movement_controller import MovementController
from core.scaling_controller import ScalingController
from core.rotation_controller import RotationController
from core.inertia_controller import InertiaController
from core.catching_controller import CatchingController
from core.ui_renderer import UIRenderer


# ==========================================
# INITIALIZE MODULES
# ==========================================

tracker = HandTracker()
recognizer = GestureRecognizer()
renderer = GlobeRenderer(resolution=400)

controller = GlobeController()
movement = MovementController()
scaling = ScalingController()
rotation = RotationController()
inertia = InertiaController()
catching = CatchingController()

ui = UIRenderer()


# ==========================================
# CAMERA CONFIGURATION
# ==========================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    cap.release()
    tracker.close()
    raise SystemExit("Unable to open webcam")


# ==========================================
# APPLICATION SETTINGS
# ==========================================

start_time = time.perf_counter()
previous_time = start_time

smoothed_fps = 0.0
show_landmarks = True

last_timestamp = -1


# ==========================================
# APPLICATION MODE
# ==========================================

def get_current_mode():

    if controller.state != GlobeState.ACTIVE:
        return "CREATION"

    if scaling.scaling:
        return "SCALING"

    if scaling.activation_timer > 0:
        return "SCALE READY"

    if movement.grabbed:
        return "MOVING"

    if rotation.rotating:
        return "ROTATING"

    if catching.caught:
        return "CAUGHT"

    if catching.catching:
        return "CATCHING"

    if inertia.spinning:
        return "SPINNING"

    if inertia.ready_to_spin:
        return "SPIN READY"

    return "FREE"


# ==========================================
# GESTURE INSTRUCTIONS
# ==========================================

def get_current_instruction():

    if controller.state != GlobeState.ACTIVE:
        return controller.get_instruction()

    if scaling.scaling:
        return scaling.get_instruction()

    if scaling.activation_timer > 0:
        return "Hold both pinches to activate scaling"

    if movement.grabbed:
        return movement.get_instruction()

    if rotation.rotating:
        return "Move index finger to rotate Earth"

    if catching.caught or catching.catching:
        return catching.get_instruction()

    if inertia.spinning:
        return "Place both open palms beside Earth"

    if inertia.ready_to_spin:
        return "Hold V sign to start spinning"

    if inertia.gesture_locked:
        return "Release V sign before spinning again"

    return (
        "Pinch: Move | Double pinch: Scale | "
        "Point: Rotate | V sign: Spin"
    )


# ==========================================
# LIGHTWEIGHT VISUAL FEEDBACK
# ==========================================

def draw_progress(frame, center, radius, progress, color):

    radius = max(1, int(radius))
    progress = max(0.0, min(1.0, progress))

    cv2.circle(
        frame,
        center,
        radius,
        (80, 80, 80),
        1
    )

    cv2.ellipse(
        frame,
        center,
        (radius, radius),
        -90,
        0,
        int(progress * 360),
        color,
        3,
        cv2.LINE_AA
    )


def draw_connection(frame, point, center, color):

    point = tuple(map(int, point))

    cv2.line(
        frame,
        point,
        center,
        color,
        1,
        cv2.LINE_AA
    )

    cv2.circle(
        frame,
        point,
        8,
        color,
        2
    )


def draw_interaction_feedback(frame):

    center = controller.get_center()
    radius = controller.get_radius()

    mode = get_current_mode()
    color = ui.get_mode_color(mode)

    # Earth creation feedback
    if controller.state == GlobeState.ARMED:

        cv2.circle(
            frame, center, 18, ui.cyan, 2
        )

        cv2.circle(
            frame, center, 5, ui.white, -1
        )

        return

    if controller.state == GlobeState.CREATING:

        creation_color = (
            ui.green
            if controller.creation_ready
            else ui.orange
        )

        cv2.circle(
            frame,
            center,
            max(1, int(radius * 1.15)),
            creation_color,
            2
        )

        return

    if not controller.visible:
        return

    if mode == "FREE":
        return

    ring_radius = max(1, int(radius * 1.15))

    # Movement feedback
    if mode == "MOVING":

        cv2.circle(
            frame, center, ring_radius, color, 2
        )

        if movement.pinch_center is not None:
            draw_connection(
                frame,
                movement.pinch_center,
                center,
                color
            )

    # Scaling feedback
    elif mode == "SCALING":

        cv2.circle(
            frame, center, ring_radius, color, 2
        )

        if len(scaling.pinch_points) == 2:

            p1 = tuple(
                map(int, scaling.pinch_points[0])
            )

            p2 = tuple(
                map(int, scaling.pinch_points[1])
            )

            cv2.line(
                frame, p1, p2, color, 2
            )

            cv2.circle(
                frame, p1, 8, color, 2
            )

            cv2.circle(
                frame, p2, 8, color, 2
            )

        ui.text(
            frame,
            f"{scaling.scale_factor:.2f}x",
            (
                center[0] - 30,
                center[1] + radius + 25
            ),
            color,
            0.65
        )

    # Manual rotation feedback
    elif mode == "ROTATING":

        cv2.circle(
            frame, center, ring_radius, color, 2
        )

        inner = max(1, int(radius * 0.30))

        cv2.ellipse(
            frame,
            center,
            (ring_radius, inner),
            0, 0, 360,
            color,
            1
        )

        cv2.ellipse(
            frame,
            center,
            (inner, ring_radius),
            0, 0, 360,
            color,
            1
        )

        if rotation.finger_point is not None:
            draw_connection(
                frame,
                rotation.finger_point,
                center,
                color
            )

    # Spin activation progress
    elif mode == "SPIN READY":

        draw_progress(
            frame,
            center,
            radius * 1.20,
            inertia.get_activation_progress(),
            color
        )

        if inertia.activation_point is not None:
            draw_connection(
                frame,
                inertia.activation_point,
                center,
                color
            )

    # Inertial spinning feedback
    elif mode == "SPINNING":

        draw_progress(
            frame,
            center,
            radius * 1.20,
            inertia.get_speed_percentage() / 100,
            color
        )

        ui.text(
            frame,
            f"{inertia.get_speed():.1f} deg/s",
            (
                center[0] - 65,
                center[1] + radius + 25
            ),
            color,
            0.55
        )

    # Catching progress
    elif mode == "CATCHING":

        draw_progress(
            frame,
            center,
            radius * 1.25,
            catching.get_progress(),
            color
        )

        for palm in catching.palm_points:
            draw_connection(
                frame,
                palm,
                center,
                color
            )

    # Successful catch
    elif mode == "CAUGHT":

        cv2.circle(
            frame,
            center,
            int(radius * 1.20),
            ui.green,
            3
        )

        cv2.circle(
            frame,
            center,
            int(radius * 1.30),
            ui.green,
            1
        )

    # Interaction label
    label = (
        "EARTH CAUGHT!"
        if mode == "CAUGHT"
        else mode
    )

    text_width = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        2
    )[0][0]

    ui.text(
        frame,
        label,
        (
            center[0] - text_width // 2,
            center[1] - radius - 25
        ),
        color,
        0.65,
        2
    )


# ==========================================
# RESET APPLICATION
# ==========================================

def reset_application():

    rotation.reset(controller)
    inertia.reset(controller)
    catching.reset()

    scaling.reset()
    movement.reset()
    controller.reset()

    recognizer.pinch_states.clear()
    renderer.clear_cache()

    print("All controllers reset")


# ==========================================
# MAIN APPLICATION
# ==========================================

print("HoloGlobe AI started")
print("Professional HUD enabled")
print("Optimized Earth renderer enabled")
print("V sign spinning enabled")
print("Two-hand catching enabled")


try:

    while True:

        # 1. Capture camera frame

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]

        current_time = time.perf_counter()

        dt = max(
            current_time - previous_time,
            0.0001
        )

        previous_time = current_time

        timestamp_ms = int(
            (current_time - start_time) * 1000
        )

        timestamp_ms = max(
            timestamp_ms,
            last_timestamp + 1
        )

        last_timestamp = timestamp_ms


        # 2. Hand tracking and gesture recognition

        hands = tracker.detect(
            frame,
            timestamp_ms
        )

        gestures = recognizer.recognize(hands)

        two_hand = recognizer.detect_two_hand_gesture(
            gestures
        )


        # 3. Earth creation

        controller.update(
            two_hand=two_hand,
            frame_width=width,
            frame_height=height,
            dt=dt
        )


        # 4. Earth scaling

        was_scaling = scaling.scaling

        scaling.update(
            hands=hands,
            globe=controller,
            frame_width=width,
            frame_height=height,
            dt=dt
        )

        scaling_has_priority = (
            scaling.scaling
            or was_scaling
            or scaling.activation_timer > 0
        )


        # 5. Earth movement

        if scaling_has_priority:

            movement.reset()

        else:

            movement.update(
                hands=hands,
                globe=controller,
                frame_width=width,
                frame_height=height,
                dt=dt
            )

        manual_transform_active = (
            scaling_has_priority
            or movement.grabbed
        )

        if inertia.spinning and manual_transform_active:

            inertia.stop(
                controller,
                reason="Movement or scaling"
            )


        # 6. Two-hand catching

        caught_this_frame = catching.update(
            hands=hands,
            globe=controller,
            inertia=inertia,
            dt=dt,
            blocked=(
                manual_transform_active
                or rotation.rotating
            )
        )


        # 7. Manual rotation takeover

        if (
            inertia.spinning
            and not manual_transform_active
            and not catching.catching
            and len(gestures) == 1
        ):

            gesture = gestures[0]

            if gesture["gesture"] == "POINTING":

                finger = gesture["landmarks"][8]

                center = controller.get_center()
                radius = controller.get_radius()

                distance = math.hypot(
                    finger["x"] - center[0],
                    finger["y"] - center[1]
                )

                if distance <= radius * rotation.hit_tolerance:

                    inertia.stop(
                        controller,
                        reason="Manual rotation"
                    )


        # 8. Manual Earth rotation

        v_sign_detected = (
            len(gestures) == 1
            and gestures[0]["gesture"] == "V_SIGN"
        )

        rotation_blocked = (
            manual_transform_active
            or catching.catching
            or caught_this_frame
            or inertia.spinning
            or v_sign_detected
        )

        rotation.update(
            hands=hands,
            globe=controller,
            dt=dt,
            blocked=rotation_blocked
        )

        # Fast swipe activation remains disabled
        rotation.consume_swipe()


        # 9. V sign spin activation

        activation_blocked = (
            manual_transform_active
            or rotation.rotating
            or catching.catching
            or catching.caught
            or caught_this_frame
        )

        activated_this_frame = inertia.update_activation(
            hands=hands,
            globe=controller,
            dt=dt,
            blocked=activation_blocked
        )


        # 10. Inertia physics

        if not activated_this_frame:

            inertia.update(
                globe=controller,
                dt=dt,
                blocked=(
                    manual_transform_active
                    or rotation.rotating
                )
            )


        # 11. Earth rendering

        if controller.visible:

            frame = renderer.draw(
                frame=frame,
                center=controller.get_center(),
                radius=controller.get_radius(),
                angle_x=controller.angle_x,
                angle_y=controller.angle_y
            )


        # 12. Hand visualization

        if show_landmarks:

            frame = tracker.draw(
                frame,
                hands
            )

            frame = recognizer.draw(
                frame,
                gestures,
                two_hand
            )


        # 13. Interaction feedback

        draw_interaction_feedback(frame)


        # 14. FPS calculation

        current_fps = 1.0 / dt

        if smoothed_fps == 0:

            smoothed_fps = current_fps

        else:

            smoothed_fps = (
                0.90 * smoothed_fps
                + 0.10 * current_fps
            )


        # 15. Professional lightweight HUD

        frame = ui.draw(
            frame=frame,
            globe=controller,
            renderer=renderer,
            inertia=inertia,
            fps=smoothed_fps,
            hand_count=len(hands),
            mode=get_current_mode(),
            instruction=get_current_instruction()
        )


        # 16. Display application

        cv2.imshow(
            "HoloGlobe AI",
            frame
        )

        key = cv2.waitKey(1) & 0xFF


        # 17. Keyboard controls

        if key == ord("q"):

            break

        elif key == ord("r"):

            reset_application()

        elif key == ord("h"):

            show_landmarks = not show_landmarks

            print(
                f"Hand landmarks: {show_landmarks}"
            )

        elif key == ord(" "):

            interaction_active = (
                rotation.rotating
                or inertia.spinning
                or inertia.ready_to_spin
                or catching.catching
                or scaling.scaling
                or scaling.activation_timer > 0
                or movement.grabbed
            )

            if not interaction_active:

                controller.auto_rotate = (
                    not controller.auto_rotate
                )

                print(
                    f"Auto rotation: {controller.auto_rotate}"
                )


finally:

    cap.release()
    tracker.close()

    cv2.destroyAllWindows()

    print("HoloGlobe AI stopped")
