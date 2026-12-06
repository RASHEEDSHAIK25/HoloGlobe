
import unittest
import math
import numpy as np

from unittest.mock import patch

from core.transformations import GlobeState
from core.inertia_controller import InertiaController


# --------------------------------------------------
# Mock Globe
# --------------------------------------------------

class MockGlobe:

    def __init__(self):
        self.state = GlobeState.ACTIVE
        self.visible = True

        self.center = np.array(
            [640.0, 360.0],
            dtype=np.float32
        )

        self.radius = 150.0

        self.angle_x = 0.0
        self.angle_y = 0.0

        self.auto_rotate = False

    def get_center(self):
        return tuple(map(int, self.center))

    def get_radius(self):
        return int(self.radius)


# --------------------------------------------------
# Simulated Gesture
# --------------------------------------------------

def create_gesture(
    x=640,
    y=360,
    gesture="V_SIGN",
    label="Right"
):

    landmarks = [
        {
            "x": float(x),
            "y": float(y),
            "z": 0.0
        }
        for _ in range(21)
    ]

    landmarks[8]["x"] = float(x - 15)
    landmarks[12]["x"] = float(x + 15)

    return {
        "label": label,
        "gesture": gesture,
        "landmarks": landmarks
    }


# --------------------------------------------------
# Inertia Unit Tests
# --------------------------------------------------

class TestInertiaController(unittest.TestCase):

    def setUp(self):
        self.globe = MockGlobe()
        self.inertia = InertiaController()
        self.dt = 0.05

    # Simulate recognized gestures
    def simulate(
        self,
        gestures,
        frames=1,
        blocked=False
    ):

        activated = False

        with patch.object(
            self.inertia.recognizer,
            "recognize",
            return_value=gestures
        ):

            for _ in range(frames):

                result = self.inertia.update_activation(
                    hands=gestures,
                    globe=self.globe,
                    dt=self.dt,
                    blocked=blocked
                )

                activated = activated or result

        return activated

    # Activate spinning using V sign
    def activate_spin(self):

        return self.simulate(
            [create_gesture()],
            frames=6
        )

    # ----------------------------------------------
    # Test 1: Initial state
    # ----------------------------------------------

    def test_initial_state(self):

        self.assertFalse(self.inertia.spinning)
        self.assertFalse(self.inertia.gesture_locked)
        self.assertFalse(self.inertia.ready_to_spin)

        self.assertEqual(self.inertia.get_speed(), 0)

    # ----------------------------------------------
    # Test 2: V sign activation
    # ----------------------------------------------

    def test_v_sign_activation(self):

        activated = self.activate_spin()

        self.assertTrue(activated)
        self.assertTrue(self.inertia.spinning)

        self.assertAlmostEqual(
            self.inertia.get_speed(),
            300.0
        )

    # ----------------------------------------------
    # Test 3: Activation threshold
    # ----------------------------------------------

    def test_activation_threshold(self):

        # 5 frames x 0.05 = 0.25 seconds
        activated = self.simulate(
            [create_gesture()],
            frames=5
        )

        self.assertFalse(activated)
        self.assertFalse(self.inertia.spinning)

        # Additional frame reaches 0.30 seconds
        activated = self.simulate(
            [create_gesture()],
            frames=1
        )

        self.assertTrue(activated)
        self.assertTrue(self.inertia.spinning)

    # ----------------------------------------------
    # Test 4: V sign outside activation zone
    # ----------------------------------------------

    def test_outside_activation_zone(self):

        gesture = create_gesture(
            x=100,
            y=100
        )

        self.simulate([gesture], frames=10)

        self.assertFalse(self.inertia.spinning)

    # ----------------------------------------------
    # Test 5: Invalid gesture rejection
    # ----------------------------------------------

    def test_invalid_gestures(self):

        invalid_gestures = [
            "OPEN PALM",
            "CLOSED FIST",
            "POINTING",
            "PINCH",
            "NEUTRAL"
        ]

        for gesture_name in invalid_gestures:

            with self.subTest(gesture=gesture_name):

                gesture = create_gesture(
                    gesture=gesture_name
                )

                self.simulate(
                    [gesture],
                    frames=10
                )

                self.assertFalse(
                    self.inertia.spinning
                )

    # ----------------------------------------------
    # Test 6: Multiple hands rejection
    # ----------------------------------------------

    def test_multiple_hands_rejected(self):

        gestures = [
            create_gesture(
                x=600,
                label="Left"
            ),
            create_gesture(
                x=680,
                label="Right"
            )
        ]

        self.simulate(gestures, frames=10)

        self.assertFalse(self.inertia.spinning)

    # ----------------------------------------------
    # Test 7: Blocked activation
    # ----------------------------------------------

    def test_blocked_activation(self):

        self.simulate(
            [create_gesture()],
            frames=10,
            blocked=True
        )

        self.assertFalse(self.inertia.spinning)

    # ----------------------------------------------
    # Test 8: Activation progress
    # ----------------------------------------------

    def test_activation_progress(self):

        # 3 frames x 0.05 = 0.15 seconds
        self.simulate(
            [create_gesture()],
            frames=3
        )

        self.assertTrue(
            self.inertia.ready_to_spin
        )

        self.assertAlmostEqual(
            self.inertia.get_activation_progress(),
            0.5,
            places=5
        )

    # ----------------------------------------------
    # Test 9: Rotation angle changes
    # ----------------------------------------------

    def test_rotation_angle_changes(self):

        self.activate_spin()

        initial_angle = self.globe.angle_y

        self.inertia.update(
            globe=self.globe,
            dt=0.1
        )

        self.assertNotEqual(
            self.globe.angle_y,
            initial_angle
        )

        self.assertEqual(
            self.globe.angle_x,
            0.0
        )

    # ----------------------------------------------
    # Test 10: Friction calculation
    # ----------------------------------------------

    def test_friction_calculation(self):

        self.activate_spin()

        # Simulate exactly one second
        for _ in range(10):

            self.inertia.update(
                globe=self.globe,
                dt=0.1
            )

        expected_speed = 300.0 * 0.65

        self.assertAlmostEqual(
            self.inertia.get_speed(),
            expected_speed,
            places=5
        )

    # ----------------------------------------------
    # Test 11: Natural stopping
    # ----------------------------------------------

    def test_natural_stopping(self):

        self.activate_spin()

        # Simulate 12 seconds
        for _ in range(120):

            self.inertia.update(
                globe=self.globe,
                dt=0.1
            )

        self.assertFalse(self.inertia.spinning)
        self.assertEqual(self.inertia.get_speed(), 0)

    # ----------------------------------------------
    # Test 12: Maximum speed restriction
    # ----------------------------------------------

    def test_maximum_speed(self):

        activated = self.inertia.start(
            self.globe,
            velocity_x=1000.0,
            velocity_y=1000.0
        )

        self.assertTrue(activated)

        self.assertAlmostEqual(
            self.inertia.get_speed(),
            720.0,
            places=5
        )

    # ----------------------------------------------
    # Test 13: Minimum starting speed
    # ----------------------------------------------

    def test_minimum_starting_speed(self):

        activated = self.inertia.start(
            self.globe,
            velocity_x=20.0,
            velocity_y=20.0
        )

        self.assertFalse(activated)
        self.assertFalse(self.inertia.spinning)

    # ----------------------------------------------
    # Test 14: Gesture locking
    # ----------------------------------------------

    def test_gesture_locking(self):

        self.activate_spin()

        self.assertTrue(
            self.inertia.gesture_locked
        )

        # Stop naturally
        for _ in range(120):

            self.inertia.update(
                globe=self.globe,
                dt=0.1
            )

        # Continue holding the V sign
        activated = self.simulate(
            [create_gesture()],
            frames=20
        )

        self.assertFalse(activated)
        self.assertFalse(self.inertia.spinning)

    # ----------------------------------------------
    # Test 15: Release and reactivate
    # ----------------------------------------------

    def test_release_and_reactivate(self):

        self.activate_spin()

        self.inertia.stop(
            self.globe,
            reason="Test stop"
        )

        # Release V sign
        self.simulate([], frames=1)

        self.assertFalse(
            self.inertia.gesture_locked
        )

        # Activate again
        activated = self.activate_spin()

        self.assertTrue(activated)
        self.assertTrue(self.inertia.spinning)

    # ----------------------------------------------
    # Test 16: Interaction conflict
    # ----------------------------------------------

    def test_interaction_conflict(self):

        self.activate_spin()

        self.inertia.update(
            globe=self.globe,
            dt=0.1,
            blocked=True
        )

        self.assertFalse(self.inertia.spinning)
        self.assertEqual(self.inertia.get_speed(), 0)

    # ----------------------------------------------
    # Test 17: Auto rotation restoration
    # ----------------------------------------------

    def test_auto_rotation_restoration(self):

        self.globe.auto_rotate = True

        self.activate_spin()

        self.assertFalse(
            self.globe.auto_rotate
        )

        self.inertia.stop(
            self.globe,
            reason="Test stop"
        )

        self.assertTrue(
            self.globe.auto_rotate
        )

    # ----------------------------------------------
    # Test 18: Catch disables auto rotation
    # ----------------------------------------------

    def test_catch_disables_auto_rotation(self):

        self.globe.auto_rotate = True

        self.activate_spin()

        caught = self.inertia.catch(self.globe)

        self.assertTrue(caught)
        self.assertFalse(self.inertia.spinning)
        self.assertFalse(self.globe.auto_rotate)
        self.assertEqual(self.inertia.get_speed(), 0)

    # ----------------------------------------------
    # Test 19: Position and size unchanged
    # ----------------------------------------------

    def test_position_and_size_unchanged(self):

        initial_center = self.globe.center.copy()
        initial_radius = self.globe.radius

        self.activate_spin()

        for _ in range(20):

            self.inertia.update(
                globe=self.globe,
                dt=0.1
            )

        np.testing.assert_array_equal(
            self.globe.center,
            initial_center
        )

        self.assertEqual(
            self.globe.radius,
            initial_radius
        )

    # ----------------------------------------------
    # Test 20: Invalid delta time
    # ----------------------------------------------

    def test_invalid_delta_time(self):

        self.activate_spin()

        initial_speed = self.inertia.get_speed()
        initial_angle = self.globe.angle_y

        for invalid_dt in [
            0,
            -1,
            float("nan"),
            float("inf")
        ]:

            self.inertia.update(
                globe=self.globe,
                dt=invalid_dt
            )

        self.assertEqual(
            self.inertia.get_speed(),
            initial_speed
        )

        self.assertEqual(
            self.globe.angle_y,
            initial_angle
        )

    # ----------------------------------------------
    # Test 21: Invisible Earth rejection
    # ----------------------------------------------

    def test_invisible_earth_rejection(self):

        self.globe.visible = False

        activated = self.activate_spin()

        self.assertFalse(activated)
        self.assertFalse(self.inertia.spinning)

    # ----------------------------------------------
    # Test 22: Speed percentage
    # ----------------------------------------------

    def test_speed_percentage(self):

        self.activate_spin()

        self.assertAlmostEqual(
            self.inertia.get_speed_percentage(),
            100.0
        )

        for _ in range(10):

            self.inertia.update(
                globe=self.globe,
                dt=0.1
            )

        self.assertAlmostEqual(
            self.inertia.get_speed_percentage(),
            65.0,
            places=5
        )

    # ----------------------------------------------
    # Test 23: Reset behavior
    # ----------------------------------------------

    def test_reset_behavior(self):

        self.activate_spin()

        self.inertia.reset(self.globe)

        self.assertFalse(self.inertia.spinning)
        self.assertFalse(self.inertia.gesture_locked)
        self.assertFalse(self.inertia.ready_to_spin)

        self.assertEqual(self.inertia.get_speed(), 0)
        self.assertEqual(self.inertia.elapsed_time, 0)
        self.assertEqual(self.inertia.initial_speed, 0)
        self.assertEqual(self.inertia.activation_timer, 0)


# --------------------------------------------------
# Run Tests
# --------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
