
import unittest
import numpy as np

from unittest.mock import patch

from core.transformations import GlobeState
from core.inertia_controller import InertiaController
from core.catching_controller import CatchingController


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
# Simulated Hand Gesture
# --------------------------------------------------

def create_gesture(
    x=640,
    y=360,
    gesture="OPEN PALM",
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

    return {
        "label": label,
        "gesture": gesture,
        "landmarks": landmarks
    }


# --------------------------------------------------
# Create Valid Catching Gestures
# --------------------------------------------------

def create_catching_gestures():

    return [
        create_gesture(
            x=520,
            y=360,
            label="Left"
        ),

        create_gesture(
            x=760,
            y=360,
            label="Right"
        )
    ]


# --------------------------------------------------
# Catching Unit Tests
# --------------------------------------------------

class TestCatchingController(unittest.TestCase):

    def setUp(self):

        self.globe = MockGlobe()

        self.inertia = InertiaController()

        self.catching = CatchingController()

        self.dt = 0.05

    # Start real inertia controller
    def activate_spin(self):

        return self.inertia.start(
            self.globe,
            velocity_x=0.0,
            velocity_y=300.0
        )

    # Simulate recognized gestures
    def simulate(
        self,
        gestures,
        frames=1,
        blocked=False
    ):

        caught = False

        with patch.object(
            self.catching.recognizer,
            "recognize",
            return_value=gestures
        ):

            for _ in range(frames):

                result = self.catching.update(
                    hands=gestures,
                    globe=self.globe,
                    inertia=self.inertia,
                    dt=self.dt,
                    blocked=blocked
                )

                caught = caught or result

        return caught

    # ----------------------------------------------
    # Test 1: Initial state
    # ----------------------------------------------

    def test_initial_state(self):

        self.assertFalse(self.catching.catching)
        self.assertFalse(self.catching.caught)

        self.assertEqual(
            self.catching.catch_timer,
            0
        )

        self.assertEqual(
            self.catching.get_progress(),
            0
        )

    # ----------------------------------------------
    # Test 2: Palm center calculation
    # ----------------------------------------------

    def test_palm_center_calculation(self):

        gesture = create_gesture(
            x=520,
            y=360
        )

        center = self.catching.get_palm_center(
            gesture
        )

        np.testing.assert_allclose(
            center,
            [520.0, 360.0]
        )

    # ----------------------------------------------
    # Test 3: Valid catching gesture
    # ----------------------------------------------

    def test_valid_catching_gesture(self):

        gestures = create_catching_gestures()

        valid = self.catching.valid_catching_gesture(
            gestures,
            self.globe
        )

        self.assertTrue(valid)

    # ----------------------------------------------
    # Test 4: Single hand rejection
    # ----------------------------------------------

    def test_single_hand_rejection(self):

        self.activate_spin()

        gestures = [
            create_gesture(
                x=520,
                label="Left"
            )
        ]

        caught = self.simulate(
            gestures,
            frames=10
        )

        self.assertFalse(caught)
        self.assertTrue(self.inertia.spinning)

    # ----------------------------------------------
    # Test 5: No hands rejection
    # ----------------------------------------------

    def test_no_hands_rejection(self):

        self.activate_spin()

        caught = self.simulate(
            [],
            frames=10
        )

        self.assertFalse(caught)
        self.assertTrue(self.inertia.spinning)

    # ----------------------------------------------
    # Test 6: Invalid gesture rejection
    # ----------------------------------------------

    def test_invalid_gestures(self):

        self.activate_spin()

        invalid_gestures = [
            "CLOSED FIST",
            "PINCH",
            "POINTING",
            "V_SIGN",
            "NEUTRAL"
        ]

        for gesture_name in invalid_gestures:

            with self.subTest(
                gesture=gesture_name
            ):

                gestures = [
                    create_gesture(
                        x=520,
                        label="Left"
                    ),

                    create_gesture(
                        x=760,
                        gesture=gesture_name,
                        label="Right"
                    )
                ]

                caught = self.simulate(
                    gestures,
                    frames=10
                )

                self.assertFalse(caught)

                self.assertTrue(
                    self.inertia.spinning
                )

    # ----------------------------------------------
    # Test 7: Duplicate hand label rejection
    # ----------------------------------------------

    def test_duplicate_hand_labels(self):

        gestures = [
            create_gesture(
                x=520,
                label="Right"
            ),

            create_gesture(
                x=760,
                label="Right"
            )
        ]

        valid = self.catching.valid_catching_gesture(
            gestures,
            self.globe
        )

        self.assertFalse(valid)

    # ----------------------------------------------
    # Test 8: Hands too far from Earth
    # ----------------------------------------------

    def test_hands_too_far(self):

        self.activate_spin()

        gestures = [
            create_gesture(
                x=100,
                label="Left"
            ),

            create_gesture(
                x=1180,
                label="Right"
            )
        ]

        caught = self.simulate(
            gestures,
            frames=10
        )

        self.assertFalse(caught)
        self.assertTrue(self.inertia.spinning)

    # ----------------------------------------------
    # Test 9: Both hands on same side
    # ----------------------------------------------

    def test_same_side_rejection(self):

        self.activate_spin()

        gestures = [
            create_gesture(
                x=480,
                label="Left"
            ),

            create_gesture(
                x=570,
                label="Right"
            )
        ]

        caught = self.simulate(
            gestures,
            frames=10
        )

        self.assertFalse(caught)
        self.assertTrue(self.inertia.spinning)

    # ----------------------------------------------
    # Test 10: Hands too close together
    # ----------------------------------------------

    def test_hands_too_close(self):

        self.activate_spin()

        gestures = [
            create_gesture(
                x=605,
                label="Left"
            ),

            create_gesture(
                x=675,
                label="Right"
            )
        ]

        caught = self.simulate(
            gestures,
            frames=10
        )

        self.assertFalse(caught)
        self.assertTrue(self.inertia.spinning)

    # ----------------------------------------------
    # Test 11: Invalid vertical position
    # ----------------------------------------------

    def test_invalid_vertical_position(self):

        self.activate_spin()

        gestures = [
            create_gesture(
                x=520,
                y=180,
                label="Left"
            ),

            create_gesture(
                x=760,
                y=180,
                label="Right"
            )
        ]

        caught = self.simulate(
            gestures,
            frames=10
        )

        self.assertFalse(caught)
        self.assertTrue(self.inertia.spinning)

    # ----------------------------------------------
    # Test 12: Catching hold threshold
    # ----------------------------------------------

    def test_catching_hold_threshold(self):

        self.activate_spin()

        gestures = create_catching_gestures()

        # 2 frames = 0.10 seconds
        caught = self.simulate(
            gestures,
            frames=2
        )

        self.assertFalse(caught)
        self.assertTrue(self.inertia.spinning)

        # Third frame reaches 0.15 seconds
        caught = self.simulate(
            gestures,
            frames=1
        )

        self.assertTrue(caught)
        self.assertFalse(self.inertia.spinning)

    # ----------------------------------------------
    # Test 13: Catching progress
    # ----------------------------------------------

    def test_catching_progress(self):

        self.activate_spin()

        self.simulate(
            create_catching_gestures(),
            frames=1
        )

        self.assertTrue(
            self.catching.catching
        )

        expected_progress = 0.05 / 0.15

        self.assertAlmostEqual(
            self.catching.get_progress(),
            expected_progress,
            places=5
        )

    # ----------------------------------------------
    # Test 14: Successful catching
    # ----------------------------------------------

    def test_successful_catching(self):

        self.activate_spin()

        caught = self.simulate(
            create_catching_gestures(),
            frames=3
        )

        self.assertTrue(caught)
        self.assertTrue(self.catching.caught)
        self.assertFalse(self.inertia.spinning)

        self.assertEqual(
            self.inertia.get_speed(),
            0
        )

        self.assertEqual(
            self.catching.get_progress(),
            1.0
        )

    # ----------------------------------------------
    # Test 15: Catching disables auto rotation
    # ----------------------------------------------

    def test_catching_disables_auto_rotation(self):

        self.globe.auto_rotate = True

        self.activate_spin()

        caught = self.simulate(
            create_catching_gestures(),
            frames=3
        )

        self.assertTrue(caught)
        self.assertFalse(self.globe.auto_rotate)

    # ----------------------------------------------
    # Test 16: Position, size and angles unchanged
    # ----------------------------------------------

    def test_globe_transform_unchanged(self):

        self.globe.angle_x = 30.0
        self.globe.angle_y = 90.0

        initial_center = self.globe.center.copy()
        initial_radius = self.globe.radius
        initial_angle_x = self.globe.angle_x
        initial_angle_y = self.globe.angle_y

        self.activate_spin()

        caught = self.simulate(
            create_catching_gestures(),
            frames=3
        )

        self.assertTrue(caught)

        np.testing.assert_array_equal(
            self.globe.center,
            initial_center
        )

        self.assertEqual(
            self.globe.radius,
            initial_radius
        )

        self.assertEqual(
            self.globe.angle_x,
            initial_angle_x
        )

        self.assertEqual(
            self.globe.angle_y,
            initial_angle_y
        )

    # ----------------------------------------------
    # Test 17: Catching without spinning
    # ----------------------------------------------

    def test_catching_without_spinning(self):

        caught = self.simulate(
            create_catching_gestures(),
            frames=10
        )

        self.assertFalse(caught)
        self.assertFalse(self.catching.caught)
        self.assertFalse(self.catching.catching)

    # ----------------------------------------------
    # Test 18: Blocked catching
    # ----------------------------------------------

    def test_blocked_catching(self):

        self.activate_spin()

        caught = self.simulate(
            create_catching_gestures(),
            frames=10,
            blocked=True
        )

        self.assertFalse(caught)
        self.assertFalse(self.catching.catching)
        self.assertTrue(self.inertia.spinning)

    # ----------------------------------------------
    # Test 19: Interrupted catching attempt
    # ----------------------------------------------

    def test_interrupted_catching(self):

        self.activate_spin()

        gestures = create_catching_gestures()

        # Begin catching
        self.simulate(
            gestures,
            frames=2
        )

        self.assertTrue(
            self.catching.catching
        )

        # Remove both hands
        self.simulate([], frames=1)

        self.assertFalse(
            self.catching.catching
        )

        self.assertEqual(
            self.catching.catch_timer,
            0
        )

        # Start a new attempt
        caught = self.simulate(
            gestures,
            frames=1
        )

        self.assertFalse(caught)
        self.assertTrue(self.inertia.spinning)

        # Complete the new hold
        caught = self.simulate(
            gestures,
            frames=2
        )

        self.assertTrue(caught)

    # ----------------------------------------------
    # Test 20: Catching feedback duration
    # ----------------------------------------------

    def test_feedback_duration(self):

        self.activate_spin()

        self.simulate(
            create_catching_gestures(),
            frames=3
        )

        self.assertTrue(self.catching.caught)

        # Advance 0.40 seconds
        self.simulate([], frames=8)

        self.assertTrue(self.catching.caught)

        # Advance another 0.50 seconds
        self.simulate([], frames=10)

        self.assertFalse(self.catching.caught)

        self.assertEqual(
            self.catching.feedback_timer,
            0
        )

    # ----------------------------------------------
    # Test 21: Repeated catching prevention
    # ----------------------------------------------

    def test_repeated_catching_prevention(self):

        self.activate_spin()

        gestures = create_catching_gestures()

        caught = self.simulate(
            gestures,
            frames=3
        )

        self.assertTrue(caught)

        # Continue holding both open palms
        caught_again = self.simulate(
            gestures,
            frames=20
        )

        self.assertFalse(caught_again)
        self.assertFalse(self.inertia.spinning)

    # ----------------------------------------------
    # Test 22: Invisible Earth rejection
    # ----------------------------------------------

    def test_invisible_earth_rejection(self):

        self.activate_spin()

        self.globe.visible = False

        caught = self.simulate(
            create_catching_gestures(),
            frames=10
        )

        self.assertFalse(caught)
        self.assertFalse(self.catching.catching)

    # ----------------------------------------------
    # Test 23: Reset behavior
    # ----------------------------------------------

    def test_reset_behavior(self):

        self.activate_spin()

        self.simulate(
            create_catching_gestures(),
            frames=3
        )

        self.assertTrue(self.catching.caught)

        self.catching.reset()

        self.assertFalse(self.catching.caught)
        self.assertFalse(self.catching.catching)

        self.assertEqual(
            self.catching.catch_timer,
            0
        )

        self.assertEqual(
            self.catching.feedback_timer,
            0
        )

        self.assertEqual(
            self.catching.palm_points,
            []
        )

        self.assertEqual(
            self.catching.get_progress(),
            0
        )


# --------------------------------------------------
# Run Tests
# --------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
