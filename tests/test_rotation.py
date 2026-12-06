
import unittest
import math
import numpy as np

from unittest.mock import patch

from core.transformations import GlobeState
from core.rotation_controller import RotationController


# ==========================================
# 1. SIMULATED EARTH OBJECT
# ==========================================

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


# ==========================================
# 2. SIMULATED HAND GESTURE
# ==========================================

def create_gesture(
    x=640,
    y=360,
    gesture="POINTING",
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

    # Landmark 8 represents index fingertip

    landmarks[8] = {

        "x": float(x),
        "y": float(y),
        "z": 0.0

    }

    return {

        "label": label,
        "gesture": gesture,
        "landmarks": landmarks

    }


# ==========================================
# 3. ROTATION TEST CLASS
# ==========================================

class TestRotationController(unittest.TestCase):

    def setUp(self):

        self.globe = MockGlobe()

        self.rotation = RotationController()

        self.dt = 1.0 / 30.0


    def simulate(self, gestures, blocked=False):

        with patch.object(
            self.rotation.recognizer,
            "recognize",
            return_value=gestures
        ):

            self.rotation.update(
                hands=gestures,
                globe=self.globe,
                dt=self.dt,
                blocked=blocked
            )


    def activate_rotation(self):

        self.simulate([
            create_gesture()
        ])


    # --------------------------------------
    # TEST 1: INITIAL STATE
    # --------------------------------------

    def test_01_initial_state(self):

        self.assertFalse(
            self.rotation.rotating
        )

        self.assertEqual(
            self.globe.angle_x,
            0.0
        )

        self.assertEqual(
            self.globe.angle_y,
            0.0
        )


    # --------------------------------------
    # TEST 2: ACTIVATE ROTATION
    # --------------------------------------

    def test_02_activate_rotation(self):

        self.activate_rotation()

        self.assertTrue(
            self.rotation.rotating
        )

        self.assertEqual(
            self.rotation.active_hand,
            "Right"
        )


    # --------------------------------------
    # TEST 3: POINT OUTSIDE EARTH
    # --------------------------------------

    def test_03_point_outside_earth(self):

        self.simulate([
            create_gesture(x=100, y=100)
        ])

        self.assertFalse(
            self.rotation.rotating
        )


    # --------------------------------------
    # TEST 4: HORIZONTAL ROTATION
    # --------------------------------------

    def test_04_horizontal_rotation(self):

        self.activate_rotation()

        self.simulate([
            create_gesture(x=670, y=360)
        ])

        expected_y = math.degrees(
            30.0 / self.globe.radius
            * self.rotation.sensitivity
        )

        self.assertAlmostEqual(
            self.globe.angle_y,
            expected_y,
            places=4
        )

        self.assertAlmostEqual(
            self.globe.angle_x,
            0.0,
            places=4
        )


    # --------------------------------------
    # TEST 5: VERTICAL ROTATION
    # --------------------------------------

    def test_05_vertical_rotation(self):

        self.activate_rotation()

        self.simulate([
            create_gesture(x=640, y=390)
        ])

        expected_x = math.degrees(
            30.0 / self.globe.radius
            * self.rotation.sensitivity
        )

        self.assertAlmostEqual(
            self.globe.angle_x,
            expected_x,
            places=4
        )

        self.assertAlmostEqual(
            self.globe.angle_y,
            0.0,
            places=4
        )


    # --------------------------------------
    # TEST 6: DIAGONAL ROTATION
    # --------------------------------------

    def test_06_diagonal_rotation(self):

        self.activate_rotation()

        self.simulate([
            create_gesture(x=670, y=390)
        ])

        self.assertNotEqual(
            self.globe.angle_x,
            0.0
        )

        self.assertNotEqual(
            self.globe.angle_y,
            0.0
        )


    # --------------------------------------
    # TEST 7: POSITION AND SIZE
    # --------------------------------------

    def test_07_position_and_size(self):

        original_center = (
            self.globe.center.copy()
        )

        original_radius = self.globe.radius

        self.activate_rotation()

        self.simulate([
            create_gesture(x=680, y=390)
        ])

        np.testing.assert_array_equal(
            self.globe.center,
            original_center
        )

        self.assertEqual(
            self.globe.radius,
            original_radius
        )


    # --------------------------------------
    # TEST 8: SMALL MOVEMENT DEAD ZONE
    # --------------------------------------

    def test_08_dead_zone(self):

        self.activate_rotation()

        self.simulate([
            create_gesture(x=640.5, y=360)
        ])

        self.assertEqual(
            self.globe.angle_x,
            0.0
        )

        self.assertEqual(
            self.globe.angle_y,
            0.0
        )


    # --------------------------------------
    # TEST 9: REJECT SUDDEN TRACKING JUMP
    # --------------------------------------

    def test_09_tracking_jump(self):

        self.activate_rotation()

        self.simulate([
            create_gesture(x=900, y=360)
        ])

        self.assertEqual(
            self.globe.angle_y,
            0.0
        )


    # --------------------------------------
    # TEST 10: RELEASE ROTATION
    # --------------------------------------

    def test_10_release_rotation(self):

        self.activate_rotation()

        self.simulate([
            create_gesture(
                gesture="CLOSED FIST"
            )
        ])

        self.assertFalse(
            self.rotation.rotating
        )

        self.assertIsNone(
            self.rotation.active_hand
        )

        self.assertIsNone(
            self.rotation.previous_point
        )


    # --------------------------------------
    # TEST 11: HAND TRACKING LOSS
    # --------------------------------------

    def test_11_hand_tracking_loss(self):

        self.activate_rotation()

        self.simulate([])

        self.assertFalse(
            self.rotation.rotating
        )

        self.assertTrue(
            self.globe.visible
        )


    # --------------------------------------
    # TEST 12: GESTURE PRIORITY
    # --------------------------------------

    def test_12_blocked_rotation(self):

        self.activate_rotation()

        self.simulate(
            [create_gesture(x=670)],
            blocked=True
        )

        self.assertFalse(
            self.rotation.rotating
        )

        self.assertEqual(
            self.globe.angle_y,
            0.0
        )


    # --------------------------------------
    # TEST 13: FAST SWIPE DETECTION
    # --------------------------------------

    def test_13_fast_swipe(self):

        self.activate_rotation()

        for x in [660, 680, 700, 720, 740]:

            self.simulate([
                create_gesture(x=x)
            ])

        self.simulate([
            create_gesture(
                x=740,
                gesture="CLOSED FIST"
            )
        ])

        self.assertTrue(
            self.rotation.swipe_detected
        )

        speed = math.hypot(
            self.rotation.release_velocity_x,
            self.rotation.release_velocity_y
        )

        self.assertGreaterEqual(
            speed,
            self.rotation.swipe_threshold
        )


    # --------------------------------------
    # TEST 14: SLOW SWIPE
    # --------------------------------------

    def test_14_slow_swipe(self):

        self.activate_rotation()

        for x in [642, 644, 646, 648, 650]:

            self.simulate([
                create_gesture(x=x)
            ])

        self.simulate([
            create_gesture(
                x=650,
                gesture="CLOSED FIST"
            )
        ])

        self.assertFalse(
            self.rotation.swipe_detected
        )


    # --------------------------------------
    # TEST 15: RESET CONTROLLER
    # --------------------------------------

    def test_15_reset(self):

        self.activate_rotation()

        self.simulate([
            create_gesture(x=670)
        ])

        self.rotation.reset(
            self.globe
        )

        self.assertFalse(
            self.rotation.rotating
        )

        self.assertFalse(
            self.rotation.swipe_detected
        )

        self.assertEqual(
            self.rotation.release_velocity_x,
            0.0
        )

        self.assertEqual(
            self.rotation.release_velocity_y,
            0.0
        )


    # --------------------------------------
    # TEST 16: AUTO ROTATION RESTORATION
    # --------------------------------------

    def test_16_auto_rotation(self):

        self.globe.auto_rotate = True

        self.activate_rotation()

        self.assertFalse(
            self.globe.auto_rotate
        )

        self.simulate([
            create_gesture(
                gesture="CLOSED FIST"
            )
        ])

        self.assertTrue(
            self.globe.auto_rotate
        )


# ==========================================
# 4. RUN ALL TESTS
# ==========================================

if __name__ == "__main__":

    unittest.main(verbosity=2)
