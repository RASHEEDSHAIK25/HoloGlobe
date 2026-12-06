
import numpy as np

from core.transformations import (
    GlobeController,
    GlobeState
)

from core.scaling_controller import (
    ScalingController
)


WIDTH = 1280
HEIGHT = 720
DT = 0.05


def make_hand(
    x,
    y,
    pinching=True,
    label="Right"
):

    landmarks = [
        {
            "x": x,
            "y": y,
            "z": 0.0
        }
        for _ in range(21)
    ]

    # Palm width = 80 pixels
    landmarks[5]["x"] = x - 40
    landmarks[17]["x"] = x + 40

    gap = 8 if pinching else 60

    landmarks[4]["x"] = x - gap / 2
    landmarks[8]["x"] = x + gap / 2

    return {
        "label": label,
        "confidence": 0.99,
        "landmarks": landmarks
    }


def make_globe():

    globe = GlobeController()

    globe.state = GlobeState.ACTIVE

    globe.visible = True

    globe.center = np.array(
        [640.0, 360.0],
        dtype=np.float32
    )

    globe.radius = 150.0

    return globe


globe = make_globe()

scaling = ScalingController()


def update(hands):

    scaling.update(
        hands,
        globe,
        WIDTH,
        HEIGHT,
        DT
    )


def double_hand(
    distance,
    center_x=640,
    center_y=360,
    pinching=True
):

    return [

        make_hand(
            center_x - distance / 2,
            center_y,
            pinching,
            "Left"
        ),

        make_hand(
            center_x + distance / 2,
            center_y,
            pinching,
            "Right"
        )

    ]


def activate():

    update(
        double_hand(
            200,
            pinching=False
        )
    )

    for _ in range(5):

        update(double_hand(200))


# Test 1: Initial state
assert not scaling.scaling

print("PASS: Initial scaling state")


# Test 2: Enable scaling
update(
    double_hand(
        200,
        pinching=False
    )
)

assert scaling.ready_to_scale

print("PASS: Scaling enabled")


# Test 3: Reject distant hands
for _ in range(10):

    update(
        double_hand(1000)
    )

assert not scaling.scaling

print("PASS: Distant hands rejected")


# Test 4: Activate double pinch
activate()

assert scaling.scaling

assert np.isclose(
    scaling.initial_distance,
    200
)

print("PASS: Double pinch activation")


# Test 5: No initial size jump
assert np.isclose(
    globe.radius,
    150
)

print("PASS: Initial radius preserved")


# Test 6: Enlarge Earth
for _ in range(30):

    update(double_hand(300))

assert np.isclose(
    globe.radius,
    225,
    atol=1
)

assert np.isclose(
    scaling.scale_factor,
    1.5,
    atol=0.02
)

print("PASS: Earth enlargement")


# Test 7: Shrink Earth
for _ in range(30):

    update(double_hand(100))

assert np.isclose(
    globe.radius,
    75,
    atol=1
)

print("PASS: Earth shrinking")


# Test 8: Maximum size limit
for _ in range(30):

    update(double_hand(1000))

maximum_radius = (
    HEIGHT * scaling.maximum_radius_ratio
)

assert globe.radius <= (
    maximum_radius + 0.01
)

print("PASS: Maximum radius limit")


# Test 9: Minimum size limit
for _ in range(30):

    update(double_hand(10))

minimum_radius = (
    HEIGHT * scaling.minimum_radius_ratio
)

assert globe.radius >= (
    minimum_radius - 0.01
)

print("PASS: Minimum radius limit")


# Test 10: Two-hand positioning
for _ in range(30):

    update(
        double_hand(
            200,
            center_x=800,
            center_y=400
        )
    )

assert np.allclose(
    globe.center,
    [800, 400],
    atol=2
)

print("PASS: Two-hand positioning")


# Test 11: Boundary constraints
for _ in range(30):

    update(
        double_hand(
            200,
            center_x=2000,
            center_y=2000
        )
    )

margin = globe.radius * 1.12

assert globe.center[0] <= (
    WIDTH - margin + 0.1
)

assert globe.center[1] <= (
    HEIGHT - margin + 0.1
)

print("PASS: Screen boundary protection")


# Test 12: Release scaling
update(
    double_hand(
        200,
        pinching=False
    )
)

assert not scaling.scaling

saved_radius = globe.radius

saved_center = globe.center.copy()

update([])

assert np.isclose(
    globe.radius,
    saved_radius
)

assert np.allclose(
    globe.center,
    saved_center
)

print("PASS: Release preserves transformations")


# Test 13: Tracking loss
scaling.reset()

globe = make_globe()

activate()

assert scaling.scaling

# Brief loss should not release
update([])

assert scaling.scaling

# Longer loss should release
for _ in range(5):

    update([])

assert not scaling.scaling

print("PASS: Tracking loss tolerance")


# Test 14: Inactive Earth
scaling.reset()

globe.reset()

activate()

assert not scaling.scaling

print("PASS: Inactive Earth cannot scale")


# Test 15: Reset
scaling.reset()

assert not scaling.scaling

assert not scaling.ready_to_scale

assert scaling.scale_factor == 1.0

print("PASS: Scaling reset")


print("\nAll 15 scaling tests passed!")
