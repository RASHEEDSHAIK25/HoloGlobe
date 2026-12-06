
import numpy as np

from core.transformations import (
    GlobeController,
    GlobeState
)

from core.movement_controller import (
    MovementController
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

    # Simulated palm width = 80 pixels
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

movement = MovementController()


def update(hands):

    movement.update(
        hands,
        globe,
        WIDTH,
        HEIGHT,
        DT
    )


# Test 1: Initial movement state
assert not movement.grabbed

print("PASS: Initial movement state")


# Test 2: Open fingers to enable grabbing
update([
    make_hand(
        640,
        360,
        pinching=False
    )
])

assert movement.ready_to_grab

print("PASS: Grab activation")


# Test 3: Reject pinch outside Earth
update([
    make_hand(
        100,
        100,
        pinching=True
    )
])

assert not movement.grabbed

print("PASS: Outside pinch rejected")


# Test 4: Grab Earth
update([
    make_hand(
        740,
        360,
        pinching=False
    )
])

update([
    make_hand(
        740,
        360,
        pinching=True
    )
])

assert movement.grabbed

assert movement.active_hand == "Right"

print("PASS: Earth grabbed")


# Test 5: Verify grab offset
assert np.allclose(
    movement.grab_offset,
    [-100, 0]
)

print("PASS: Grab offset preserved")


# Test 6: Move Earth
for _ in range(30):

    update([
        make_hand(
            940,
            460,
            pinching=True
        )
    ])

assert np.allclose(
    globe.center,
    [840, 460],
    atol=2
)

print("PASS: Smooth Earth movement")


# Test 7: Screen boundaries
for _ in range(30):

    update([
        make_hand(
            2000,
            2000,
            pinching=True
        )
    ])

margin = globe.radius * 1.12

assert globe.center[0] <= (
    WIDTH - margin + 0.1
)

assert globe.center[1] <= (
    HEIGHT - margin + 0.1
)

print("PASS: Screen boundary protection")


# Test 8: Release Earth
update([
    make_hand(
        1000,
        500,
        pinching=False
    )
])

assert not movement.grabbed

saved_position = globe.center.copy()

update([])

assert np.allclose(
    globe.center,
    saved_position
)

print("PASS: Earth released and position preserved")


# Test 9: Left-hand grabbing
movement.reset()

globe.center[:] = [640, 360]

update([
    make_hand(
        640,
        360,
        pinching=False,
        label="Left"
    )
])

update([
    make_hand(
        640,
        360,
        pinching=True,
        label="Left"
    )
])

assert movement.grabbed

assert movement.active_hand == "Left"

print("PASS: Left-hand grabbing")


# Test 10: Tracking loss
for _ in range(5):

    update([])

assert not movement.grabbed

print("PASS: Tracking loss release")


# Test 11: Prevent grabbing before creation
movement.reset()

globe.reset()

update([
    make_hand(
        640,
        360,
        pinching=False
    )
])

update([
    make_hand(
        640,
        360,
        pinching=True
    )
])

assert not movement.grabbed

print("PASS: Inactive Earth cannot be grabbed")


# Test 12: Reset movement
movement.reset()

assert not movement.grabbed

assert movement.active_hand is None

assert not movement.ready_to_grab

print("PASS: Movement reset")


print("\nAll 12 movement tests passed!")
