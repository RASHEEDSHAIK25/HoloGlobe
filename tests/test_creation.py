
from core.transformations import (
    GlobeController,
    GlobeState
)


controller = GlobeController()

WIDTH = 1280
HEIGHT = 720

DT = 0.05


def gesture(distance):

    return {
        "gesture": "DOUBLE PINCH",
        "distance": distance,
        "center": (640, 360)
    }


# Test 1: Initial state
assert controller.state == GlobeState.IDLE
assert not controller.visible

print("PASS: Initial state")


# Test 2: Activate creation
for _ in range(5):

    controller.update(
        gesture(50),
        WIDTH,
        HEIGHT,
        DT
    )

assert controller.state == GlobeState.ARMED

print("PASS: Creation armed")


# Test 3: Expand hands
for _ in range(20):

    controller.update(
        gesture(300),
        WIDTH,
        HEIGHT,
        DT
    )

assert controller.state == GlobeState.CREATING
assert controller.visible
assert controller.creation_ready

print("PASS: Earth creation")


# Test 4: Release hands
for _ in range(5):

    controller.update(
        None,
        WIDTH,
        HEIGHT,
        DT
    )

assert controller.state == GlobeState.ACTIVE
assert controller.visible

print("PASS: Earth remains active")


# Test 5: Reset
controller.reset()

assert controller.state == GlobeState.IDLE
assert not controller.visible

print("PASS: Reset")


# Test 6: Reject distant initial pinch
for _ in range(10):

    controller.update(
        gesture(300),
        WIDTH,
        HEIGHT,
        DT
    )

assert controller.state == GlobeState.IDLE

print("PASS: Accidental creation prevented")


# Test 7: Cancel incomplete activation
for _ in range(5):

    controller.update(
        gesture(50),
        WIDTH,
        HEIGHT,
        DT
    )

for _ in range(5):

    controller.update(
        None,
        WIDTH,
        HEIGHT,
        DT
    )

assert controller.state == GlobeState.IDLE
assert not controller.visible

print("PASS: Incomplete creation cancelled")

print("\nAll 7 tests passed!")
