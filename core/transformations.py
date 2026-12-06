
import math
from enum import Enum

import numpy as np


class GlobeState(Enum):

    IDLE = "IDLE"
    ARMED = "ARMED"
    CREATING = "CREATING"
    ACTIVE = "ACTIVE"


class GlobeController:

    def __init__(self):

        # Earth creation state
        self.state = GlobeState.IDLE

        self.visible = False

        # Earth transformations
        self.center = np.array(
            [0.0, 0.0],
            dtype=np.float32
        )

        self.radius = 0.0

        self.angle_x = 10.0
        self.angle_y = 0.0

        self.rotation_speed = 20.0

        self.auto_rotate = True

        # Gesture creation configuration
        self.activation_ratio = 0.12

        self.creation_ratio = 0.07

        self.minimum_radius_ratio = 0.09

        self.maximum_radius_ratio = 0.42

        # Gesture timing
        self.activation_hold_time = 0.15

        self.activation_timer = 0.0

        self.release_grace_time = 0.18

        self.release_timer = 0.0

        # Initial gesture distance
        self.initial_distance = 0.0

        self.creation_ready = False

        # Smoothing configuration
        self.position_response = 14.0

        self.radius_response = 12.0

    @staticmethod
    def smoothing_factor(response, dt):

        return 1.0 - math.exp(
            -response * dt
        )

    def reset(self):

        self.state = GlobeState.IDLE

        self.visible = False

        self.radius = 0.0

        self.center[:] = 0.0

        self.angle_x = 10.0
        self.angle_y = 0.0

        self.activation_timer = 0.0

        self.release_timer = 0.0

        self.initial_distance = 0.0

        self.creation_ready = False

        self.auto_rotate = True

    def update(
        self,
        two_hand,
        frame_width,
        frame_height,
        dt
    ):

        # Prevent unusually large frame updates
        dt = min(max(dt, 0.0), 0.1)

        screen_size = min(
            frame_width,
            frame_height
        )

        activation_distance = (
            screen_size * self.activation_ratio
        )

        creation_distance = (
            screen_size * self.creation_ratio
        )

        minimum_radius = (
            screen_size * self.minimum_radius_ratio
        )

        maximum_radius = (
            screen_size * self.maximum_radius_ratio
        )

        # STATE 1: Waiting for creation gesture
        if self.state == GlobeState.IDLE:

            self.visible = False

            if (
                two_hand is not None
                and two_hand["distance"]
                <= activation_distance
            ):

                self.activation_timer += dt

                if (
                    self.activation_timer
                    >= self.activation_hold_time
                ):

                    self.state = GlobeState.ARMED

                    self.initial_distance = (
                        two_hand["distance"]
                    )

                    self.center = np.array(
                        two_hand["center"],
                        dtype=np.float32
                    )

                    self.release_timer = 0.0

                    print("Creation gesture armed")

            else:

                self.activation_timer = 0.0

        # STATE 2: Wait for hands to move apart
        elif self.state == GlobeState.ARMED:

            if two_hand is None:

                self.release_timer += dt

                if (
                    self.release_timer
                    >= self.release_grace_time
                ):

                    self.reset()

            else:

                self.release_timer = 0.0

                distance = two_hand["distance"]

                expansion = (
                    distance - self.initial_distance
                )

                self.center = np.array(
                    two_hand["center"],
                    dtype=np.float32
                )

                if expansion >= creation_distance:

                    self.state = GlobeState.CREATING

                    self.visible = True

                    self.radius = min(
                        maximum_radius,
                        max(15.0, distance * 0.45)
                    )

                    self.creation_ready = (
                        self.radius >= minimum_radius
                    )

                    print("Earth creation started")

        # STATE 3: Grow Earth between hands
        elif self.state == GlobeState.CREATING:

            if two_hand is not None:

                self.release_timer = 0.0

                target_center = np.array(
                    two_hand["center"],
                    dtype=np.float32
                )

                target_radius = np.clip(
                    two_hand["distance"] * 0.45,
                    15.0,
                    maximum_radius
                )

                position_alpha = (
                    self.smoothing_factor(
                        self.position_response,
                        dt
                    )
                )

                radius_alpha = (
                    self.smoothing_factor(
                        self.radius_response,
                        dt
                    )
                )

                # Smooth Earth movement
                self.center += (
                    target_center - self.center
                ) * position_alpha

                # Smooth Earth growth
                self.radius += (
                    target_radius - self.radius
                ) * radius_alpha

                self.creation_ready = (
                    self.radius >= minimum_radius
                )

            else:

                self.release_timer += dt

                if (
                    self.release_timer
                    >= self.release_grace_time
                ):

                    if self.creation_ready:

                        self.state = GlobeState.ACTIVE

                        self.visible = True

                        print("Earth created successfully")

                    else:

                        self.reset()

                        print("Creation cancelled")

        # STATE 4: Earth remains floating
        elif self.state == GlobeState.ACTIVE:

            self.visible = True

        # Automatic Earth rotation
        if self.visible and self.auto_rotate:

            self.angle_y = (
                self.angle_y
                + self.rotation_speed * dt
            ) % 360

    def get_center(self):

        return (
            int(self.center[0]),
            int(self.center[1])
        )

    def get_radius(self):

        return max(10, int(self.radius))

    def get_instruction(self):

        if self.state == GlobeState.IDLE:

            return (
                "Pinch both hands close together"
            )

        if self.state == GlobeState.ARMED:

            return (
                "Move your hands apart"
            )

        if self.state == GlobeState.CREATING:

            if self.creation_ready:

                return (
                    "Release hands to create Earth"
                )

            return (
                "Keep moving your hands apart"
            )

        return "Earth created successfully"
