
import math
from pathlib import Path

import cv2
import numpy as np


class GlobeRenderer:
    def __init__(self, resolution=400):
        self.resolution = max(64, int(resolution))

        # Locate Earth texture
        project_root = Path(__file__).resolve().parent.parent
        texture_path = project_root / "assets" / "earth.jpg"

        self.texture = cv2.imread(str(texture_path))

        if self.texture is None:
            raise FileNotFoundError(
                f"Earth texture not found: {texture_path}"
            )

        # Limit unnecessary texture processing
        texture_height, texture_width = self.texture.shape[:2]

        if texture_width > 2048:
            scale = 2048 / texture_width

            self.texture = cv2.resize(
                self.texture,
                (
                    2048,
                    max(1, int(texture_height * scale))
                ),
                interpolation=cv2.INTER_AREA
            )

        self.texture_height, self.texture_width = (
            self.texture.shape[:2]
        )

        # Adaptive rendering quality
        self.quality_levels = [
            level for level in (128, 192, 256, 320, 400)
            if level <= self.resolution
        ]

        self.quality_levels.append(self.resolution)

        self.quality_levels = sorted(
            set(self.quality_levels)
        )

        # Precomputed sphere geometry
        self.geometry_cache = {}

        # Last rendered Earth
        self.cached_key = None
        self.cached_image = None

        # Performance statistics
        self.cache_hits = 0
        self.cache_misses = 0

        self.current_resolution = 0
        self.adaptive_quality = True

        # Lighting direction
        self.light_direction = np.array(
            [-0.45, 0.35, 1.0],
            dtype=np.float32
        )

        self.light_direction /= np.linalg.norm(
            self.light_direction
        )

        for level in self.quality_levels:
            self.prepare_geometry(level)

        print("Optimized Earth renderer ready")

    def prepare_geometry(self, resolution):
        """Precompute sphere geometry and lighting."""

        if resolution in self.geometry_cache:
            return self.geometry_cache[resolution]

        coordinates = np.linspace(
            -1.0,
            1.0,
            resolution,
            dtype=np.float32
        )

        x, y = np.meshgrid(
            coordinates,
            -coordinates
        )

        distance_squared = x * x + y * y

        mask = distance_squared <= 1.0

        z = np.sqrt(
            np.maximum(
                0.0,
                1.0 - distance_squared
            )
        ).astype(np.float32)

        # Store only visible sphere pixels
        visible_x = x[mask]
        visible_y = y[mask]
        visible_z = z[mask]

        light = (
            visible_x * self.light_direction[0]
            + visible_y * self.light_direction[1]
            + visible_z * self.light_direction[2]
        )

        light = np.clip(light, 0.0, 1.0)

        # Ambient and diffuse illumination
        shading = (
            0.35 + 0.65 * light
        ).astype(np.float32)

        # Soft atmospheric rim
        rim = (
            (1.0 - visible_z) ** 3
        ).astype(np.float32)

        alpha = np.clip(
            (1.0 - np.sqrt(distance_squared))
            * resolution / 2.0,
            0.0,
            1.0
        ).astype(np.float32)

        geometry = {
            "x": visible_x,
            "y": visible_y,
            "z": visible_z,
            "mask": mask,
            "shading": shading.reshape(-1, 1),
            "rim": rim.reshape(-1, 1),
            "alpha": alpha
        }

        self.geometry_cache[resolution] = geometry

        return geometry

    def choose_resolution(self, radius):
        """Select an efficient internal render resolution."""

        if not self.adaptive_quality:
            return self.resolution

        diameter = max(1, int(radius * 2))

        # Render below display resolution and upscale
        target = max(64, int(diameter * 0.65))

        for level in self.quality_levels:
            if level >= target:
                return level

        return self.quality_levels[-1]

    def render(self, angle_x=0.0, angle_y=0.0,
               resolution=None):
        """Render a textured Earth sphere."""

        if resolution is None:
            resolution = self.resolution

        resolution = int(resolution)

        if not math.isfinite(angle_x):
            angle_x = 0.0

        if not math.isfinite(angle_y):
            angle_y = 0.0

        # Quantize angles to improve cache reuse
        angle_x = round(angle_x * 2.0) / 2.0
        angle_y = round(angle_y * 2.0) / 2.0

        angle_x %= 360.0
        angle_y %= 360.0

        key = (
            resolution,
            angle_x,
            angle_y
        )

        self.current_resolution = resolution

        if key == self.cached_key:
            self.cache_hits += 1
            return self.cached_image

        self.cache_misses += 1

        geometry = self.prepare_geometry(resolution)

        x = geometry["x"]
        y = geometry["y"]
        z = geometry["z"]

        rx = math.radians(angle_x)
        ry = math.radians(angle_y)

        sin_x = math.sin(rx)
        cos_x = math.cos(rx)

        sin_y = math.sin(ry)
        cos_y = math.cos(ry)

        # Rotate sphere around X axis
        rotated_y = y * cos_x - z * sin_x
        rotated_z = y * sin_x + z * cos_x

        # Rotate sphere around Y axis
        rotated_x = x * cos_y + rotated_z * sin_y

        rotated_z = (
            -x * sin_y + rotated_z * cos_y
        )

        # Convert sphere coordinates to texture coordinates
        longitude = np.arctan2(
            rotated_x,
            rotated_z
        )

        latitude = np.arcsin(
            np.clip(rotated_y, -1.0, 1.0)
        )

        u = (
            0.5 + longitude / (2.0 * np.pi)
        ) * self.texture_width

        v = (
            0.5 - latitude / np.pi
        ) * (self.texture_height - 1)

        # Fast nearest-neighbor texture sampling
        u = (
            u.astype(np.int32)
            % self.texture_width
        )

        v = np.clip(
            v.astype(np.int32),
            0,
            self.texture_height - 1
        )

        colors = self.texture[v, u].astype(
            np.float32
        )

        # Apply precomputed lighting
        colors *= geometry["shading"]

        # Atmospheric glow in BGR format
        atmosphere = np.array(
            [65.0, 30.0, 8.0],
            dtype=np.float32
        )

        colors += geometry["rim"] * atmosphere

        colors = np.clip(
            colors,
            0,
            255
        ).astype(np.uint8)

        # Construct Earth image
        earth = np.zeros(
            (resolution, resolution, 3),
            dtype=np.uint8
        )

        earth[geometry["mask"]] = colors

        # Cache the rendered image
        self.cached_key = key
        self.cached_image = earth

        return earth

    def draw(self, frame, center, radius,
             angle_x=0.0, angle_y=0.0):
        """Draw Earth using efficient ROI compositing."""

        if not math.isfinite(radius) or radius < 2:
            return frame

        radius = int(radius)

        cx = int(center[0])
        cy = int(center[1])

        height, width = frame.shape[:2]

        diameter = radius * 2

        # Earth bounding box
        left = cx - radius
        top = cy - radius

        right = left + diameter
        bottom = top + diameter

        # Clip to frame boundaries
        x1 = max(0, left)
        y1 = max(0, top)

        x2 = min(width, right)
        y2 = min(height, bottom)

        if x1 >= x2 or y1 >= y2:
            return frame

        resolution = self.choose_resolution(radius)

        earth = self.render(
            angle_x=angle_x,
            angle_y=angle_y,
            resolution=resolution
        )

        geometry = self.geometry_cache[resolution]

        # Resize Earth to requested display size
        earth_resized = cv2.resize(
            earth,
            (diameter, diameter),
            interpolation=cv2.INTER_LINEAR
        )

        alpha_resized = cv2.resize(
            geometry["alpha"],
            (diameter, diameter),
            interpolation=cv2.INTER_LINEAR
        )

        # Extract only the visible Earth region
        earth_x1 = x1 - left
        earth_y1 = y1 - top

        earth_x2 = earth_x1 + (x2 - x1)
        earth_y2 = earth_y1 + (y2 - y1)

        earth_roi = earth_resized[
            earth_y1:earth_y2,
            earth_x1:earth_x2
        ]

        alpha_roi = alpha_resized[
            earth_y1:earth_y2,
            earth_x1:earth_x2
        ]

        alpha_roi = alpha_roi[:, :, None]

        frame_roi = frame[y1:y2, x1:x2]

        # Blend only the Earth region
        blended = (
            earth_roi.astype(np.float32) * alpha_roi
            + frame_roi.astype(np.float32)
            * (1.0 - alpha_roi)
        )

        frame[y1:y2, x1:x2] = blended.astype(
            np.uint8
        )

        return frame

    def set_adaptive_quality(self, enabled):
        self.adaptive_quality = bool(enabled)
        self.clear_cache()

    def clear_cache(self):
        self.cached_key = None
        self.cached_image = None

    def get_statistics(self):
        total = self.cache_hits + self.cache_misses

        hit_rate = (
            self.cache_hits / total * 100.0
            if total > 0
            else 0.0
        )

        return {
            "resolution": self.current_resolution,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": hit_rate,
            "adaptive_quality": self.adaptive_quality
        }
