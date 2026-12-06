
import cv2
import numpy as np
import time

from core.globe_renderer import GlobeRenderer


renderer = GlobeRenderer(resolution=400)

angle_x = 10.0
angle_y = 0.0

radius = 220

running = True

previous_time = time.perf_counter()

print("HOLOGLOBE AI - Rendering Test")
print("SPACE - Pause or resume")
print("+ - Increase size")
print("- - Decrease size")
print("R - Reset")
print("Q - Exit")

try:

    while True:

        frame = np.zeros(
            (720, 1280, 3),
            dtype=np.uint8
        )

        current_time = time.perf_counter()

        dt = current_time - previous_time

        previous_time = current_time

        if running:

            angle_y = (
                angle_y + 20 * min(dt, 0.1)
            ) % 360

        frame = renderer.draw(
            frame=frame,
            center=(640, 360),
            radius=radius,
            angle_x=angle_x,
            angle_y=angle_y
        )

        fps = 1 / dt if dt > 0 else 0

        cv2.putText(
            frame,
            "HOLOGLOBE AI",
            (30, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "REALISTIC EARTH RENDERER",
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (180, 180, 180),
            1
        )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (30, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Rotation: {angle_y:.1f} deg",
            (30, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Radius: {radius}px",
            (30, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "SPACE: Pause | +/-: Scale | R: Reset | Q: Exit",
            (30, 685),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (200, 200, 200),
            1
        )

        cv2.imshow(
            "HoloGlobe AI - Earth Test",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord(" "):
            running = not running

        elif key in (ord("+"), ord("=")):
            radius = min(radius + 15, 320)

        elif key == ord("-"):
            radius = max(radius - 15, 50)

        elif key == ord("r"):
            radius = 220
            angle_x = 10.0
            angle_y = 0.0
            running = True

finally:

    cv2.destroyAllWindows()
