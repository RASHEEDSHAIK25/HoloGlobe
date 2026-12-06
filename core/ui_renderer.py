
import cv2


class UIRenderer:

    def __init__(self):

        # Professional HUD colors (BGR)
        self.cyan = (255, 220, 80)
        self.green = (100, 255, 80)
        self.white = (235, 240, 245)
        self.muted = (155, 165, 175)
        self.dark = (18, 14, 10)
        self.border = (100, 75, 40)
        self.orange = (0, 180, 255)
        self.purple = (255, 100, 180)

        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def text(
        self,
        frame,
        value,
        position,
        color=None,
        scale=0.50,
        thickness=1
    ):

        if color is None:
            color = self.white

        cv2.putText(
            frame,
            str(value),
            position,
            self.font,
            scale,
            color,
            thickness,
            cv2.LINE_AA
        )

    def panel(self, frame, x, y, width, height):

        frame_height, frame_width = frame.shape[:2]

        x1 = max(0, x)
        y1 = max(0, y)

        x2 = min(frame_width, x + width)
        y2 = min(frame_height, y + height)

        if x1 >= x2 or y1 >= y2:
            return

        # Direct drawing: no full-frame copies
        # or expensive transparency operations.

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2 - 1, y2 - 1),
            self.dark,
            -1
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2 - 1, y2 - 1),
            self.border,
            1
        )

        corner = min(
            15,
            x2 - x1 - 1,
            y2 - y1 - 1
        )

        # Top-left accent
        cv2.line(
            frame,
            (x1, y1),
            (x1 + corner, y1),
            self.cyan,
            2
        )

        cv2.line(
            frame,
            (x1, y1),
            (x1, y1 + corner),
            self.cyan,
            2
        )

        # Bottom-right accent
        cv2.line(
            frame,
            (x2 - 1, y2 - 1),
            (x2 - 1 - corner, y2 - 1),
            self.cyan,
            2
        )

        cv2.line(
            frame,
            (x2 - 1, y2 - 1),
            (x2 - 1, y2 - 1 - corner),
            self.cyan,
            2
        )

    def separator(self, frame, x, y, width):

        cv2.line(
            frame,
            (x, y),
            (x + width, y),
            self.border,
            1
        )

    def data_row(
        self,
        frame,
        label,
        value,
        x,
        y,
        width,
        color=None
    ):

        if color is None:
            color = self.white

        self.text(
            frame,
            label,
            (x, y),
            self.muted,
            0.43
        )

        value = str(value)

        text_width = cv2.getTextSize(
            value,
            self.font,
            0.48,
            1
        )[0][0]

        self.text(
            frame,
            value,
            (x + width - text_width, y),
            color,
            0.48
        )

    def get_mode_color(self, mode):

        colors = {
            "CREATION": self.orange,
            "MOVING": self.green,
            "SCALING": self.cyan,
            "SCALE READY": self.cyan,
            "ROTATING": self.orange,
            "SPINNING": self.purple,
            "SPIN READY": self.purple,
            "CATCHING": self.green,
            "CAUGHT": self.green,
            "FREE": self.cyan
        }

        return colors.get(mode, self.white)

    def draw_status(
        self,
        frame,
        fps,
        hand_count,
        state,
        mode
    ):

        x = 12
        y = 12
        width = 280
        height = 190

        self.panel(
            frame, x, y, width, height
        )

        self.text(
            frame,
            "HOLOGLOBE AI",
            (x + 14, y + 29),
            self.cyan,
            0.78,
            2
        )

        self.text(
            frame,
            "COMPUTER VISION SYSTEM",
            (x + 14, y + 49),
            self.muted,
            0.40
        )

        self.separator(
            frame,
            x + 14,
            y + 60,
            width - 28
        )

        fps_color = (
            self.green
            if fps >= 20
            else self.orange
        )

        rows = [
            ("FPS", f"{fps:.1f}", fps_color),
            ("HANDS", hand_count, self.white),
            ("STATE", state, self.white),
            (
                "MODE",
                mode,
                self.get_mode_color(mode)
            )
        ]

        for index, (label, value, color) in enumerate(rows):

            self.data_row(
                frame,
                label,
                value,
                x + 14,
                y + 84 + index * 23,
                width - 28,
                color
            )

        cv2.circle(
            frame,
            (x + 18, y + 176),
            4,
            self.green,
            -1
        )

        self.text(
            frame,
            "SYSTEM ONLINE",
            (x + 30, y + 180),
            self.green,
            0.40
        )

        return frame

    def draw_telemetry(
        self,
        frame,
        globe,
        renderer,
        inertia
    ):

        frame_width = frame.shape[1]

        width = 265
        height = 235

        x = frame_width - width - 12
        y = 12

        self.panel(
            frame, x, y, width, height
        )

        self.text(
            frame,
            "EARTH TELEMETRY",
            (x + 14, y + 27),
            self.cyan,
            0.57,
            2
        )

        self.separator(
            frame,
            x + 14,
            y + 40,
            width - 28
        )

        if not globe.visible:

            self.text(
                frame,
                "AWAITING CREATION",
                (x + 14, y + 75),
                self.orange,
                0.48
            )

            return frame

        center = globe.get_center()
        radius = globe.get_radius()

        stats = renderer.get_statistics()

        rows = [
            ("RADIUS", f"{radius} px"),
            (
                "POSITION",
                f"{center[0]}, {center[1]}"
            ),
            ("PITCH", f"{globe.angle_x:.1f} deg"),
            ("YAW", f"{globe.angle_y:.1f} deg"),
            (
                "RENDER",
                f"{stats['resolution']} px"
            ),
            (
                "AUTO ROTATE",
                "ON" if globe.auto_rotate else "OFF"
            ),
            (
                "SPIN SPEED",
                f"{inertia.get_speed():.1f} deg/s"
            )
        ]

        for index, (label, value) in enumerate(rows):

            self.data_row(
                frame,
                label,
                value,
                x + 14,
                y + 65 + index * 24,
                width - 28,
                self.cyan
            )

        return frame

    def draw_earth_ring(self, frame, globe, mode):

        if not globe.visible:
            return frame

        center = globe.get_center()
        radius = globe.get_radius()

        ring_radius = max(
            1,
            int(radius * 1.10)
        )

        color = self.get_mode_color(mode)

        # Four static HUD arcs.
        # No animation or extra image processing.

        for angle in (0, 90, 180, 270):

            cv2.ellipse(
                frame,
                center,
                (ring_radius, ring_radius),
                0,
                angle + 12,
                angle + 65,
                color,
                1,
                cv2.LINE_AA
            )

        return frame

    def draw_footer(self, frame, instruction):

        height, width = frame.shape[:2]

        x = 12
        y = height - 76

        self.panel(
            frame,
            x,
            y,
            width - 24,
            64
        )

        self.text(
            frame,
            instruction,
            (x + 14, y + 25),
            self.cyan,
            0.55
        )

        self.text(
            frame,
            "Q: Quit | R: Reset | H: Hands | "
            "SPACE: Auto rotation",
            (x + 14, y + 48),
            self.muted,
            0.45
        )

        return frame

    def draw(
        self,
        frame,
        globe,
        renderer,
        inertia,
        fps,
        hand_count,
        mode,
        instruction
    ):

        if mode == "FREE":
            self.draw_earth_ring(
                frame,
                globe,
                mode
            )

        self.draw_status(
            frame,
            fps,
            hand_count,
            globe.state.name,
            mode
        )

        self.draw_telemetry(
            frame,
            globe,
            renderer,
            inertia
        )

        self.draw_footer(
            frame,
            instruction
        )

        return frame
