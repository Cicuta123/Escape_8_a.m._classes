"""Windows entry point for Escape the 8 AM Class."""

import argparse
import os
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

import pygame as pg

from escape8am.game import (
    HEIGHT,
    PLAYER_LEFT,
    PLAYER_RIGHT,
    RUN_DURATION,
    WIDTH,
    Action,
    Game,
    Scene,
)
from escape8am.gestures import GestureInput
from escape8am.presentation import (
    GESTURE_NAMES,
    PAUSE_BUTTON,
    RETRY_BUTTON,
    START_BUTTON,
    TITLE_BUTTON,
    Screen,
)
from escape8am.sound import Sounds

if TYPE_CHECKING:
    from escape8am.hand_tracking import Frame


@dataclass
class Calibration:
    stage: int = 0
    ready_since: float | None = None
    left: float = 0.0
    message: str = ""

    def begin(self) -> None:
        self.stage = 1
        self.ready_since = None
        self.message = "Point comfortably to the left and hold."

    def update(self, steering: bool, x: float, now: float, controls: GestureInput) -> None:
        if not self.stage:
            return
        if not steering:
            self.ready_since = None
            return
        if self.stage == 2 and x - self.left < 0.16:
            self.ready_since = None
            return
        if self.ready_since is None:
            self.ready_since = now
            return
        if now - self.ready_since < 0.65:
            return
        self.ready_since = None
        if self.stage == 1:
            self.left = x
            self.stage = 2
            self.message = "Move your finger to the right and hold."
        elif controls.set_range(self.left, x):
            self.stage = 0
            self.message = "Calibrated. Point to start, or press Enter."


class App:
    def __init__(self, arguments: argparse.Namespace):
        pg.mixer.pre_init(22050, -16, 1, 512)
        pg.init()
        pg.display.set_caption("Escape the 8 AM Class")
        self.window = pg.display.set_mode((WIDTH, HEIGHT), pg.RESIZABLE)
        self.screen = Screen()
        self.clock = pg.time.Clock()
        self.audio = Sounds(arguments.mute)
        self.game = Game(duration=arguments.duration, notify=self.audio.play)
        self.controls = GestureInput()
        self.calibration = Calibration()
        self.camera_index = arguments.camera
        self.camera = None
        self.camera_enabled = not arguments.no_camera
        self.frame: Frame | None = None
        self.frame_stamp = -1.0
        self.dwell_start: float | None = None
        self.dwell = 0.0
        self.last_pointer = (-1, -1)
        self.desktop_target = float(WIDTH / 2)
        self.fullscreen = False
        self.running = True
        if self.camera_enabled:
            self.start_camera()

    def start_camera(self) -> None:
        try:
            from escape8am.hand_tracking import HandCamera

            self.camera = HandCamera(self.camera_index)
        except ImportError as error:
            print(f"Camera dependencies are unavailable: {error}", flush=True)
            self.camera_enabled = False

    def start_run(self) -> None:
        self.calibration = Calibration()
        self.dwell_start = None
        self.dwell = 0.0
        self.desktop_target = (PLAYER_LEFT + PLAYER_RIGHT) / 2
        self.controls.target = None
        self.game.start()

    def toggle_camera(self) -> None:
        self.camera_enabled = not self.camera_enabled
        self.game.tracking_hold = False
        self.calibration = Calibration()
        self.desktop_target = self.game.player_x
        self.dwell_start = None
        self.dwell = 0
        self.controls = GestureInput(left=self.controls.left, right=self.controls.right)
        self.frame = None
        self.frame_stamp = -1
        if self.camera is not None:
            self.camera.close()
            self.camera = None
        if self.camera_enabled:
            self.start_camera()

    def viewport(self) -> pg.Rect:
        width, height = self.window.get_size()
        scale = min(width / WIDTH, height / HEIGHT)
        result = pg.Rect(0, 0, max(1, round(WIDTH * scale)), max(1, round(HEIGHT * scale)))
        result.center = (width // 2, height // 2)
        return result

    def window_point(self, screen_position: tuple[int, int]) -> tuple[int, int]:
        view = self.viewport()
        return (round((screen_position[0] - view.left) * WIDTH / view.width),
                round((screen_position[1] - view.top) * HEIGHT / view.height))

    def handle_key(self, key: int) -> None:
        scene = self.game.scene
        if key == pg.K_F11:
            self.fullscreen = not self.fullscreen
            mode = pg.FULLSCREEN if self.fullscreen else pg.RESIZABLE
            self.window = pg.display.set_mode((0, 0) if self.fullscreen else (WIDTH, HEIGHT), mode)
        elif key == pg.K_ESCAPE:
            if scene is Scene.TITLE:
                self.running = False
            else:
                self.dwell_start = None
                self.game.change_scene(Scene.TITLE)
        elif key == pg.K_k:
            self.toggle_camera()
        elif key == pg.K_c and self.camera_enabled and scene in (Scene.TITLE, Scene.PAUSED):
            self.calibration.begin()
        elif key in (pg.K_RETURN, pg.K_r) and scene in (Scene.TITLE, Scene.ABSENT):
            self.start_run()
        elif key == pg.K_p:
            self.game.control(Action.PAUSE)
        elif key == pg.K_SPACE:
            self.game.control(Action.JUMP)
        elif key == pg.K_DOWN:
            self.game.control(Action.SLIDE)

    def handle_click(self, point: tuple[int, int]) -> None:
        scene = self.game.scene
        if scene is Scene.TITLE and START_BUTTON.collidepoint(point):
            self.start_run()
        elif scene is Scene.PAUSED and PAUSE_BUTTON.collidepoint(point):
            self.game.control(Action.PAUSE)
        elif scene is Scene.ABSENT:
            if RETRY_BUTTON.collidepoint(point):
                self.start_run()
            elif TITLE_BUTTON.collidepoint(point):
                self.game.change_scene(Scene.TITLE)

    def read_camera(self, now: float) -> tuple[float | None, str]:
        if self.camera is not None:
            self.frame = self.camera.latest()
        if self.frame and self.frame.timestamp != self.frame_stamp:
            self.frame_stamp = self.frame.timestamp
            points = self.frame.points or []
            action = self.controls.feed(points, self.frame_stamp)
            x = points[8][0] if points else 0.0
            self.calibration.update(self.controls.steering, x, now, self.controls)
            if action is not None and self.calibration.stage == 0:
                if self.game.scene is Scene.ABSENT and self.game.scene_time >= 0.6:
                    if action is Action.PAUSE:
                        self.start_run()
                else:
                    self.game.control(action)

        fresh = now - self.controls.last_seen < 0.55
        if self.game.scene is Scene.TITLE:
            if fresh and self.controls.steering and not self.calibration.stage:
                if self.dwell_start is None:
                    self.dwell_start = now
                self.dwell = min(1.0, (now - self.dwell_start) / 0.9)
                if self.dwell >= 1.0:
                    self.start_run()
            else:
                self.dwell = 0
                self.dwell_start = None
        self.game.tracking_hold = self.game.scene is Scene.RUN and not fresh
        if fresh and self.controls.candidate:
            label = GESTURE_NAMES[self.controls.candidate]
        elif fresh and self.controls.steering:
            label = "Index finger: steer"
        elif fresh and self.frame and self.frame.points:
            label = "Point to steer"
        else:
            label = ""
        return self.controls.target if fresh else None, label

    def read_desktop(self, dt: float, pointer: tuple[int, int]) -> float:
        self.game.tracking_hold = False
        keys = pg.key.get_pressed()
        direction = int(keys[pg.K_RIGHT] or keys[pg.K_d]) - int(keys[pg.K_LEFT] or keys[pg.K_a])
        if direction:
            self.desktop_target += 700 * dt * direction
        elif pointer != self.last_pointer and PLAYER_LEFT <= pointer[0] <= PLAYER_RIGHT and 78 <= pointer[1] <= HEIGHT:
            self.desktop_target = pointer[0]
        self.last_pointer = pointer
        self.desktop_target = max(PLAYER_LEFT, min(PLAYER_RIGHT, self.desktop_target))
        return self.desktop_target

    def run(self) -> None:
        try:
            while self.running:
                dt = min(self.clock.tick(60) / 1000.0, 0.05)
                for event in pg.event.get():
                    if event.type == pg.QUIT:
                        self.running = False
                    elif event.type == pg.KEYDOWN:
                        self.handle_key(event.key)
                    elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                        self.handle_click(self.window_point(event.pos))
                pointer = self.window_point(pg.mouse.get_pos())
                if self.camera_enabled:
                    target, gesture = self.read_camera(monotonic())
                else:
                    target, gesture = self.read_desktop(dt, pointer), ""
                self.game.update(dt, target)
                surface = self.screen.render(
                    self.game, pointer, self.frame, gesture, self.camera_enabled,
                    self.dwell, self.calibration.message,
                )
                view = self.viewport()
                self.window.fill((10, 15, 26))
                image = surface if view.size == surface.get_size() else pg.transform.smoothscale(surface, view.size)
                self.window.blit(image, view)
                pg.display.flip()
        finally:
            if self.camera is not None:
                self.camera.close()
            pg.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Escape the 8 AM Class - a webcam-controlled runner")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--no-camera", action="store_true", help="start with keyboard and mouse")
    parser.add_argument("--mute", action="store_true", help="mute audio")
    parser.add_argument("--duration", type=float, default=RUN_DURATION, help="run length in seconds (default: 60)")
    arguments = parser.parse_args()
    if not 4 <= arguments.duration <= 180:
        parser.error("--duration must be between 4 and 180")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    App(arguments).run()


if __name__ == "__main__":
    main()
