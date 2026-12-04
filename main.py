"""Windows entry point for Escape the 8 AM Class."""

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import TYPE_CHECKING

import pygame as pg

from escape8am.game import (
    HEIGHT,
    RUN_DURATION,
    WIDTH,
    Action,
    Game,
    Scene,
)
from escape8am.gestures import START_HOLD_SECONDS, GestureInput
from escape8am.presentation import GESTURE_NAMES, Screen
from escape8am.sound import Sounds

if TYPE_CHECKING:
    from escape8am.hand_tracking import Frame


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
        self.camera_index = arguments.camera
        self.frame: Frame | None = None
        self.frame_stamp = -1.0
        self.dwell_start: float | None = None
        self.dwell = 0.0
        self.running = True
        self.camera = self.start_camera()

    def start_camera(self):
        try:
            from escape8am.hand_tracking import HandCamera

            return HandCamera(self.camera_index)
        except ImportError as error:
            pg.quit()
            raise SystemExit(f"Camera dependencies unavailable. Run Install.cmd. {error}") from error

    def start_run(self) -> None:
        self.dwell_start = None
        self.dwell = 0.0
        self.controls.target = None
        self.game.start()

    def viewport(self) -> pg.Rect:
        width, height = self.window.get_size()
        scale = min(width / WIDTH, height / HEIGHT)
        result = pg.Rect(0, 0, max(1, round(WIDTH * scale)), max(1, round(HEIGHT * scale)))
        result.center = (width // 2, height // 2)
        return result

    def read_camera(self, now: float) -> tuple[float | None, str]:
        self.frame = self.camera.latest()
        if self.frame and self.frame.timestamp != self.frame_stamp:
            self.frame_stamp = self.frame.timestamp
            points = self.frame.points or []
            action = self.controls.feed(points, self.frame_stamp)
            if action is not None:
                if self.game.ending_ready:
                    if action is Action.PAUSE:
                        self.start_run()
                else:
                    self.game.control(action)

        fresh = now - self.controls.last_seen < 0.55
        if self.game.scene is Scene.TITLE:
            if fresh and self.controls.steering:
                if self.dwell_start is None:
                    self.dwell_start = now
                self.dwell = min(1.0, (now - self.dwell_start) / START_HOLD_SECONDS)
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

    def run(self) -> None:
        try:
            while self.running:
                dt = min(self.clock.tick(60) / 1000.0, 0.05)
                for event in pg.event.get():
                    if event.type == pg.QUIT:
                        self.running = False
                target, gesture = self.read_camera(monotonic())
                self.game.update(dt, target)
                view = self.viewport()
                surface = self.screen.render(
                    self.game, self.frame, gesture, self.dwell, output_size=view.size,
                )
                self.window.fill((10, 15, 26))
                image = surface if view.size == surface.get_size() else pg.transform.smoothscale(surface, view.size)
                self.window.blit(image, view)
                pg.display.flip()
        finally:
            self.camera.close()
            pg.quit()


SAVED_SETTINGS_LINE = re.compile(rb"^rem Saved game settings: ([^\r\n]*)", re.MULTILINE)


def load_saved_settings(launcher: Path) -> dict:
    match = SAVED_SETTINGS_LINE.search(launcher.read_bytes())
    if match is None:
        raise ValueError("The saved settings line is missing from Play.cmd.")
    settings = json.loads(match.group(1))
    if (not isinstance(settings, dict)
            or type(settings.get("camera", 0)) is not int
            or type(settings.get("duration", RUN_DURATION)) not in (int, float)
            or type(settings.get("mute", False)) is not bool):
        raise ValueError("Play.cmd contains invalid saved game settings.")
    return settings


def save_settings(launcher: Path, settings: dict) -> None:
    encoded = json.dumps(settings).encode("ascii")
    original = launcher.read_bytes()
    updated, count = SAVED_SETTINGS_LINE.subn(b"rem Saved game settings: " + encoded, original, count=1)
    if count != 1:
        raise ValueError("The saved settings line is missing from Play.cmd.")
    with NamedTemporaryFile(dir=launcher.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            temp.write(updated)
            temp.close()
            temporary_path.replace(launcher)
        finally:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Escape the 8 AM Class - a webcam-controlled runner")
    launcher_path = os.environ.get("ESCAPE8AM_LAUNCHER")
    launcher = Path(launcher_path) if launcher_path else None
    try:
        saved = load_saved_settings(launcher) if launcher else {}
    except (OSError, ValueError) as error:
        parser.error(str(error))

    parser.add_argument("--camera", type=int, default=saved.get("camera", 0), help="camera index")
    audio = parser.add_mutually_exclusive_group()
    audio.add_argument("--mute", dest="mute", action="store_true", help="mute audio")
    audio.add_argument("--unmute", dest="mute", action="store_false", help="enable audio")
    parser.set_defaults(mute=saved.get("mute", False))
    parser.add_argument("--duration", type=float, default=saved.get("duration", RUN_DURATION),
                        help="run length in seconds")
    arguments = parser.parse_args()
    if not 4 <= arguments.duration <= 180:
        parser.error("--duration must be between 4 and 180")
    settings = vars(arguments)
    previous = {
        "camera": saved.get("camera", 0),
        "duration": saved.get("duration", RUN_DURATION),
        "mute": saved.get("mute", False),
    }
    if launcher and settings != previous:
        try:
            save_settings(launcher, settings)
        except (OSError, ValueError) as error:
            parser.error(f"Could not save game settings: {error}")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    app = App(arguments)
    print(f"Run time limit: {app.game.duration:g} seconds", flush=True)
    app.run()


if __name__ == "__main__":
    main()
