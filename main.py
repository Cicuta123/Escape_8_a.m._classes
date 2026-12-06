"""Entry point for Escape the 8 AM Class."""

import argparse
import os
import sys
from time import monotonic
from typing import TYPE_CHECKING

import pygame as pg

from escape8am.game import HEIGHT, WIDTH, BRIDGE_LENGTH, PLAYER_Y, Action, Game, Scene
from escape8am.gestures import START_HOLD_SECONDS, GestureInput
from escape8am.presentation import GESTURE_NAMES, Screen
from escape8am.sound import Sounds

if TYPE_CHECKING:
    from escape8am.hand_tracking import Frame, HandCamera


TRACKING_TIMEOUT = 0.55


class App:
    def __init__(self) -> None:
        pg.mixer.pre_init(22050, -16, 1, 512)
        pg.init()
        pg.display.set_caption("Escape the 8 AM Class")
        self.window = pg.display.set_mode((WIDTH, HEIGHT), pg.RESIZABLE)
        self.screen = Screen()
        self.clock = pg.time.Clock()
        self.audio = Sounds()
        self.game = Game(notify=self.audio.play)
        self.controls = GestureInput()
        self.frame: Frame | None = None
        self.frame_stamp = -1.0
        self.start_hold_since: float | None = None
        self.start_progress = 0.0
        self.running = True
        self.camera = self.start_camera()

    def start_camera(self) -> "HandCamera":
        try:
            from escape8am.hand_tracking import HandCamera

            return HandCamera()
        except ImportError as error:
            pg.quit()
            installer = "bash Play.command" if sys.platform == "darwin" else "Install.cmd"
            raise SystemExit(f"Camera dependencies unavailable. Run {installer}. {error}") from error

    def start_run(self) -> None:
        self.start_hold_since = None
        self.start_progress = 0.0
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
            if action is not None and not self.game.ending_ready:
                self.game.control(action)
            elif action is Action.PAUSE:
                self.start_run()

        fresh = now - self.controls.last_seen < TRACKING_TIMEOUT
        if self.game.scene is Scene.TITLE:
            self._update_start_hold(now, pointing=fresh and self.controls.steering)
        self.game.tracking_hold = self.game.scene is Scene.RUN and not fresh
        if not fresh:
            return None, ""
        conf = f" ({round(self.controls.confidence * 100)}%)" if self.controls.classifier.ready and self.controls.confidence > 0 else ""
        if self.controls.candidate:
            label = f"{GESTURE_NAMES[self.controls.candidate]}{conf}"
        elif self.controls.steering:
            label = f"Index finger: steer{conf}"
        elif self.frame and self.frame.points:
            label = "Point to steer"
        else:
            label = ""
        return self.controls.target, label

    def _update_start_hold(self, now: float, pointing: bool) -> None:
        if not pointing:
            self.start_hold_since = None
            self.start_progress = 0.0
            return
        if self.start_hold_since is None:
            self.start_hold_since = now
        elapsed = now - self.start_hold_since
        self.start_progress = min(1.0, elapsed / START_HOLD_SECONDS)
        if self.start_progress >= 1.0:
            self.start_run()

    def run(self) -> None:
        try:
            while self.running:
                dt = min(self.clock.tick(60) / 1000.0, 0.05)
                for event in pg.event.get():
                    if event.type == pg.QUIT:
                        self.running = False
                target, gesture = self.read_camera(monotonic())
                self.game.update(dt, target)
                self.audio.update_scene(self.game.scene.name)
                self.audio.update_music(self.game.scene.name, self.game.tracking_hold)
                self.audio.update_dorm_steps(self.game.scene.name, self.game.scene_time)
                self.audio.update_petting(dt, self.game.scene is Scene.PETTING)
                bridge_start = self.game.bridge_start_distance
                on_bridge = (
                    bridge_start is not None
                    and PLAYER_Y <= self.game.distance - bridge_start <= PLAYER_Y + BRIDGE_LENGTH
                    and self.game.scene in (Scene.RUN, Scene.PETTING)
                    and not self.game.tracking_hold
                )
                self.audio.update_bridge(dt, on_bridge)
                view = self.viewport()
                surface = self.screen.render(
                    self.game, self.frame, gesture, self.start_progress, output_size=view.size,
                )
                if view.size != self.window.get_size():
                    self.window.fill((10, 15, 26))
                image = surface if view.size == surface.get_size() else pg.transform.scale(surface, view.size)
                self.window.blit(image, view)
                pg.display.flip()
        finally:
            self.camera.close()
            pg.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Escape the 8 AM Class - a webcam-controlled runner")
    parser.parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    app = App()
    print(f"Run time limit: {app.game.duration:g} seconds", flush=True)
    app.run()


if __name__ == "__main__":
    main()
