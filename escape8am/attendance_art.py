"""Attendance card artwork, animation, and display-size scaling."""

from functools import lru_cache

import pygame as pg

from .game import ATTENDANCE_FADE_DURATION, ATTENDANCE_RISE_DURATION, HEIGHT, Game, Scene
from .paths import ASSETS_DIR


ATTENDANCE_TOP = 8
ATTENDANCE_HEIGHT = 608


class AttendanceArt:
    def __init__(self) -> None:
        self.signed_in_card = self._load_card("signed-in")
        self.absent_card = self._load_card("absent")

    @staticmethod
    def _load_card(status: str) -> pg.Surface:
        image = pg.image.load(ASSETS_DIR / f"attendance-{status}.png").convert()
        # Keep the attendance details and trim the empty space below the footer.
        visible_height = round(image.get_height() * 0.85)
        return image.subsurface((0, 0, image.get_width(), visible_height))

    @lru_cache(maxsize=4)
    def _scaled_cards(self, height: int) -> tuple[pg.Surface, pg.Surface]:
        width = max(1, round(height * self.signed_in_card.get_width() / self.signed_in_card.get_height()))
        size = (width, height)
        signed_in = pg.transform.smoothscale(self.signed_in_card, size)
        absent = pg.transform.smoothscale(self.absent_card, size)
        return signed_in, absent

    def draw(self, output: pg.Surface, game: Game, center_x: int | None = None) -> None:
        scale = output.get_height() / HEIGHT
        signed_in, absent = self._scaled_cards(max(1, round(ATTENDANCE_HEIGHT * scale)))
        card = signed_in if game.escaped else absent
        cx = output.get_width() // 2 if center_x is None else center_x
        top = round(ATTENDANCE_TOP * scale)
        rect = card.get_rect(midtop=(cx, top))
        is_failure = game.scene is Scene.ABSENT and not game.escaped
        if game.scene is Scene.SUCCESS or is_failure:
            progress = min(1.0, game.scene_time / ATTENDANCE_RISE_DURATION)
            ease = progress**2 * (3 - 2 * progress)
            rect.top += round((output.get_height() - rect.top) * (1 - ease))

        output.blit(card, rect)
        if game.scene is Scene.ABSENT and game.escaped:
            fade = min(1.0, game.scene_time / ATTENDANCE_FADE_DURATION)
            absent.set_alpha(round(255 * fade))
            output.blit(absent, rect)
            absent.set_alpha(None)
