"""Render the student's four-view artwork as a 2D turning sprite."""

from dataclasses import dataclass
from math import cos, hypot, pi, sin, tau

import cv2
import numpy as np
import pygame as pg

from .game import Action, Game
from .paths import ASSETS_DIR


SOURCE = ASSETS_DIR / "nawa-views.jpg"
# In spin order: third (back), fourth (right), first (front), second (left).
VIEW_CROPS = (
    (632, 96, 302, 533),
    (940, 96, 228, 533),
    (91, 96, 304, 533),
    (405, 96, 222, 533),
)
SPRITE_HEIGHT = 78


def rgba_surface(rgb: np.ndarray, alpha: np.ndarray) -> pg.Surface:
    surface = pg.Surface(rgb.shape[:2], pg.SRCALPHA)
    pg.surfarray.blit_array(surface, rgb)
    pixels = pg.surfarray.pixels_alpha(surface)
    pixels[:] = alpha
    del pixels
    return surface


def extract_view(sheet: pg.Surface, crop: tuple[int, int, int, int]) -> pg.Surface:
    rgb = pg.surfarray.array3d(sheet.subsurface(crop))
    values = rgb.astype(np.float32)
    brightest = values.max(axis=2)
    chroma = brightest - values.min(axis=2)

    # Keep yellow and dark details while making the pale backdrop transparent.
    alpha = np.maximum((chroma - 13) / 24, (185 - brightest) / 42)
    alpha = np.rint(255 * np.clip(alpha, 0, 1)).astype(np.uint8)
    sprite = rgba_surface(rgb, alpha)
    sprite = sprite.subsurface(sprite.get_bounding_rect(min_alpha=24)).copy()
    width = round(sprite.get_width() / sprite.get_height() * SPRITE_HEIGHT)
    return pg.transform.smoothscale(sprite, (width, SPRITE_HEIGHT))


def with_backpack(sprite: pg.Surface, progress: float) -> pg.Surface:
    """Project a striped mocha backpack around the same turn as the character."""
    scale = 3
    width, height = (size * scale for size in sprite.get_size())
    overlay = pg.Surface((width, height), pg.SRCALPHA)
    bag = (186, 146, 112)
    edge = (112, 77, 54)
    pocket = (211, 173, 135)
    stripe = (251, 226, 190)
    angle = tau * (progress % 1)
    side, rear = sin(angle), cos(angle)

    def point(x: float, y: float) -> tuple[int, int]:
        return round(x * width), round(y * height)

    def line(points, color, thickness: int) -> None:
        pg.draw.lines(overlay, color, False, [point(x, y) for x, y in points], thickness * scale)

    def panel(x: float, y: float, w: float, h: float, color, radius: int) -> None:
        rect = pg.Rect(*point(x, y), *point(w, h))
        pg.draw.rect(overlay, color, rect, border_radius=radius * scale)

    for shoulder in (-1, 1):
        spread = 0.64 + 0.36 * abs(rear)
        center = 0.5 - 0.06 * side
        strap = tuple(
            (center + shoulder * offset * spread, y)
            for offset, y in ((0.14, 0.33), (0.20, 0.43), (0.25, 0.56), (0.23, 0.62))
        )
        opacity = round(255 * (1 - 0.90 * max(0.0, shoulder * side)))
        line(strap, (*edge, opacity), 2)
        line(strap, (*bag, opacity), 1)

    # The pack moves behind the silhouette as the chest comes into view.
    visible = max(0.0, min(1.0, 1 + rear / 0.53))
    bag_width = (0.31 + 0.23 * max(0.0, rear)) * visible
    if bag_width >= 0.038:
        center = 0.5 - 0.30 * side
        left = center - bag_width / 2
        inset = min(0.024, bag_width * 0.15)
        panel(center - bag_width * 0.13, 0.325, bag_width * 0.26, 0.07, edge, 3)
        panel(left, 0.36, bag_width, 0.35, edge, 5)
        panel(left + inset, 0.375, bag_width - 2 * inset, 0.32, bag, 4)
        panel(left + bag_width * 0.13, 0.515, bag_width * 0.74, 0.145, pocket, 3)
        for y in (0.549, 0.586, 0.623):
            line(((left + bag_width * 0.20, y), (left + bag_width * 0.80, y)), stripe, 1)
        if bag_width >= 0.14:
            zip_x = left + bag_width * 0.76
            line(((left + bag_width * 0.24, 0.468), (zip_x, 0.468)), edge, 1)
            line(((zip_x, 0.468), (zip_x, 0.485)), stripe, 1)

    result = sprite.copy()
    result.blit(pg.transform.smoothscale(overlay, sprite.get_size()), (0, 0))
    return result


@dataclass(frozen=True)
class View:
    sprite: pg.Surface
    pixels: np.ndarray
    left: np.ndarray
    right: np.ndarray

    @classmethod
    def from_sprite(cls, sprite: pg.Surface) -> "View":
        rgb = pg.surfarray.array3d(sprite).transpose(1, 0, 2).astype(np.float32)
        alpha = pg.surfarray.array_alpha(sprite).T.astype(np.float32)
        pixels = np.dstack((rgb * (alpha[..., None] / 255), alpha))
        silhouette = alpha > 28
        width = sprite.get_width()
        rows = np.flatnonzero(silhouette.any(axis=1))
        left = np.argmax(silhouette, axis=1)
        right = width - 1 - np.argmax(silhouette[:, ::-1], axis=1)
        # Align the silhouette scanline by scanline before blending the views.
        # This keeps the head and limbs from appearing twice at mid-turn.
        y = np.arange(SPRITE_HEIGHT)
        left = np.interp(y, rows, left[rows]).astype(np.float32)
        right = np.interp(y, rows, right[rows]).astype(np.float32)
        return cls(sprite, pixels, left, np.maximum(left + 1, right))


def warp_to_outline(view: View, position: np.ndarray, rows: np.ndarray) -> np.ndarray:
    source_x = view.left[:, None] + position * (view.right - view.left)[:, None]
    return cv2.remap(view.pixels, source_x, rows, cv2.INTER_LINEAR)


def blend_views(first: View, second: View, fraction: float) -> pg.Surface:
    if fraction == 0:
        return first.sprite
    quarter_turn = fraction * pi / 2
    first_width = first.sprite.get_width()
    second_width = second.sprite.get_width()
    width = round(hypot(first_width * cos(quarter_turn), second_width * sin(quarter_turn)))
    weight = fraction * fraction * (3 - 2 * fraction)

    left = (first.left / (first_width - 1) * (1 - weight)
            + second.left / (second_width - 1) * weight) * (width - 1)
    right = (first.right / (first_width - 1) * (1 - weight)
             + second.right / (second_width - 1) * weight) * (width - 1)
    columns = np.arange(width, dtype=np.float32)[None, :]
    position = (columns - left[:, None]) / (right - left)[:, None]
    rows = np.broadcast_to(np.arange(SPRITE_HEIGHT, dtype=np.float32)[:, None], (SPRITE_HEIGHT, width))
    pixels = (warp_to_outline(first, position, rows) * (1 - weight)
              + warp_to_outline(second, position, rows) * weight)

    alpha = pixels[..., 3]
    rgb = pixels[..., :3] * (255 / np.maximum(alpha[..., None], 1))
    return rgba_surface(
        np.rint(np.clip(rgb, 0, 255)).astype(np.uint8).transpose(1, 0, 2),
        np.rint(np.clip(alpha, 0, 255)).astype(np.uint8).T,
    )


class RunnerArt:
    def __init__(self):
        sheet = pg.image.load(SOURCE)
        self.views = tuple(View.from_sprite(extract_view(sheet, crop)) for crop in VIEW_CROPS)
        self.back = with_backpack(self.views[0].sprite, 0.0)
        self.slide = pg.transform.smoothscale(self.back, (self.back.get_width() + 15, 38))

    def jump_frame(self, progress: float) -> pg.Surface:
        # Sample the exact jump phase instead of stepping through a sprite timer.
        if progress <= 0 or progress >= 1:
            return self.back
        turn = 4 * progress
        view = int(turn)
        pose = blend_views(self.views[view], self.views[(view + 1) % 4], turn % 1)
        return with_backpack(pose, progress)

    def draw(self, surface: pg.Surface, x: int, y: int, game: Game) -> None:
        progress = game.jump_progress
        height = game.height
        shadow_width = round(49 - height * 0.24)
        pg.draw.ellipse(surface, (24, 38, 54), (x - shadow_width // 2, y - 3, shadow_width, 13))
        stride = abs(sin(game.distance / 205 * tau))
        foot_y = y - round(height + 3 * stride)
        if progress is not None:
            sprite = self.jump_frame(progress)
        elif game.action is Action.SLIDE:
            sprite = self.slide
        else:
            sprite = self.back
        surface.blit(sprite, sprite.get_rect(midbottom=(x, foot_y)))
