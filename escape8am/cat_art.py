"""Four-view cat sprites and a shared, continuously animated petting scene."""

from math import ceil, floor, sin, tau
from pathlib import Path

import cv2
import numpy as np
import pygame as pg

from .campus_cats import CAMPUS_CATS, CAT_VIEWS
from .character import rgba_surface
from .paths import ASSETS_DIR


CAT_ASSETS = ASSETS_DIR / "cats"
SHADOW = (16, 25, 39)
SHOULDER_RADIUS = 11.5
HAND_RADIUS = 7.5


def trim_alpha(sprite: pg.Surface) -> pg.Surface:
    return sprite.subsurface(sprite.get_bounding_rect(min_alpha=96)).copy()


def bounded_scale(sprite: pg.Surface, width: int, height: int) -> pg.Surface:
    factor = min(width / sprite.get_width(), height / sprite.get_height())
    size = round(factor * sprite.get_width()), round(factor * sprite.get_height())
    return pg.transform.smoothscale(sprite, size)


def smooth(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3 - 2 * value)


def load_views(filename: Path) -> dict[str, pg.Surface]:
    sheet = pg.image.load(filename)
    # Some tails reach past the center of the sheet. Isolate each complete
    # silhouette before assigning the four positions in the grid.
    mask = (pg.surfarray.array_alpha(sheet).T >= 111).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    figures = sorted(stats[1:], key=lambda stat: stat[cv2.CC_STAT_AREA], reverse=True)[:4]
    if len(figures) != 4:
        raise ValueError(f"Expected four cat views in {filename.name}")
    by_row = sorted(figures, key=lambda stat: stat[1] + stat[3] / 2)
    ordered = sorted(by_row[:2], key=lambda stat: stat[0]) + sorted(by_row[2:], key=lambda stat: stat[0])
    return {
        facing: sheet.subsurface(pg.Rect(*stat[:4]).inflate(4, 4).clip(sheet.get_rect())).copy()
        for facing, stat in zip(CAT_VIEWS, ordered)
    }


class MovingCat:
    """Animate breathing and a small head/tail motion with a continuous warp."""

    def __init__(self, sprite: pg.Surface):
        sprite = bounded_scale(sprite, 116, 76)
        rgb = pg.surfarray.array3d(sprite).transpose(1, 0, 2).astype(np.float32)
        alpha = pg.surfarray.array_alpha(sprite).T.astype(np.float32)
        self.pixels = np.dstack((rgb * (alpha[..., None] / 255), alpha))
        height, width = alpha.shape
        self.x, self.y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        self.height = height
        position = self.x / (width - 1)
        self.head = np.clip((0.46 - position) / 0.23, 0, 1) ** 2
        self.tail = np.clip((position - 0.72) / 0.28, 0, 1) ** 1.8
        self.width = width

    def frame(self, seconds: float, nuzzle: float = 0.0) -> tuple[pg.Surface, np.ndarray]:
        breath = sin(seconds * tau / 1.22)
        tail = sin(seconds * tau / 0.96 + 0.32)
        head = sin(seconds * tau / 1.72 + 0.9)
        # Anchored to the cat's feet, so the body breathes in place.
        above_paws = 1 - self.y / self.height
        map_y = self.y + above_paws * (
            1.4 * breath + (1.4 * head + 3.0 * nuzzle) * self.head + 3.0 * tail * self.tail
        )
        # Move the head slightly toward the palm while keeping the paws planted.
        map_x = self.x + 3.0 * nuzzle * self.head * above_paws
        pixels = cv2.remap(self.pixels, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR)
        alpha = pixels[..., 3]
        rgb = pixels[..., :3] * (255 / np.maximum(alpha[..., None], 1))
        sprite = rgba_surface(
            np.rint(np.clip(rgb, 0, 255)).astype(np.uint8).transpose(1, 0, 2),
            np.rint(np.clip(alpha, 0, 255)).astype(np.uint8).T,
        )
        solid = alpha >= 148
        top = np.argmax(solid, axis=0).astype(np.float32)
        valid = np.flatnonzero(solid.any(axis=0))
        top = np.interp(np.arange(self.width), valid, top[valid])
        top = np.convolve(np.pad(top, (3, 3), mode="edge"), np.ones(7) / 7, mode="valid")
        return sprite, top


def rub_at(seconds: float) -> tuple[float, float, float]:
    """Reach for the crown, rub in place, then pull the hand back."""
    reach = smooth(seconds / 0.38) * (1 - smooth((seconds - 2.68) / 0.32))
    beat = max(0.0, seconds - 0.38) * tau / 0.73
    rub = sin(beat) * reach
    nuzzle = (0.48 + 0.52 * sin(beat - 0.65)) * reach
    return rub, reach, max(0.0, nuzzle)


def draw_arm(
    surface: pg.Surface,
    shoulder: pg.Vector2,
    hand: pg.Vector2,
    reach: float,
    body: pg.Surface,
    body_rect: pg.Rect,
) -> None:
    """Draw the arm as a rounded curve from shoulder to paw."""
    control = pg.Vector2(shoulder.x + 5 + 11 * reach, max(shoulder.y, hand.y) + 23)
    progress = np.linspace(0, 1, 17, dtype=np.float32)
    anchors = np.array((tuple(shoulder), tuple(control), tuple(hand)), dtype=np.float32)
    t = progress[:, None]
    curve = (1 - t)**2 * anchors[0] + 2 * (1 - t) * t * anchors[1] + t**2 * anchors[2]

    margin = SHOULDER_RADIUS + 1
    left, top = (floor(value - margin) for value in curve.min(axis=0))
    right, bottom = (ceil(value + margin) for value in curve.max(axis=0))
    y, x = np.ogrid[top:bottom, left:right]
    edge = np.full((bottom - top, right - left), -np.inf, dtype=np.float32)
    nearest = np.zeros_like(edge)
    center_y = np.zeros_like(edge)
    for index, (start, end) in enumerate(zip(curve, curve[1:])):
        dx, dy = end - start
        fraction = np.clip(((x - start[0]) * dx + (y - start[1]) * dy) / (dx**2 + dy**2), 0, 1)
        position = progress[index] + fraction * (progress[index + 1] - progress[index])
        radius = SHOULDER_RADIUS + (HAND_RADIUS - SHOULDER_RADIUS) * position
        axis_y = start[1] + fraction * dy
        segment_edge = radius - np.hypot(x - start[0] - fraction * dx, y - axis_y)
        closer = segment_edge > edge
        edge[closer] = segment_edge[closer]
        nearest[closer] = position[closer]
        center_y[closer] = axis_y[closer]

    coverage = np.clip(edge + 0.5, 0, 1)
    # Fade the painted shoulder into the body where the two sprites overlap.
    arm_rect = pg.Rect(left, top, right - left, bottom - top)
    overlap = arm_rect.clip(body_rect)
    if overlap:
        body_patch = body.subsurface(overlap.move(-body_rect.x, -body_rect.y))
        body_alpha = pg.surfarray.array_alpha(body_patch).T / 255
        rows = slice(overlap.top - top, overlap.bottom - top)
        cols = slice(overlap.left - left, overlap.right - left)
        shoulder_blend = np.clip((nearest[rows, cols] - 0.04) / 0.43, 0, 1)
        shoulder_blend = shoulder_blend**2 * (3 - 2 * shoulder_blend)
        coverage[rows, cols] *= 1 - body_alpha * (1 - shoulder_blend)

    light = np.clip(0.64 - 0.48 * (y - center_y) / SHOULDER_RADIUS, 0, 1)[..., None]
    gold = np.array((200, 132, 31)) + light * np.array((55, 83, 56))
    brown = np.array((86, 61, 37)) + light * np.array((49, 40, 22))
    blend = np.clip((nearest - 0.71) / 0.29, 0, 1)[..., None]
    blend = blend * blend * (3 - 2 * blend)
    rgb = np.rint(gold + (brown - gold) * blend).astype(np.uint8)
    alpha = np.rint(255 * coverage).astype(np.uint8)
    surface.blit(rgba_surface(rgb.transpose(1, 0, 2), alpha.T), (left, top))


class CatArt:
    def __init__(self):
        self.idle: dict[str, dict[str, dict[int, pg.Surface]]] = {}
        self.moving: dict[str, MovingCat] = {}
        for cat in CAMPUS_CATS:
            views = load_views(CAT_ASSETS / f"{cat.key}.png")
            self.idle[cat.key] = {}
            for facing, sprite in views.items():
                base = bounded_scale(sprite, 76, 50)
                self.idle[cat.key][facing] = {
                    lift: (
                        base if lift == 0
                        else pg.transform.smoothscale(base, (base.get_width(), base.get_height() + lift))
                    ).convert_alpha()
                    for lift in (-1, 0, 1)
                }
            self.moving[cat.key] = MovingCat(views["left"])
        pose = pg.image.load(CAT_ASSETS / "nawa-crouch.png")
        self.crouch = bounded_scale(trim_alpha(pose), 125, 141).convert_alpha()

    def draw_obstacle(self, surface: pg.Surface, key: str, facing: str, x: int, y: int, seconds: float) -> None:
        lift = max(-1, min(1, round(1.3 * sin(seconds * tau / 1.22 + x / 64))))
        sprite = self.idle[key][facing][lift]
        ground = pg.Rect(0, 0, sprite.get_width(), 13)
        ground.center = x, y
        pg.draw.ellipse(surface, SHADOW, ground)
        surface.blit(sprite, sprite.get_rect(midbottom=(x, y + 3)))

    def draw_petting(self, surface: pg.Surface, key: str, seconds: float, box: pg.Rect) -> None:
        base = box.bottom - 41
        rub, reach, nuzzle = rub_at(seconds)
        cat, spine = self.moving[key].frame(seconds, nuzzle)
        cat_rect = cat.get_rect(midbottom=(box.centerx + 30, base))

        change = round(15 * (1 - reach))
        hero = pg.transform.smoothscale(self.crouch, (self.crouch.get_width(), self.crouch.get_height() + change))
        tilt = reach * 4 + rub * 1.25
        shoulder_offset = pg.Vector2(hero.get_width() * .055, -hero.get_height() * .093).rotate(tilt)
        hero = pg.transform.rotozoom(hero, -tilt, 1.0)
        hero_rect = hero.get_rect(midbottom=(box.centerx - 65 + round(4 * reach + 2 * rub), base + 4))
        pg.draw.ellipse(surface, SHADOW, (hero_rect.left + 13, base - 5, hero_rect.width - 27, 17))
        pg.draw.ellipse(surface, SHADOW, (cat_rect.left + 3, base - 7, cat_rect.width - 6, 15))
        surface.blit(hero, hero_rect)
        surface.blit(cat, cat_rect)

        shoulder = pg.Vector2(hero_rect.center) + shoulder_offset
        rest = shoulder + pg.Vector2(25, 15)
        column = (0.207 + 0.049 * rub - 0.014 * nuzzle) * (cat_rect.width - 1)
        y = np.interp(column, np.arange(len(spine)), spine)
        contact = pg.Vector2(cat_rect.left + column, cat_rect.top + y - HAND_RADIUS + 1.5)
        draw_arm(surface, shoulder, rest.lerp(contact, reach), reach, hero, hero_rect)
