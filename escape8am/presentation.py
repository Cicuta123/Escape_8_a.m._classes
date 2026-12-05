"""Draw the campus title screen, gameplay, and attendance endings."""

from functools import lru_cache
from os import name as os_name
from pathlib import Path
from typing import TYPE_CHECKING

import pygame as pg

from .attendance_art import AttendanceArt
from .cat_art import CatArt
from .character import RunnerArt
from .game import (
    CURVED_ROOF_BUILDINGS, HEIGHT, LANES, OBSTACLE_STYLES, PLAYER_Y,
    PET_DURATION, ROAD_LEFT, ROAD_RIGHT, START_SPEED, WIDTH,
    Action, Game, Scene,
)
from .gestures import START_HOLD_SECONDS
from .paths import ASSETS_DIR

if TYPE_CHECKING:
    from .hand_tracking import Frame


INK = (18, 26, 43)
PANEL = (25, 37, 57)
PANEL_LIGHT = (38, 54, 75)
BORDER = (58, 79, 106)
PAPER = (243, 246, 250)
MUTED = (164, 181, 201)
CYAN = (113, 229, 215)
AMBER = (255, 203, 110)
CREAM = (255, 246, 228)
NAVY = (17, 43, 72)
TERRACOTTA = (173, 62, 39)
GREEN = (29, 107, 84)
QUIET_INK = (88, 76, 66)
STONE = (234, 217, 192)
MORTAR = (202, 171, 140)
BRICK = (188, 104, 75)
BRICK_EDGE = (136, 72, 51)
LANE_MARK = (255, 247, 225)
WARM_SHADOW = (145, 113, 84)
BAR_TRACK = (208, 224, 211)

TITLE_BACKGROUND = ASSETS_DIR / "campus-gate.jpg"
COURTYARD_BACKGROUND = ASSETS_DIR / "campus-courtyard.jpg"
GESTURE_ICONS = ASSETS_DIR / "gesture-icons.png"
ICON_WIDTH = 48
CAMERA_PANEL = pg.Rect(843, 85, 254, 285)
CAMERA_RECT = pg.Rect(858, 128, 224, 168)
LANE_DIVIDERS = tuple((left + right) // 2 for left, right in zip(LANES, LANES[1:]))
GESTURE_GUIDE = (
    ("Index finger", "Dodge buildings", "Point to steer"),
    ("V sign", "Jump over quiz papers", "V sign to jump"),
    ("Make a fist", "Slide under banners", "Fist to slide"),
    ("Open palm", "Pause or resume", "Open palm to pause"),
)
FINGERS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
           (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))
CAMPUS_SHEET = ASSETS_DIR / "campus-buildings.png"
ROLL_CALL_CAPTION = "Teacher: Where is Nai Wa?"
CURVED_ROOF_CROP = (75, 101, 742, 752)
LIBRARY_CROP = (897, 73, 842, 779)
GESTURE_NAMES = {Action.JUMP: "V sign: jump", Action.SLIDE: "Fist: slide", Action.PAUSE: "Open palm: pause / resume"}


def use_font(*, heading=False) -> str | None:
    if os_name == "nt":
        font_dir = Path("C:/Windows/Fonts")
        candidates = ("cambriab.ttf", "georgiab.ttf") if heading else ("segoeui.ttf", "arial.ttf")
        return next((str(font_dir / name) for name in candidates if (font_dir / name).is_file()), None)

    family = "Cambria,Georgia,DejaVu Serif" if heading else "Segoe UI,Arial,DejaVu Sans"
    return pg.font.match_font(family, bold=heading)


class Screen:
    def __init__(self) -> None:
        self.surface = pg.Surface((WIDTH, HEIGHT))
        self.runner_art = RunnerArt()
        self.cat_art = CatArt()
        self.buildings = self._load_buildings()
        self.attendance_art = AttendanceArt()
        self.font_path = use_font()
        self.heading_font = use_font(heading=True)
        self.fonts: dict[tuple[int, bool, bool], pg.font.Font] = {}
        self.preview: pg.Surface | None = None
        self.preview_stamp = -1.0
        self.dim = pg.Surface((WIDTH, HEIGHT), pg.SRCALPHA)
        self.dim.fill((9, 15, 30, 174))
        self.title_background = self._load_title_background()
        self.gesture_icons = pg.image.load(GESTURE_ICONS).convert_alpha()
        self.courtyard = self._build_courtyard()

    @lru_cache(maxsize=384)
    def _text_image(self, value: str, size: int, color, bold: bool, heading=False) -> pg.Surface:
        key = (size, bold, heading)
        if key not in self.fonts:
            font_path = self.heading_font if heading else self.font_path
            self.fonts[key] = pg.font.Font(font_path, size)
            self.fonts[key].set_bold(bold if not heading else font_path is None)
        return self.fonts[key].render(value, True, color)

    def text(self, value: str, x: int, y: int, size: int = 22, color=PAPER, bold=False, center=False, *, heading=False) -> None:
        image = self._text_image(value, size, color, bold, heading)
        area = image.get_rect(center=(x, y)) if center else image.get_rect(topleft=(x, y))
        self.surface.blit(image, area)

    def box(self, color, rect, radius=12, border=None) -> None:
        pg.draw.rect(self.surface, color, rect, border_radius=radius)
        if border:
            pg.draw.rect(self.surface, border, rect, width=1, border_radius=radius)

    def progress_bar(self, rect: pg.Rect, fraction: float, track, fill, *, minimum_width=0) -> None:
        radius = rect.height // 2
        self.box(track, rect, radius)
        width = max(minimum_width, round(rect.width * fraction))
        if width:
            self.box(fill, (rect.x, rect.y, width, rect.height), radius)

    def campus_card(self, rect, radius=15) -> None:
        pg.draw.rect(self.surface, WARM_SHADOW, pg.Rect(rect).move(2, 3), border_radius=radius)
        pg.draw.rect(self.surface, CREAM, rect, border_radius=radius)
        pg.draw.rect(self.surface, NAVY, rect, width=2, border_radius=radius)

    @staticmethod
    def _load_title_background() -> pg.Surface:
        photo = pg.image.load(TITLE_BACKGROUND).convert()
        crop_height = round(photo.get_width() * HEIGHT / WIDTH)
        # Bias the crop toward the foreground sign.
        top = round((photo.get_height() - crop_height) * 0.65)
        crop = photo.subsurface((0, top, photo.get_width(), crop_height))
        return pg.transform.smoothscale(crop, (WIDTH, HEIGHT))

    @staticmethod
    def _build_courtyard() -> pg.Surface:
        photo = pg.image.load(COURTYARD_BACKGROUND).convert()
        base = pg.transform.smoothscale(photo, (WIDTH, HEIGHT))
        pg.draw.rect(base, BRICK, (ROAD_LEFT - 16, 0, ROAD_RIGHT - ROAD_LEFT + 32, HEIGHT))
        pg.draw.rect(base, STONE, (ROAD_LEFT, 0, ROAD_RIGHT - ROAD_LEFT, HEIGHT))
        for x in (ROAD_LEFT - 16, ROAD_LEFT, ROAD_RIGHT, ROAD_RIGHT + 15):
            pg.draw.line(base, BRICK_EDGE, (x, 0), (x, HEIGHT))
        return base

    def corridor(self, game: Game) -> None:
        self._draw_scrolling_road(game.distance, game.progress)
        for obstacle in game.obstacles:
            x, y = obstacle.x, int(obstacle.y)
            if obstacle.cat is None:
                self.obstacle(obstacle.kind, x, y)
            else:
                self.cat_art.draw_obstacle(self.surface, obstacle.cat.key, obstacle.facing, x, y, game.elapsed)
                self.cat_label(obstacle.cat.name, x, y + 18)
        self.runner_art.draw(self.surface, int(game.player_x), PLAYER_Y, game)

    def _draw_scrolling_road(self, distance: float, progress: float) -> None:
        self.surface.blit(self.courtyard, (0, 0))
        tile_height = 54
        offset = int(distance) % (tile_height * 2)
        for row, y in enumerate(range(offset - tile_height * 2, HEIGHT, tile_height)):
            pg.draw.line(self.surface, MORTAR, (ROAD_LEFT + 1, y), (ROAD_RIGHT - 1, y))
            start_x = ROAD_LEFT + (72 if row % 2 else 24)
            for x in range(start_x, ROAD_RIGHT, 96):
                pg.draw.line(self.surface, MORTAR, (x, y), (x, y + tile_height))
            for x in (ROAD_LEFT - 15, ROAD_RIGHT + 1):
                pg.draw.line(self.surface, BRICK_EDGE, (x, y), (x + 14, y))
            if row % 2 == 0:
                for x in LANE_DIVIDERS:
                    self.box(LANE_MARK, (x - 2, y + 16, 4, 34), 2)
                for x in (ROAD_LEFT - 11, ROAD_RIGHT + 6):
                    self.box(CREAM, (x, y + 12, 5, 30), 2)
        for x in range(ROAD_LEFT + 2, ROAD_RIGHT - 8, 22):
            pg.draw.line(self.surface, LANE_MARK, (x, PLAYER_Y), (x + 9, PLAYER_Y), 2)
        if progress > 0.91:
            finish_y = int(20 + (progress - 0.91) / 0.09 * (PLAYER_Y - 20))
            for index in range(20):
                self.box(CREAM if index % 2 else GREEN, (ROAD_LEFT + index * 30, finish_y, 28, 12), 2)

    @staticmethod
    def _load_buildings() -> dict[str, pg.Surface]:
        sheet = pg.image.load(CAMPUS_SHEET)
        sprites = {}
        for key, crop in ((CURVED_ROOF_BUILDINGS[0], CURVED_ROOF_CROP), ("A3", LIBRARY_CROP)):
            building = sheet.subsurface(crop)
            width = 2 * OBSTACLE_STYLES[key].half_width
            height = round(width * building.get_height() / building.get_width())
            sprites[key] = pg.transform.smoothscale(building, (width, height))
        curved_roof = sprites[CURVED_ROOF_BUILDINGS[0]]
        sprites.update(dict.fromkeys(CURVED_ROOF_BUILDINGS, curved_roof))
        return sprites

    def obstacle(self, kind: str, x: int, y: int) -> None:
        if kind in self.buildings:
            building = self.buildings[kind]
            footprint = building.get_rect(midbottom=(x, y + 6))
            shadow = pg.Rect(footprint.left + 5, y - 7, footprint.width - 10, 19)
            pg.draw.ellipse(self.surface, WARM_SHADOW, shadow)
            self.surface.blit(building, footprint)
            self.obstacle_hint(f"{kind} | DODGE", x, footprint.top - 13, building=True)
            return
        instruction = OBSTACLE_STYLES[kind].instruction
        if kind == "pop_quiz":
            self._draw_pop_quiz(x, y)
            hint_y = y - 47
        elif kind == "attendance_banner":
            self._draw_attendance_banner(x, y)
            hint_y = y - 79
        else:
            raise ValueError(f"No drawing defined for obstacle {kind!r}")
        self.obstacle_hint(instruction, x, hint_y)

    def obstacle_hint(self, label: str, x: int, y: int, *, building=False) -> None:
        fill, ink = (NAVY, CREAM) if building else (CREAM, NAVY)
        text = self._text_image(label, 13, ink, True)
        rect = text.get_rect(center=(x, y))
        self.box(fill, rect.inflate(12, 5), 6, NAVY)
        self.surface.blit(text, rect)

    def _draw_pop_quiz(self, x: int, y: int) -> None:
        def sheet_shape(points: tuple[tuple[int, int], ...], fill: tuple[int, int, int]) -> None:
            outline = [(x + dx, y + dy) for dx, dy in points]
            pg.draw.polygon(self.surface, fill, outline)
            pg.draw.polygon(self.surface, INK, outline, 1)

        pg.draw.ellipse(self.surface, WARM_SHADOW, (x - 64, y - 4, 128, 15))
        # The tilted folder gives the otherwise flat papers some height.
        sheet_shape(((-57, 2), (-44, -27), (-28, -29), (-24, -34), (-10, -35),
                     (-7, -30), (17, -33), (24, -9), (-47, 6)), (245, 181, 63))
        sheet_shape(((-43, 3), (-30, -5), (17, -33), (24, -9)), (169, 107, 33))
        sheet_shape(((3, -25), (54, -16), (54, -10), (41, 9), (5, 4)), (194, 182, 157))
        sheet_shape(((-1, -25), (47, -19), (47, -13), (35, 8), (-2, 5)), (226, 216, 192))
        sheet_shape(((-8, -27), (38, -23), (35, -9), (25, 9), (-14, 7)), (253, 239, 210))
        pg.draw.polygon(self.surface, (225, 203, 163), ((x + 25, y + 8), (x + 27, y + 1), (x + 32, y - 3)))
        self.box((164, 44, 52), (x - 5, y - 23, 37, 12), 2)
        self.text("POP QUIZ", x + 13, y - 17, 9, (255, 243, 216), True, True)
        for row in (-7, -1):
            pg.draw.rect(self.surface, (120, 116, 103), (x - 7, y + row, 4, 4), 1)
            pg.draw.line(self.surface, (120, 116, 103), (x, y + row + 2), (x + 22, y + row + 2))

    def _draw_attendance_banner(self, x: int, y: int) -> None:
        pg.draw.ellipse(self.surface, WARM_SHADOW, (x - 72, y + 2, 144, 14))
        for post in (x - 61, x + 61):
            self.box((103, 119, 136), (post - 10, y + 3, 20, 8), 3, INK)
            self.box((233, 171, 66), (post - 3, y - 68, 6, 74), 3)
            pg.draw.circle(self.surface, AMBER, (post, y - 66), 5)
        cloth = ((x - 59, y - 65), (x, y - 62), (x + 59, y - 65),
                 (x + 56, y - 39), (x, y - 42), (x - 56, y - 39))
        pg.draw.polygon(self.surface, (41, 61, 118), cloth)
        pg.draw.polygon(self.surface, INK, cloth, 1)
        for inset in (-53, 47):
            pg.draw.line(self.surface, (101, 131, 183), (x + inset, y - 60), (x + inset, y - 44))
        pg.draw.line(self.surface, (125, 150, 195), (x - 48, y - 45), (x + 48, y - 45))
        self.text("8 AM ATTENDANCE", x, y - 53, 12, (255, 238, 198), True, True)

    def cat_label(self, name: str, x: int, y: int) -> None:
        label = self._text_image(name, 13, PAPER, True)
        rect = label.get_rect(center=(x, y))
        self.box(INK, rect.inflate(16, 6), 7, BORDER)
        self.surface.blit(label, rect)

    def petting(self, game: Game) -> None:
        if game.active_cat is None or game.active_cat.cat is None:
            return
        cat = game.active_cat.cat
        self.surface.blit(self.dim, (0, 0))
        frame = pg.Rect(263, 166, 533, 343)
        self.box(PANEL, frame, 18, BORDER)
        self.text(f"Petting {cat.name}", frame.centerx, frame.top + 43, 29, PAPER, True, True)
        status = "Time is up." if game.timed_out else "The clock is still running."
        self.text(status, frame.centerx, frame.top + 76, 16, AMBER, center=True)
        self.cat_art.draw_petting(self.surface, cat.key, game.pet_time, frame)
        self.cat_label(cat.name, frame.centerx + 30, frame.bottom - 24)
        bar = pg.Rect(frame.left + 37, frame.bottom - 12, frame.width - 74, 4)
        self.progress_bar(bar, game.pet_time / PET_DURATION, PANEL_LIGHT, CYAN)

    def _draw_camera_feed(self, frame: "Frame | None", rect: pg.Rect) -> None:
        self.box(STONE, rect, 6, MORTAR)
        if frame is None or frame.preview_rgb is None:
            self.text("Waiting for camera", *rect.center, 18, QUIET_INK, center=True)
            return

        if self.preview is None or frame.timestamp != self.preview_stamp:
            rgb = frame.preview_rgb
            image = pg.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")
            self.preview = pg.transform.smoothscale(image, rect.size)
            self.preview_stamp = frame.timestamp
        self.surface.blit(self.preview, rect)

        if frame.points:
            dots = [(rect.left + int(x * rect.width), rect.top + int(y * rect.height)) for x, y in frame.points]
            previous_clip = self.surface.get_clip()
            self.surface.set_clip(rect)
            for finger in FINGERS:
                pg.draw.lines(self.surface, CYAN, False, [dots[index] for index in finger], 2)
            pg.draw.circle(self.surface, AMBER, dots[8], 6)
            self.surface.set_clip(previous_clip)

    def camera_card(self, frame: "Frame | None", gesture: str, progress: float = 0.0) -> None:
        self.campus_card(CAMERA_PANEL)
        self.text("Camera preview", 859, 99, 22, NAVY, heading=True)
        pg.draw.circle(self.surface, GREEN if frame and frame.points else MORTAR, (1072, 111), 4)
        self._draw_camera_feed(frame, CAMERA_RECT)
        status = frame.status if frame else "Opening camera..."
        self.text(gesture or status, 860, 308, 15, GREEN if gesture else QUIET_INK)
        if progress:
            self.progress_bar(pg.Rect(860, 340, 221, 6), progress, BAR_TRACK, GREEN, minimum_width=1)

    def title(self, frame: "Frame | None", gesture: str, start_progress: float, duration: float) -> None:
        self.surface.blit(self.title_background, (0, 0))
        panel = pg.Rect(46, 76, 676, 554)
        self.campus_card(panel, 23)
        center = panel.centerx
        self.box(CREAM, (center - 81, 97, 162, 54), 25, NAVY)
        self.text("07:59", center, 122, 36, NAVY, center=True, heading=True)
        for side in (-1, 1):
            for y, dy in ((111, -8), (123, 0), (135, 8)):
                pg.draw.line(self.surface, TERRACOTTA, (center + side * 94, y),
                             (center + side * 111, y + dy), 3)
        self.text("Escape the 8 AM Class", center, 197, 51, NAVY, center=True, heading=True)
        pg.draw.lines(self.surface, TERRACOTTA, False,
                      [(center - 167, 241), (center - 78, 235), (center + 45, 235),
                       (center + 124, 239), (center + 167, 244)], 5)
        self.text("Get out before roll call.", center, 283, 31, NAVY, center=True, heading=True)

        for index, (label, help_text, _) in enumerate(GESTURE_GUIDE):
            x = panel.left + 42 + (index % 2) * 302
            y = 324 + (index // 2) * 103
            self.box(CREAM, (x, y, 286, 89), 14, NAVY)
            icon_area = pg.Rect(index * ICON_WIDTH, 0, ICON_WIDTH, self.gesture_icons.get_height())
            self.surface.blit(self.gesture_icons, (x + 11, y + 14), icon_area)
            pg.draw.line(self.surface, GREEN, (x + 70, y + 19), (x + 70, y + 70))
            self.text(label, x + 83, y + 13, 22, GREEN, heading=True)
            self.text(help_text, x + 83, y + 48, 18, NAVY, True)
        start_hint = f"Hold your index finger in view for {START_HOLD_SECONDS:g} seconds to start."
        self.text(start_hint, center, 578, 23, TERRACOTTA, center=True, heading=True)

        self.camera_card(frame, gesture, start_progress)
        self.campus_card((843, 395, 254, 162))
        self.text("Class starts at", 970, 417, 21, NAVY, center=True, heading=True)
        self.text("08:00", 970, 461, 46, NAVY, center=True, heading=True)
        self.text(f"Run time limit: {duration:g} sec", 970, 506, 19, NAVY, True, True)
        self.text("Cats cost three seconds.", 970, 532, 15, QUIET_INK, center=True)

    def hud(self, game: Game, frame: "Frame | None", gesture: str) -> None:
        self.campus_card((25, 85, 179, 278))
        remaining = max(0, int(game.duration - game.elapsed + 0.99))
        self.text("Time to roll call", 41, 107, 18, NAVY, heading=True)
        self.text(f"{remaining:02d} sec", 40, 135, 39, TERRACOTTA, heading=True)
        self.text("Exit progress", 42, 213, 18, NAVY, heading=True)
        self.progress_bar(pg.Rect(42, 250, 145, 8), game.progress, BAR_TRACK, GREEN)
        self.text(f"{round(game.progress * 100):02d}%", 42, 271, 26, NAVY, heading=True)
        self.text(f"Pace   {game.speed / START_SPEED:.1f}x", 42, 321, 18, NAVY, heading=True)

        self.camera_card(frame, gesture)
        self.campus_card((843, 395, 254, 163))
        self.text("Controls", 860, 407, 22, NAVY, heading=True)
        for index, (_, _, label) in enumerate(GESTURE_GUIDE):
            self.text(label, 860, 442 + 24 * index, 18, NAVY)

    def prompt(self, headline: str, caption: str, footer: str = "") -> None:
        self.surface.blit(self.dim, (0, 0))
        self.box(PANEL, (300, 237, 520, 245), 18, BORDER)
        self.text(headline, 560, 311, 47, AMBER, True, True)
        self.text(caption, 560, 381, 23, PAPER, center=True)
        if footer:
            self.text(footer, 560, 435, 16, MUTED, center=True)

    def ending(self, game: Game, output_size: tuple[int, int]) -> pg.Surface:
        self.corridor(game)
        self.surface.blit(self.dim, (0, 0))
        if game.scene is Scene.ROLL_CALL:
            self.text(ROLL_CALL_CAPTION, WIDTH // 2, 634, 24, AMBER, True, True)
        if game.ending_ready:
            self._ending_controls(game)

        # Resize the background first, then composite the cards at display resolution.
        output = self.surface
        if output_size != output.get_size():
            output = pg.transform.smoothscale(output, output_size)
        self.attendance_art.draw(output, game)
        return output

    def _ending_controls(self, game: Game) -> None:
        if game.escaped:
            summary = "Escaped at 100%   |   Attendance: absent"
        elif game.timed_out:
            summary = f"Time ran out at {game.progress:.0%}   |   Exit not reached"
        else:
            summary = f"{game.hit_name.title()} collision at {game.progress:.0%}   |   Attendance: absent"
        self.text(summary, WIDTH // 2, 634, 18, PAPER, center=True)
        self.text("Show an open palm to try again", WIDTH // 2, 674, 20, AMBER, True, True)

    def render(
        self,
        game: Game,
        frame: "Frame | None",
        gesture: str,
        start_progress: float,
        output_size: tuple[int, int] = (WIDTH, HEIGHT),
    ) -> pg.Surface:
        if game.scene is Scene.TITLE:
            self.title(frame, gesture, start_progress, game.duration)
            return self.surface
        if game.scene in (Scene.SUCCESS, Scene.ROLL_CALL, Scene.ABSENT):
            return self.ending(game, output_size)

        self.corridor(game)
        if game.scene is Scene.PETTING or (game.scene is Scene.PAUSED and game.resume_scene is Scene.PETTING):
            self.petting(game)
        self.hud(game, frame, gesture)
        if game.scene is Scene.COUNTDOWN:
            self.prompt(str(max(1, 3 - int(game.scene_time))), "Get ready to run")
        elif game.scene is Scene.PAUSED:
            self.prompt("Paused", "Open your palm again to resume")
        elif game.tracking_hold:
            self.prompt("Hand out of view", "Put your hand back in view", "Play resumes when tracking returns.")
        return self.surface
