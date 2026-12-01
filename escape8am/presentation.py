"""Original 2D artwork, HUD, and endings drawn with Pygame primitives."""

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import pygame as pg

from .cat_art import CatArt
from .character import RunnerArt
from .game import (
    CURVED_ROOF_BUILDINGS, HEIGHT, LANES, OBSTACLE_STYLES, PLAYER_Y,
    PET_DURATION, ROAD_LEFT, ROAD_RIGHT, START_SPEED, WIDTH,
    ATTENDANCE_FADE_DURATION, ATTENDANCE_RISE_DURATION, Action, Game, Scene,
)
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
START_BUTTON = pg.Rect(88, 486, 278, 54)
RETRY_BUTTON = pg.Rect(325, 654, 220, 42)
PAUSE_BUTTON = pg.Rect(435, 413, 250, 51)
TITLE_BUTTON = pg.Rect(575, 654, 220, 42)
CAMERA_RECT = pg.Rect(858, 128, 224, 168)
CAMPUS_SHEET = ASSETS_DIR / "campus-buildings.png"
ATTENDANCE_TOP = 8
ATTENDANCE_HEIGHT = 608
ROLL_CALL_CAPTION = "Teacher: Where is Nai Wa?"
CURVED_ROOF_CROP = (75, 101, 742, 752)
LIBRARY_CROP = (897, 73, 842, 779)
GESTURE_NAMES = {Action.JUMP: "V sign: jump", Action.SLIDE: "Fist: slide", Action.PAUSE: "Open palm: pause / resume"}


def use_font() -> str | None:
    windows_font = Path("C:/Windows/Fonts/segoeui.ttf")
    if windows_font.is_file():
        return str(windows_font)
    return pg.font.match_font("Segoe UI,Arial,DejaVu Sans")


class Screen:
    def __init__(self):
        self.surface = pg.Surface((WIDTH, HEIGHT))
        self.runner_art = RunnerArt()
        self.cat_art = CatArt()
        self.buildings = self._load_buildings()
        self.signed_in_card = self._load_attendance_card("signed-in")
        self.absent_card = self._load_attendance_card("absent")
        self.font_path = use_font()
        self.fonts: dict[tuple[int, bool], pg.font.Font] = {}
        self.preview: pg.Surface | None = None
        self.preview_stamp = -1.0
        self.dim = pg.Surface((WIDTH, HEIGHT), pg.SRCALPHA)
        self.dim.fill((9, 15, 30, 174))
        self.hall_pattern = pg.Surface((WIDTH, HEIGHT))
        self._paint_base()

    @lru_cache(maxsize=384)
    def _text_image(self, value: str, size: int, color, bold: bool) -> pg.Surface:
        key = (size, bold)
        if key not in self.fonts:
            self.fonts[key] = pg.font.Font(self.font_path, size)
            self.fonts[key].set_bold(bold)
        return self.fonts[key].render(value, True, color)

    def text(self, value: str, x: int, y: int, size: int = 22, color=PAPER, bold=False, center=False) -> None:
        image = self._text_image(value, size, color, bold)
        area = image.get_rect(center=(x, y)) if center else image.get_rect(topleft=(x, y))
        self.surface.blit(image, area)

    def box(self, color, rect, radius=12, border=None) -> None:
        pg.draw.rect(self.surface, color, rect, border_radius=radius)
        if border:
            pg.draw.rect(self.surface, border, rect, width=1, border_radius=radius)

    def button(self, rect: pg.Rect, label: str, pointer: tuple[int, int], secondary=False) -> None:
        hover = rect.collidepoint(pointer)
        color = (54, 73, 99) if hover else PANEL_LIGHT
        if not secondary:
            color = (171, 247, 231) if hover else CYAN
        self.box(color, rect)
        self.text(label, *rect.center, 20, PAPER if secondary else INK, True, True)

    def _paint_base(self) -> None:
        base = self.hall_pattern
        base.fill(INK)
        pg.draw.rect(base, (30, 44, 64), (ROAD_LEFT - 20, 0, ROAD_RIGHT - ROAD_LEFT + 40, HEIGHT))
        pg.draw.rect(base, (43, 59, 75), (ROAD_LEFT, 0, ROAD_RIGHT - ROAD_LEFT, HEIGHT))
        for left in (ROAD_LEFT, ROAD_RIGHT):
            pg.draw.line(base, (114, 136, 155), (left, 0), (left, HEIGHT), 2)
        for x in (ROAD_LEFT - 7, ROAD_RIGHT + 7):
            pg.draw.line(base, (182, 153, 105), (x, 0), (x, HEIGHT), 2)

    def corridor(self, game: Game) -> None:
        self.surface.blit(self.hall_pattern, (0, 0))
        offset = int(game.distance) % 108
        for y in range(offset - 108, HEIGHT, 108):
            pg.draw.line(self.surface, (55, 71, 86), (ROAD_LEFT, y), (ROAD_RIGHT, y))
            for x in (ROAD_LEFT - 15, ROAD_RIGHT + 9):
                self.box((125, 159, 162), (x, y + 15, 6, 32), 2)
            for x in ((LANES[0] + LANES[1]) // 2, (LANES[1] + LANES[2]) // 2):
                self.box((72, 91, 108), (x - 1, y + 23, 3, 34), 1)
        for x in range(ROAD_LEFT + 2, ROAD_RIGHT - 8, 22):
            pg.draw.line(self.surface, (103, 137, 154), (x, PLAYER_Y), (x + 9, PLAYER_Y))
        if game.progress > 0.91:
            finish_y = int(20 + (game.progress - 0.91) / 0.09 * (PLAYER_Y - 20))
            for index in range(20):
                self.box(CYAN if index % 2 else PANEL_LIGHT, (ROAD_LEFT + index * 30, finish_y, 28, 12), 2)

        for obstacle in game.obstacles:
            x, y = obstacle.x, int(obstacle.y)
            if obstacle.cat is not None:
                self.cat_art.draw_obstacle(self.surface, obstacle.cat.key, obstacle.facing, x, y, game.elapsed)
                self.cat_label(obstacle.cat.name, x, y + 18)
            else:
                self.obstacle(obstacle.kind, x, y)
        self.runner_art.draw(self.surface, int(game.player_x), PLAYER_Y, game)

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
            pg.draw.ellipse(self.surface, (30, 43, 57), shadow)
            self.surface.blit(building, footprint)
            self.box(INK, (x - 43, footprint.top - 22, 86, 19), 5, BORDER)
            self.text(f"{kind}  |  DODGE", x, footprint.top - 13, 12, AMBER, True, True)
            return
        if kind == "pop_quiz":
            self._draw_pop_quiz(x, y)
            hint_y = y - 47
        else:
            self._draw_attendance_banner(x, y)
            hint_y = y - 79
        self.text(OBSTACLE_STYLES[kind].instruction, x, hint_y, 13, AMBER, True, True)

    def _draw_pop_quiz(self, x: int, y: int) -> None:
        def sheet_shape(points, fill):
            outline = [(x + dx, y + dy) for dx, dy in points]
            pg.draw.polygon(self.surface, fill, outline)
            pg.draw.polygon(self.surface, INK, outline, 1)

        pg.draw.ellipse(self.surface, (30, 43, 57), (x - 64, y - 4, 128, 15))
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
        pg.draw.ellipse(self.surface, (30, 43, 57), (x - 72, y + 2, 144, 14))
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
        rect = label.get_rect(center=(x, y)).inflate(16, 6)
        self.box(INK, rect, 7, BORDER)
        self.text(name, x, y, 13, PAPER, True, True)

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
        self.box(PANEL_LIGHT, bar, 2)
        bar.width = round(bar.width * game.pet_time / PET_DURATION)
        if bar.width:
            self.box(CYAN, bar, 2)

    def camera_card(self, frame: "Frame | None", gesture: str, use_camera: bool, progress=0.0) -> None:
        rect = CAMERA_RECT
        self.box(PANEL, (843, 85, 254, 285), 15, BORDER)
        self.text("Camera preview", 859, 101, 17, PAPER, True)
        pg.draw.circle(self.surface, CYAN if use_camera and frame and frame.points else MUTED, (1072, 111), 4)
        self.box((13, 22, 38), rect, 6)
        if frame and frame.preview_rgb is not None and use_camera:
            if frame.timestamp != self.preview_stamp:
                rgb = frame.preview_rgb
                image = pg.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")
                self.preview = pg.transform.smoothscale(image, rect.size)
                self.preview_stamp = frame.timestamp
            if self.preview:
                self.surface.blit(self.preview, rect)
            if frame.points:
                dots = [(rect.left + int(x * rect.width), rect.top + int(y * rect.height)) for x, y in frame.points]
                previous_clip = self.surface.get_clip()
                self.surface.set_clip(rect)
                for finger in ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)):
                    pg.draw.lines(self.surface, CYAN, False, [dots[index] for index in finger], 2)
                pg.draw.circle(self.surface, AMBER, dots[8], 6)
                self.surface.set_clip(previous_clip)
        else:
            self.text("Waiting for camera" if use_camera else "Keyboard and mouse", *rect.center, 18, MUTED, center=True)
        status = frame.status if use_camera and frame else "Keyboard controls active"
        self.text(gesture or status, 860, 308, 15, CYAN if gesture else MUTED)
        if progress:
            self.box((54, 75, 99), (860, 340, 221, 6), 3)
            self.box(CYAN, (860, 340, max(1, round(progress * 221)), 6), 3)
        else:
            self.text("K  Controls     C  Calibrate", 861, 339, 14, MUTED)

    def title(self, pointer, frame, gesture, use_camera, dwell, calibration) -> None:
        self.surface.fill(INK)
        for x in range(-280, WIDTH, 40):
            pg.draw.line(self.surface, (25, 38, 59), (x, HEIGHT), (x + 330, 0))
        self.box((32, 48, 70), (55, 57, 742, 610), 24, BORDER)
        self.box(AMBER, (87, 96, 100, 31), 5)
        self.text("07:59", 137, 111, 17, INK, True, True)
        self.text("Escape the 8 AM Class", 85, 156, 56, PAPER, True)
        self.text("Get out before roll call.", 90, 247, 26, MUTED)
        shortcuts = (("Index finger", "Dodge buildings"), ("V sign", "Jump over quiz papers"), ("Make a fist", "Slide under banners"), ("Open palm", "Pause or resume"))
        for index, (label, help_text) in enumerate(shortcuts):
            x, y = 89 + (index % 2) * 338, 316 + (index // 2) * 72
            self.box(PANEL, (x, y, 314, 57), 9, BORDER)
            self.text(label, x + 13, y + 14, 18, CYAN, True)
            self.text(help_text, x + 131, y + 15, 17, PAPER)
        self.button(START_BUTTON, "Start running  [Enter]", pointer)
        self.text(calibration or "Hold up your index finger to start, or press Enter.", 89, 564, 20, MUTED)
        self.text("Keyboard: arrows or mouse to steer, Space to jump, Down to slide, P to pause.", 90, 611, 15, MUTED)
        self.camera_card(frame, gesture, use_camera, dwell)
        self.box(PANEL, (843, 396, 254, 179), 15, BORDER)
        self.text("Class starts at", 862, 416, 16, MUTED)
        self.text("08:00", 861, 442, 50, AMBER, True)
        self.text("Cats cost three seconds.", 862, 523, 16, MUTED)

    def hud(self, game, frame, gesture, use_camera, calibration):
        self.box(PANEL, (25, 85, 179, 278), 14, BORDER)
        remaining = max(0, int(game.duration - game.elapsed + 0.99))
        self.text("Time to roll call", 42, 107, 18, MUTED)
        self.text(f"{remaining:02d} sec", 40, 135, 38, AMBER, True)
        self.text("Exit progress", 42, 213, 17, MUTED)
        self.box(PANEL_LIGHT, (42, 250, 145, 8), 4)
        self.box(CYAN, (42, 250, max(1, round(145 * game.progress)), 8), 4)
        self.text(f"{round(game.progress * 100):02d}%", 42, 271, 26, PAPER, True)
        self.text(f"Pace   {game.speed / START_SPEED:.1f}x", 42, 321, 18, AMBER, True)
        self.camera_card(frame, gesture, use_camera)
        self.box(PANEL, (843, 395, 254, 163), 14, BORDER)
        self.text("Controls", 860, 409, 16, MUTED)
        for index, label in enumerate(("Point to steer", "V sign to jump", "Fist to slide", "Open palm to pause")):
            self.text(label, 860, 440 + 25 * index, 16, PAPER)
        if calibration:
            self.box(PANEL, (244, 21, 566, 46), 9, BORDER)
            self.text(calibration, 527, 44, 17, CYAN, True, True)

    def prompt(self, headline: str, caption: str, footer: str = "") -> None:
        self.surface.blit(self.dim, (0, 0))
        self.box(PANEL, (300, 237, 520, 245), 18, BORDER)
        self.text(headline, 560, 311, 47, AMBER, True, True)
        self.text(caption, 560, 381, 23, PAPER, center=True)
        if footer:
            self.text(footer, 560, 435, 16, MUTED, center=True)

    @staticmethod
    def _load_attendance_card(status: str) -> pg.Surface:
        image = pg.image.load(ASSETS_DIR / f"attendance-{status}.png").convert()
        # Keep the attendance details and trim the empty space below the footer.
        visible_height = round(image.get_height() * 0.85)
        return image.subsurface((0, 0, image.get_width(), visible_height))

    @lru_cache(maxsize=4)
    def _attendance_cards(self, height: int) -> tuple[pg.Surface, pg.Surface]:
        width = max(1, round(height * self.signed_in_card.get_width() / self.signed_in_card.get_height()))
        size = (width, height)
        signed_in = pg.transform.smoothscale(self.signed_in_card, size)
        absent = pg.transform.smoothscale(self.absent_card, size)
        return signed_in, absent

    def ending(self, game: Game, pointer: tuple[int, int], output_size: tuple[int, int]) -> pg.Surface:
        self.corridor(game)
        self.surface.blit(self.dim, (0, 0))
        if game.scene is Scene.ROLL_CALL:
            self.text(ROLL_CALL_CAPTION, WIDTH // 2, 634, 24, AMBER, True, True)
        if game.ending_ready:
            self._ending_controls(game, pointer)

        # Resize the background first, then composite the cards at display resolution.
        output = self.surface
        if output_size != output.get_size():
            output = pg.transform.smoothscale(output, output_size)
        scale = output.get_height() / HEIGHT
        signed_in, absent = self._attendance_cards(max(1, round(ATTENDANCE_HEIGHT * scale)))
        card = signed_in if game.escaped else absent
        rect = card.get_rect(midtop=(output.get_width() // 2, round(ATTENDANCE_TOP * scale)))
        if game.scene is Scene.SUCCESS or (game.scene is Scene.ABSENT and not game.escaped):
            progress = min(1.0, game.scene_time / ATTENDANCE_RISE_DURATION)
            ease = progress**2 * (3 - 2 * progress)
            rect.top += round((output.get_height() - rect.top) * (1 - ease))

        output.blit(card, rect)
        if game.scene is Scene.ABSENT and game.escaped:
            fade = min(1.0, game.scene_time / ATTENDANCE_FADE_DURATION)
            absent.set_alpha(round(255 * fade))
            output.blit(absent, rect)
            absent.set_alpha(None)
        return output

    def _ending_controls(self, game: Game, pointer: tuple[int, int]) -> None:
        if game.escaped:
            summary = "Escaped at 100%   |   Attendance: absent"
        elif game.timed_out:
            summary = f"Time ran out at {game.progress:.0%}   |   Exit not reached"
        else:
            summary = f"{game.hit_name.title()} collision at {game.progress:.0%}   |   Attendance: absent"
        self.text(summary, WIDTH // 2, 634, 18, PAPER, center=True)
        self.button(RETRY_BUTTON, "Try again  [R]", pointer)
        self.button(TITLE_BUTTON, "Back to title  [Esc]", pointer, secondary=True)

    def render(
        self,
        game: Game,
        pointer: tuple[int, int],
        frame: "Frame | None",
        gesture: str,
        use_camera: bool,
        dwell: float,
        calibration: str,
        output_size: tuple[int, int] = (WIDTH, HEIGHT),
    ) -> pg.Surface:
        if game.scene is Scene.TITLE:
            self.title(pointer, frame, gesture, use_camera, dwell, calibration)
        elif game.scene in (Scene.SUCCESS, Scene.ROLL_CALL, Scene.ABSENT):
            return self.ending(game, pointer, output_size)
        else:
            self.corridor(game)
            if game.scene is Scene.PETTING or (game.scene is Scene.PAUSED and game.resume_scene is Scene.PETTING):
                self.petting(game)
            self.hud(game, frame, gesture, use_camera, calibration)
            if game.scene is Scene.COUNTDOWN:
                self.prompt(str(max(1, 3 - int(game.scene_time))), "Get ready to run")
            elif game.scene is Scene.PAUSED:
                self.prompt("Paused", "Open your palm again or press P")
                self.button(PAUSE_BUTTON, "Resume running", pointer)
            elif game.tracking_hold:
                self.prompt("Hand out of view", "Put your hand back in view", "Play resumes when tracking returns. Press K for keyboard controls.")
        return self.surface
