"""Generated sound effects and the prerecorded roll-call voice."""

from array import array
from math import pi, sin

import pygame as pg

from .paths import ASSETS_DIR


class Sounds:
    def __init__(self) -> None:
        self.effects: dict[str, pg.mixer.Sound] = {}
        try:
            if not pg.mixer.get_init():
                pg.mixer.init(frequency=22050, size=-16, channels=1)
            effects = {
                "start": [(392, 0.09), (523, 0.15)],
                "signin": [(523, 0.08), (659, 0.08), (784, 0.15)],
                "dash": [(330, 0.06), (494, 0.06), (659, 0.13)],
                "jump": [(392, 0.06), (659, 0.12)],
                "slide": [(327, 0.055), (210, 0.11)],
                "hit": [(190, 0.08), (105, 0.13)],
                "pet": [(392, 0.12), (494, 0.20)],
                "win": [(523, 0.12), (659, 0.12), (784, 0.29)],
                "call": [(587, 0.13), (440, 0.21)],
                "stamp": [(88, 0.16)],
                "warning": [(220, 0.10), (185, 0.18)],
            }
            for name, notes in effects.items():
                self.effects[name] = self._make(notes)
            for name, filename in (
                ("call", "roll-call.wav"),
                ("warning", "warning-voice.wav"),
                ("crash_bgm", "crash-bgm.wav"),
            ):
                clip = ASSETS_DIR / filename
                if clip.is_file():
                    try:
                        self.effects[name] = pg.mixer.Sound(str(clip))
                    except pg.error:
                        pass
        except pg.error:
            self.effects.clear()

    @staticmethod
    def _make(notes: list[tuple[int, float]]) -> pg.mixer.Sound:
        rate, _, channels = pg.mixer.get_init()
        samples = array("h")
        for frequency, seconds in notes:
            count = round(rate * seconds)
            for index in range(count):
                amplitude = min(1, index / 110, (count - index) / max(1, count * 0.43))
                t = index / rate
                tone = sin(2 * pi * frequency * t) + 0.16 * sin(4 * pi * frequency * t)
                value = int(5200 * amplitude * tone)
                samples.extend([value] * channels)
        return pg.mixer.Sound(buffer=samples.tobytes())

    def play(self, name: str) -> None:
        effect = self.effects.get(name)
        if effect is not None:
            effect.play()
