"""Campus cats in the same order as their reference photo sets."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CampusCat:
    key: str
    name: str


CAMPUS_CATS = (
    CampusCat("nai-te", "Nai Te"),
    CampusCat("mooncake", "Mooncake"),
    CampusCat("suger", "suger"),
    CampusCat("tumi", "Tumi"),
    CampusCat("nori", "Nori"),
    CampusCat("egg-yolk-pastry", "egg yolk pastry"),
    CampusCat("wei-wei", "Wei Wei"),
    CampusCat("bell", "bell"),
)
CAT_VIEWS = ("front", "back", "left", "right")
