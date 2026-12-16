"""Killing Chiron level presets.

Each level is scored around one song from the album, so a level fixes the tempo and key and each scene
adds a place. Captions use the exact wording the patch was trained on: a patch responds best to the
words it learned (like playing a sampler in the key it was sampled in).
"""
from __future__ import annotations

from dataclasses import dataclass

# Training prepended the custom tag "ness nite" to every caption, then the style words.
TRIGGER = "ness nite, Ness Nite style"
BED_TAGS = "Killing Chiron score, ambient score bed, loopable, instrumental"
# House sound for level beds, from Ness's first listening pass (Dec 9, 2026): several takes came out
# too happy, and one had drums and harsh highs. Beds should be dark, drumless and soft on top.
BED_MOOD = "dark, melancholic, brooding, no drums, no percussion, warm low end, soft rolled-off highs"


@dataclass(frozen=True)
class Level:
    number: int
    song: str
    bpm: int
    key: str | None
    scenes: tuple[str, ...]

    def caption(self, scene: str | None = None, extra: str | None = None, tempo: bool = True) -> str:
        parts = [TRIGGER, BED_TAGS, BED_MOOD, f"level {self.number} {self.song}"]
        if scene:
            parts.append(scene)
        if extra:
            parts.append(extra)
        if tempo:
            parts.append(f"{self.bpm} BPM")
        if self.key:
            parts.append(self.key)
        return ", ".join(parts)


LEVELS: dict[int, Level] = {
    1: Level(1, "Wanted", 93, "E minor", ("attic", "hallway", "kitchen", "yard", "river path", "river fort")),
    2: Level(2, "Likeness", 100, "G minor", ("church", "lake", "playplace")),
    3: Level(3, "Tell Me", 95, "A minor", ("basement", "rooftop", "subway")),
    4: Level(4, "Martian Hands", 142, "E minor", ("desert", "road", "ship")),
    5: Level(5, "Haunting", 90, "D minor", ("drive", "playground", "town")),
    6: Level(6, "Serial", 145, "A minor", ("loop", "snow")),
    7: Level(7, "Butterfly Moon", 120, "E minor", ("beach", "bluff", "sea cave")),
}


def get_level(number: int) -> Level:
    try:
        return LEVELS[number]
    except KeyError as e:
        raise ValueError(f"No level {number}. Known levels: {sorted(LEVELS)}") from e
