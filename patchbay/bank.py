"""The factory preset bank: named starting points for a bed, like a synth's patch browser.

A preset only sets things patchbay really controls: extra words added to the caption, the patch amount
(LoRA scale) and diffusion steps. Every preset sits on top of the house sound (BED_MOOD in presets.py),
so beds stay dark and drumless; "Action" means a driving pulse, not a drum kit.

Each preset has a type (what the moment needs: Calm, Chase, Dread...) and character tags (how it sounds:
drone, pulsing, glassy...). Browse by either, or search. Your own presets are saved beside these by the API.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

TYPES = ("Calm", "Tense", "Action", "Chase", "Hurry", "Stealth", "Wonder", "Grief", "Dread", "Dream",
         "Nostalgia", "Resolve")


@dataclass(frozen=True)
class Preset:
    name: str
    type: str
    tags: tuple[str, ...]
    words: str
    strength: float = 0.8
    steps: int = 50
    bank: str = "Factory"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["tags"] = list(self.tags)
        d["id"] = f"{self.bank.lower()}:{self.name.lower().replace(' ', '-')}"
        return d


def _p(name: str, type_: str, tags: str, words: str, strength: float = 0.8, steps: int = 50) -> Preset:
    return Preset(name, type_, tuple(t.strip() for t in tags.split(",")), words, strength, steps)


FACTORY: tuple[Preset, ...] = (
    # Calm: places to stand still in
    _p("Snow Hush", "Calm", "sparse, airy, fragile", "slow, spacious, sparse, gentle dynamics, quiet, soft, long reverb tails"),
    _p("Low Tide", "Calm", "warm, swelling, low", "slow swells, warm pads, gentle low end, soft breathing dynamics"),
    _p("Lamp Chain", "Calm", "intimate, warm, fragile", "intimate, close, soft felt piano, warm tape hiss, quiet"),
    _p("Moss Floor", "Calm", "drone, warm, organic", "soft drone, warm organic textures, slow, unhurried"),
    _p("Night Window", "Calm", "airy, glassy, sparse", "sparse glassy notes, distant pad, night air, quiet"),
    _p("Still Water", "Calm", "drone, airy, hypnotic", "still, hovering drone, very slow movement, calm, hypnotic", 0.7),
    _p("Attic Light", "Calm", "warm, nostalgic, intimate", "warm lo-fi pad, soft dust, gentle, cozy but melancholic"),
    _p("Pine Rest", "Calm", "sparse, organic, wide", "wide and open, sparse, soft wind-like textures, resting"),
    # Tense: something is about to happen
    _p("Held Breath", "Tense", "drone, sparse, cold", "held tension, sustained low drone, sparse high harmonics, waiting"),
    _p("Wire Hum", "Tense", "drone, gritty, low", "electrical hum, gritty low drone, uneasy, slowly rising"),
    _p("Tight Rope", "Tense", "pulsing, sparse, cold", "slow ticking pulse, suspended chords, uneasy, restrained"),
    _p("Fog Line", "Tense", "airy, swelling, cold", "cold swells, fog-like pads, unresolved harmony"),
    _p("Pressure Drop", "Tense", "low, swelling, gritty", "sub bass swells, pressure building, tense, restrained"),
    _p("Watched", "Tense", "sparse, glassy, cold", "sparse, glassy, cold, eerie stillness, unsettled"),
    _p("Under Ice", "Tense", "drone, muffled, cold", "muffled, underwater feel, cold drone, slow tension", 0.85),
    _p("Long Hall", "Tense", "pulsing, wide, cold", "long echoing space, slow pulse, tension, cold reverb"),
    # Action: things are moving
    _p("Engine Room", "Action", "pulsing, driving, gritty", "driving low pulse, urgent ostinato, gritty synth bass, energetic"),
    _p("Spark Gap", "Action", "pulsing, arpeggio, driving", "fast arpeggiated synth, driving, urgent, rising energy"),
    _p("Iron Run", "Action", "driving, low, gritty", "relentless low ostinato, heavy, driving momentum"),
    _p("Storm Front", "Action", "swelling, wide, driving", "big swelling pads, driving pulse, wide, building intensity", 0.85),
    _p("Live Wire", "Action", "pulsing, gritty, hypnotic", "pulsing sequenced bass, gritty texture, kinetic, hypnotic"),
    _p("Break Point", "Action", "driving, swelling, intense", "intense, driving, climbing harmony, urgent swells"),
    _p("Gear Teeth", "Action", "pulsing, mechanical, cold", "mechanical repeating pattern, cold, driving, propulsive"),
    _p("Fire Escape", "Action", "arpeggio, driving, warm", "warm driving arpeggios, energetic, forward motion"),
    # Chase: something is behind you
    _p("Footsteps Behind", "Chase", "pulsing, driving, low", "fast urgent pulse, chase, running, low ostinato, breathless"),
    _p("Tunnel Run", "Chase", "driving, muffled, cold", "fast driving pulse, muffled echo, tunnel, urgent", 0.85),
    _p("Close Call", "Chase", "arpeggio, intense, cold", "frantic arpeggios, intense, near miss, urgent"),
    _p("Rooftops", "Chase", "driving, wide, airy", "running across rooftops, wide, airy pads over a fast pulse"),
    _p("No Way Out", "Chase", "gritty, intense, low", "gritty, relentless, low and heavy, desperate pursuit"),
    _p("Headlights", "Chase", "pulsing, glassy, driving", "fast pulse, glassy synth stabs, night chase"),
    _p("Downhill", "Chase", "arpeggio, warm, driving", "fast warm arpeggio, downhill rush, momentum"),
    _p("Last Door", "Chase", "swelling, intense, driving", "rising swells, intense, urgent, final stretch", 0.9),
    # Hurry: a timer, not a monster
    _p("Clock Hands", "Hurry", "pulsing, mechanical, sparse", "ticking clock pulse, hurry, sparse, time running out"),
    _p("Short Fuse", "Hurry", "pulsing, gritty, intense", "short urgent pulse, gritty, impatient, hurry"),
    _p("Platform Bell", "Hurry", "pulsing, glassy, wide", "glassy repeating notes, hurry, catching a train, wide"),
    _p("Racing Heart", "Hurry", "pulsing, low, warm", "heartbeat-like low pulse, quickening, warm, anxious"),
    _p("Countdown", "Hurry", "arpeggio, cold, driving", "descending arpeggios, countdown, cold, urgent"),
    _p("Errand", "Hurry", "light, pulsing, warm", "light quick pulse, busy, warm, moving along", 0.75),
    _p("Closing Time", "Hurry", "swelling, warm, pulsing", "warm swells over a quick pulse, last chance, hurry"),
    _p("Out of Breath", "Hurry", "muffled, pulsing, low", "muffled, breathless, quick low pulse, hurry"),
    # Stealth: keep quiet
    _p("Soft Soles", "Stealth", "sparse, muffled, low", "very sparse, muffled plucks, quiet low bass, sneaking"),
    _p("Shadow Step", "Stealth", "pulsing, sparse, cold", "quiet slow pulse, sparse, cold, careful"),
    _p("Keyhole", "Stealth", "glassy, sparse, fragile", "tiny glassy notes, fragile, holding still, quiet"),
    _p("Back Stairs", "Stealth", "muffled, warm, sparse", "muffled warm bass, sparse, creeping, hushed"),
    _p("Lights Out", "Stealth", "drone, dark, sparse", "dark drone, near silence, sparse, hidden", 0.85),
    _p("Night Guard", "Stealth", "pulsing, low, cold", "slow patrol pulse, low, cold, tense quiet"),
    _p("Floorboards", "Stealth", "organic, sparse, fragile", "creaking organic textures, sparse, fragile, careful"),
    _p("Glass Floor", "Stealth", "glassy, airy, cold", "glassy, airy, cold, delicate, holding breath"),
    # Wonder: something beautiful and strange
    _p("Butterfly Moon", "Wonder", "airy, glassy, swelling", "wonder, shimmering swells, airy, moonlit, slow bloom"),
    _p("Star Field", "Wonder", "wide, airy, drone", "vast, wide, starry drone, awe, slow"),
    _p("Sea Glass", "Wonder", "glassy, warm, sparse", "glassy bell tones, warm water, sparse, gentle wonder"),
    _p("First Snow", "Wonder", "fragile, airy, sparse", "first snow, fragile, airy, sparse, quiet wonder"),
    _p("Aurora", "Wonder", "swelling, wide, glassy", "slow shimmering swells, wide, glowing, awe", 0.85),
    _p("Hidden Garden", "Wonder", "organic, warm, airy", "organic textures, warm, airy, secret place, gentle"),
    _p("Old Arcade", "Wonder", "glassy, nostalgic, warm", "glassy chiptune-like tones softened, warm, nostalgic wonder"),
    _p("Cathedral", "Wonder", "wide, swelling, drone", "huge reverb, cathedral space, slow swelling choir-like pad"),
    # Grief: something is gone
    _p("Empty Room", "Grief", "sparse, fragile, intimate", "empty room, sparse soft piano, fragile, grief"),
    _p("Last Letter", "Grief", "warm, intimate, swelling", "warm, intimate, slow swelling strings-like pad, mourning"),
    _p("Rain Glass", "Grief", "airy, sparse, glassy", "rain on glass, sparse, airy, sorrowful"),
    _p("Long Goodbye", "Grief", "swelling, wide, warm", "long slow swells, wide, warm, aching"),
    _p("Ashes", "Grief", "drone, gritty, low", "gritty low drone, heavy, burned out, mourning", 0.85),
    _p("Old Voicemail", "Grief", "muffled, nostalgic, intimate", "muffled, lo-fi, nostalgic, intimate, sad"),
    _p("Winter Grave", "Grief", "cold, sparse, drone", "cold, sparse, still drone, grief, winter"),
    _p("Low Light", "Grief", "warm, low, fragile", "warm low pad, fading light, fragile, sorrowful"),
    # Dread: it's already here
    _p("Basement", "Dread", "low, gritty, drone", "low gritty drone, dread, damp, oppressive"),
    _p("Wrong Turn", "Dread", "cold, sparse, glassy", "cold, sparse, dissonant glassy notes, dread"),
    _p("Something Below", "Dread", "low, swelling, muffled", "sub bass swells, muffled, something underneath, dread", 0.85),
    _p("Static", "Dread", "gritty, drone, cold", "static noise, gritty drone, cold, wrongness"),
    _p("Haunting", "Dread", "airy, drone, cold", "ghostly airy pad, haunting, cold drone, dread"),
    _p("Black Water", "Dread", "low, drone, muffled", "black water, deep low drone, muffled, still dread"),
    _p("Flicker", "Dread", "pulsing, gritty, cold", "irregular flickering pulse, gritty, cold, unease"),
    _p("Locked In", "Dread", "low, intense, drone", "heavy, closed-in, intense low drone, no escape"),
    # Dream: not quite real
    _p("Half Asleep", "Dream", "airy, warm, hypnotic", "dreamy, warm, hazy, hypnotic, slow"),
    _p("Reverse Tide", "Dream", "swelling, airy, glassy", "reversed swells, airy, glassy, floating"),
    _p("Fever Loop", "Dream", "hypnotic, pulsing, gritty", "hypnotic loop, woozy pulse, gritty haze"),
    _p("Cloud Bed", "Dream", "airy, wide, drone", "soft cloud-like drone, wide, weightless"),
    _p("Wobble Tape", "Dream", "nostalgic, muffled, warm", "warped tape, wobbling pitch, warm, muffled, dreamy"),
    _p("Mirror Hall", "Dream", "glassy, wide, hypnotic", "glassy repeating patterns, wide reverb, hypnotic, unreal"),
    _p("Future Self", "Dream", "swelling, airy, warm", "warm swells, airy, a voice from another time, dreamlike", 0.85),
    _p("Slow Motion", "Dream", "drone, swelling, low", "slowed down, stretched, low swells, suspended time"),
    # Nostalgia: it used to be like this
    _p("iPod Shuffle", "Nostalgia", "warm, nostalgic, intimate", "warm lo-fi, nostalgic, intimate, bedroom pop haze"),
    _p("Playground", "Nostalgia", "warm, fragile, sparse", "faded playground memory, warm, fragile, sparse"),
    _p("Polaroid", "Nostalgia", "muffled, warm, nostalgic", "faded, muffled, warm, old photo, wistful"),
    _p("Summer Ends", "Nostalgia", "warm, swelling, airy", "late summer, warm swells, airy, wistful"),
    _p("Locker 27", "Nostalgia", "glassy, nostalgic, sparse", "glassy music box tones, nostalgic, sparse, school hallway"),
    _p("Home Video", "Nostalgia", "muffled, warm, hypnotic", "VHS warmth, muffled, looping, nostalgic"),
    _p("BMX Path", "Nostalgia", "warm, pulsing, airy", "warm gentle pulse, open air, riding home, wistful"),
    _p("Old Phone", "Nostalgia", "intimate, muffled, fragile", "intimate, muffled, a call from the past, fragile"),
    # Resolve: it's going to be okay
    _p("Fort Repaired", "Resolve", "warm, swelling, wide", "warm resolving swells, wide, relief, home"),
    _p("Daybreak", "Resolve", "airy, swelling, warm", "slow dawn swell, airy, warm, hopeful but tender"),
    _p("Safe Harbor", "Resolve", "warm, low, sparse", "warm low pad, sparse, safe, settled"),
    _p("Stay Here", "Resolve", "intimate, warm, fragile", "intimate, warm, fragile, staying, quiet resolve"),
    _p("Shoreline", "Resolve", "wide, airy, organic", "wide shoreline, airy, organic textures, peace"),
    _p("Lantern", "Resolve", "warm, glassy, sparse", "warm glassy notes, small light, sparse, comfort"),
    _p("Homecoming", "Resolve", "swelling, warm, nostalgic", "warm nostalgic swells, homecoming, tender"),
    _p("Open Road", "Resolve", "pulsing, wide, warm", "gentle warm pulse, wide open, moving on", 0.75),
)


def factory() -> list[dict]:
    return [p.as_dict() for p in FACTORY]


def find(preset_id: str, user: list[dict] | None = None) -> dict | None:
    for p in (user or []) + factory():
        if p["id"] == preset_id or p["name"].lower() == preset_id.lower():
            return p
    return None
