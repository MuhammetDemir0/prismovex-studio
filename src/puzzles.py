"""Spot-the-difference puzzles drawn from code (Qt-free).

Every call with a new seed draws a new cartoon scene (sky, sun, clouds,
hills, a house, trees, flowers, balloons) and a copy with a few changes:
an object recolored, removed, added or enlarged. The project owns these
pictures, so they can ship and be played without limit, and the true
differences are known, which the tests use to check the detector.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 720, 480
GAP = 70                        # minimum distance between two changes, in pixels
GROW = 1.8                      # a size change: clearly larger, never a subtle 10-40 %
GROWABLE = ("flower", "tree", "balloon")
PALETTE = ((52, 64, 235), (40, 180, 250), (60, 200, 90), (230, 120, 40), (200, 60, 200), (30, 30, 200),
           (250, 250, 250), (40, 220, 230), (160, 90, 40), (90, 40, 150))   # BGR: red, orange, green, blue, purple…
GREEN = (60, 200, 90)
# Colors that stand out on grass and sky: no green (a green flower on the lawn is invisible).
BRIGHT = (PALETTE[0], PALETTE[1], PALETTE[3], PALETTE[4])


@dataclass
class Item:
    kind: str                   # cloud, sun, house, window, door, tree, flower, balloon, bird
    x: float
    y: float
    size: float
    color: tuple[int, int, int]
    extra: dict = field(default_factory=dict)
    changeable: bool = True

    def box(self) -> tuple[int, int, int, int]:
        """Bounding box (x0, y0, x1, y1) with a margin."""
        reach = {"cloud": 1.6, "house": 1.2, "tree": 1.0, "balloon": 1.0, "sun": 1.5}.get(self.kind, 1.0) * self.size
        return int(self.x - reach), int(self.y - reach * 1.4), int(self.x + reach), int(self.y + reach * 1.4)


@dataclass(frozen=True)
class Puzzle:
    original: np.ndarray
    changed: np.ndarray
    changes: tuple[tuple[str, tuple[int, int, int, int]], ...]   # (what changed, box in the picture)
    seed: int


# ============================================================================ drawing

def _background(rng: np.random.Generator) -> np.ndarray:
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    top = np.array((235, 170, 90), np.float32) + rng.uniform(-20, 20, 3)
    bottom = np.array((250, 225, 185), np.float32) + rng.uniform(-10, 10, 3)
    horizon = int(HEIGHT * 0.55)
    for y in range(horizon):
        image[y] = np.clip(top + (bottom - top) * y / horizon, 0, 255)
    xs = np.arange(WIDTH)
    phase, amplitude = rng.uniform(0, 6.28), rng.uniform(14, 26)
    far = (horizon - 10 + amplitude * np.sin(xs / 90 + phase)).astype(int)
    near = (horizon + 30 + amplitude * 0.8 * np.sin(xs / 60 + phase * 1.7)).astype(int)
    for x in xs:
        image[far[x]:, x] = (70, 150, 80)
        image[near[x]:, x] = (60, 185, 95)
    return image


def _draw(image: np.ndarray, item: Item) -> None:
    x, y, s, c = int(item.x), int(item.y), int(item.size), item.color
    aa = cv2.LINE_AA
    if item.kind == "sun":
        for angle in range(0, 360, 30):
            dx, dy = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            cv2.line(image, (int(x + dx * s * 1.15), int(y + dy * s * 1.15)), (int(x + dx * s * 1.45), int(y + dy * s * 1.45)), c, 3, aa)
        cv2.circle(image, (x, y), s, c, -1, aa)
    elif item.kind == "cloud":
        for dx, dy, r in ((-0.9, 0.15, 0.55), (-0.3, -0.25, 0.75), (0.45, -0.1, 0.65), (1.0, 0.2, 0.5), (0.1, 0.25, 0.6)):
            cv2.circle(image, (int(x + dx * s), int(y + dy * s)), int(r * s), c, -1, aa)
    elif item.kind == "house":
        cv2.rectangle(image, (x - s, y - int(s * 0.8)), (x + s, y + int(s * 0.8)), c, -1, aa)
        roof = item.extra.get("roof", (40, 60, 170))
        cv2.fillPoly(image, [np.array([(x - s - 12, y - int(s * 0.8)), (x + s + 12, y - int(s * 0.8)), (x, y - int(s * 1.7))])], roof, aa)
        cv2.rectangle(image, (x - s, y - int(s * 0.8)), (x + s, y + int(s * 0.8)), (40, 40, 40), 2, aa)
    elif item.kind == "window":
        cv2.rectangle(image, (x - s, y - s), (x + s, y + s), c, -1, aa)
        cv2.rectangle(image, (x - s, y - s), (x + s, y + s), (40, 40, 40), 2, aa)
        cv2.line(image, (x, y - s), (x, y + s), (40, 40, 40), 2, aa)
        cv2.line(image, (x - s, y), (x + s, y), (40, 40, 40), 2, aa)
    elif item.kind == "door":
        cv2.rectangle(image, (x - s // 2, y - s), (x + s // 2, y + s), c, -1, aa)
        cv2.circle(image, (x + s // 4, y), 3, (30, 200, 240), -1, aa)
    elif item.kind == "tree":
        cv2.rectangle(image, (x - s // 6, y), (x + s // 6, y + s), (40, 70, 110), -1, aa)
        cv2.circle(image, (x, y - s // 4), int(s * 0.7), c, -1, aa)
    elif item.kind == "flower":
        for angle in range(0, 360, 60):
            dx, dy = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            cv2.circle(image, (int(x + dx * s * 0.6), int(y + dy * s * 0.6)), max(3, int(s * 0.45)), c, -1, aa)
        cv2.circle(image, (x, y), max(3, int(s * 0.35)), (40, 210, 250), -1, aa)
        cv2.line(image, (x, y + s), (x, y + 3 * s), (40, 120, 40), 2, aa)
    elif item.kind == "balloon":
        cv2.ellipse(image, (x, y), (int(s * 0.75), s), 0, 0, 360, c, -1, aa)
        cv2.line(image, (x, y + s), (x + 4, y + int(s * 2.2)), (60, 60, 60), 1, aa)
    elif item.kind == "bird":
        cv2.ellipse(image, (x - s // 2, y), (s // 2, s // 3), 0, 200, 340, c, 3, aa)
        cv2.ellipse(image, (x + s // 2, y), (s // 2, s // 3), 0, 200, 340, c, 3, aa)


# ============================================================================ the scene and its changes

def _scene(rng: np.random.Generator) -> list[Item]:
    items: list[Item] = []
    items.append(Item("sun", rng.uniform(560, 660), rng.uniform(60, 90), rng.uniform(30, 38), (40, 200, 250)))
    for x in rng.choice(np.arange(80, 500, 70), size=3, replace=False):
        items.append(Item("cloud", float(x) + rng.uniform(-15, 15), rng.uniform(55, 120), rng.uniform(26, 34), (252, 252, 252)))
    hx, hy, hs = rng.uniform(170, 260), rng.uniform(300, 320), 70
    items.append(Item("house", hx, hy, hs, tuple(int(v) for v in rng.integers(150, 230, 3)), {"roof": (40, 60, 170)}, changeable=False))
    items.append(Item("window", hx - 38, hy - 18, 16, (230, 210, 120)))
    items.append(Item("window", hx + 38, hy - 18, 16, (230, 210, 120)))
    items.append(Item("door", hx, hy + 26, 30, (40, 80, 150)))
    for x in (rng.uniform(380, 430), rng.uniform(560, 640)):
        items.append(Item("tree", x, rng.uniform(270, 300), rng.uniform(48, 60), (40, 150, 50)))
    for x in rng.choice(np.arange(40, 700, 55), size=6, replace=False):
        items.append(Item("flower", float(x), rng.uniform(410, 440), rng.uniform(9, 12), BRIGHT[int(rng.integers(0, len(BRIGHT)))]))
    for x in (rng.uniform(470, 520),):
        items.append(Item("balloon", x, rng.uniform(150, 190), 22, BRIGHT[int(rng.integers(0, len(BRIGHT)))]))
    items.append(Item("bird", rng.uniform(250, 450), rng.uniform(170, 210), 18, (60, 60, 60)))
    return items


def _far_enough(item: Item, taken: list[Item]) -> bool:
    return all(np.hypot(item.x - other.x, item.y - other.y) >= GAP for other in taken)


def _other_color(color, rng) -> tuple[int, int, int]:
    """A clearly different color (large change in hue and brightness)."""
    choices = [c for c in PALETTE if c != GREEN and np.abs(np.array(c) - np.array(color)).sum() > 220]
    return choices[int(rng.integers(0, len(choices)))]


def generate(seed: int, differences: int = 6) -> Puzzle:
    """A new puzzle: the original picture and a copy with ``differences`` changes."""
    rng = np.random.default_rng(seed)
    items = _scene(rng)
    changed = [replace(item, extra=dict(item.extra)) for item in items]
    candidates = [index for index, item in enumerate(items) if item.changeable]
    rng.shuffle(candidates)
    picked: list[Item] = []
    changes: list[tuple[str, tuple[int, int, int, int]]] = []
    for index in candidates:
        if len(changes) >= differences:
            break
        item = changed[index]
        if not _far_enough(item, picked):
            continue
        actions = ["recolor"]
        if item.kind not in ("window", "door", "sun"):
            actions.append("remove")
        # A size change must be obvious, not "a bit bigger": compact objects only,
        # nearly doubled, and at most one per puzzle.
        if item.kind in GROWABLE and not any(what == "grow" for what, _box in changes):
            actions.append("grow")
        action = rng.choice(actions)
        if action == "recolor":
            item.color = _other_color(item.color, rng)
        elif action == "remove":
            item.kind = "none"
        else:
            item.size *= GROW
        picked.append(items[index])
        box = item.box() if action == "grow" else items[index].box()     # an enlarged object covers more
        changes.append((str(action), box))
    # If the scene ran out of separated objects, add new ones in free places.
    attempts = 0
    while len(changes) < differences and attempts < 200:
        attempts += 1
        kind = ("flower", "bird", "balloon")[int(rng.integers(0, 3))]
        y = {"flower": rng.uniform(400, 440), "bird": rng.uniform(140, 230), "balloon": rng.uniform(140, 220)}[kind]
        new = Item(kind, rng.uniform(40, WIDTH - 40), y, {"flower": 11, "bird": 18, "balloon": 20}[kind],
                   BRIGHT[int(rng.integers(0, len(BRIGHT)))] if kind != "bird" else (60, 60, 60))
        if _far_enough(new, picked):
            changed.append(new)
            picked.append(new)
            changes.append(("add", new.box()))
    original = _background(np.random.default_rng(seed + 1))
    copy = original.copy()
    for item in items:
        _draw(original, item)
    for item in changed:
        if item.kind != "none":
            _draw(copy, item)
    return Puzzle(original, copy, tuple(changes), seed)


def save_pair(puzzle: Puzzle, folder: Path | None = None) -> tuple[Path, Path]:
    """Write both pictures (PNG) to a temporary folder and return their paths."""
    folder = folder or Path(tempfile.gettempdir()) / "Prismovex" / "puzzles"
    folder.mkdir(parents=True, exist_ok=True)
    first, second = folder / f"puzzle_{puzzle.seed}_1.png", folder / f"puzzle_{puzzle.seed}_2.png"
    for path, image in ((first, puzzle.original), (second, puzzle.changed)):
        ok, data = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Could not encode the result image.")
        path.write_bytes(data.tobytes())
    return first, second
