"""Noise image generators (torch, CPU or GPU).

Noise types and their parameters follow the ComfyUI nodes of
comfy-plasma / dazzle-comfy-plasma-fast (MIT, (c) 2023 Jordan Snelling).
The plasma generator is a level-by-level (vectorised) rewrite of that
project's recursive midpoint displacement: same look and parameters, but not
the same image for a given seed.

All generators return a float tensor (3, H, W) in [0, 1] on `device`.
"""

from dataclasses import dataclass

import torch

NOISE_TYPES = [
    "Plasma",
    "Random (uniform)",
    "Random (gaussian)",
    "Grey (mono static)",
    "Pink (bright static)",
    "Brown (very bright static)",
    "Flat colour",
]

# earlier names (as in the ComfyUI nodes) -> current names; keeps old
# infotext and API calls working
LEGACY_TYPES = {
    "Grey": "Grey (mono static)",
    "Pink": "Pink (bright static)",
    "Brown": "Brown (very bright static)",
}


def canonical_type(name):
    return LEGACY_TYPES.get(name, name)

TURBULENCE_DEFAULT = 2.75


@dataclass
class Ranges:
    """Per-channel min/max in 0..255. -1 = unset (value range, then 0/255)."""

    value_min: int = -1
    value_max: int = -1
    red_min: int = -1
    red_max: int = -1
    green_min: int = -1
    green_max: int = -1
    blue_min: int = -1
    blue_max: int = -1

    def resolve(self):
        """Return (lv, mv, [(lr, mr), (lg, mg), (lb, mb)]) with -1 resolved."""
        lv = 0 if self.value_min < 0 else self.value_min
        mv = 255 if self.value_max < 0 else self.value_max
        lv, mv = min(lv, mv), max(lv, mv)
        chans = []
        for lo, hi in ((self.red_min, self.red_max), (self.green_min, self.green_max), (self.blue_min, self.blue_max)):
            lo = lv if lo < 0 else lo
            hi = mv if hi < 0 else hi
            chans.append((min(lo, hi), max(lo, hi)))
        return lv, mv, chans


def _generator(device, seed):
    g = torch.Generator(device=device)
    g.manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    return g


def _plasma_channels(size, roughness, gen, device):
    """Three independent plasma fields, (3, size, size), values 0..255 (float, integral)."""
    n = 2
    while n + 1 < size:
        n *= 2
    n += 1  # grid of 2^k + 1 so every subdivision is even

    g = torch.zeros((3, n, n), dtype=torch.float32, device=device)

    def randint(lo, hi, shape):
        return torch.randint(lo, hi + 1, shape, generator=gen, device=device, dtype=torch.int64).to(torch.float32)

    # corners
    g[:, 0, 0] = randint(0, 255, (3,))
    g[:, 0, -1] = randint(0, 255, (3,))
    g[:, -1, -1] = randint(0, 255, (3,))
    g[:, -1, 0] = randint(0, 255, (3,))

    def displace(a, b, d):
        # midpoint of a and b, displaced like the original adjust():
        # avg + (rand - 0.555) * d * roughness, then +-48 static, abs, clamp
        v = (a + b) / 2.0
        v = v + (torch.rand(a.shape, generator=gen, device=device) - 0.555) * d * roughness
        v = torch.floor(torch.abs(v + randint(-48, 48, a.shape)))
        return torch.clamp(v, 0, 255)

    s = n - 1
    while s >= 2:
        h = s // 2
        # horizontal edge midpoints (rows on the grid, cols halfway)
        g[:, 0::s, h::s] = displace(g[:, 0::s, 0:-1:s], g[:, 0::s, s::s], s)
        # vertical edge midpoints
        g[:, h::s, 0::s] = displace(g[:, 0:-1:s, 0::s], g[:, s::s, 0::s], s)
        # centres: plain average of the four corners
        g[:, h::s, h::s] = torch.floor((g[:, 0:-1:s, 0:-1:s] + g[:, 0:-1:s, s::s] + g[:, s::s, 0:-1:s] + g[:, s::s, s::s]) / 4.0)
        s = h

    return g


def generate(noise_type, width, height, seed, ranges=None, turbulence=TURBULENCE_DEFAULT, colour=(255, 0, 0), device="cpu"):
    """One noise image as (3, H, W) float in [0, 1] on `device`."""
    noise_type = canonical_type(noise_type)
    ranges = ranges or Ranges()
    lv, mv, chans = ranges.resolve()
    device = torch.device(device)
    gen = _generator(device, seed)
    shape = (height, width)

    def randint(lo, hi):
        return torch.randint(lo, hi + 1, shape, generator=gen, device=device, dtype=torch.int64).to(torch.float32)

    if noise_type == "Plasma":
        size = max(width, height)
        raw = _plasma_channels(size, float(turbulence), gen, device)[:, :height, :width]
        out = torch.stack([(raw[i] / 255.0 * (hi - lo) + lo) / 255.0 for i, (lo, hi) in enumerate(chans)])

    elif noise_type == "Random (uniform)":
        out = torch.stack([randint(lo, hi) / 255.0 for lo, hi in chans])

    elif noise_type == "Random (gaussian)":
        out = torch.stack([torch.clamp(torch.randn(shape, generator=gen, device=device) * 0.25 + 0.5, lo / 255.0, hi / 255.0) for lo, hi in chans])

    elif noise_type == "Grey (mono static)":
        grey = randint(lv, mv)
        if mv > lv:
            out = torch.stack([((grey - lv) / (mv - lv) * (hi - lo) + lo) / 255.0 for lo, hi in chans])
        else:
            out = torch.stack([torch.full(shape, lo / 255.0, device=device) for lo, _ in chans])

    elif noise_type in ("Pink (bright static)", "Brown (very bright static)"):
        exp = 1 / 3 if noise_type.startswith("Pink") else 1 / 9
        out = torch.stack([torch.pow(randint(lo, hi) / 255.0, exp) for lo, hi in chans])

    elif noise_type == "Flat colour":
        out = torch.stack([torch.full(shape, c / 255.0, device=device) for c in colour])

    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

    return torch.clamp(out, 0.0, 1.0)


def parse_colour(value):
    """'#rrggbb' (or rgb()/rgba() from the colour picker) -> (r, g, b)."""
    value = (value or "").strip()
    if value.startswith("#") and len(value) >= 7:
        return tuple(int(value[i : i + 2], 16) for i in (1, 3, 5))
    if value.startswith("rgb"):
        parts = value[value.index("(") + 1 : value.index(")")].split(",")
        return tuple(max(0, min(255, round(float(p)))) for p in parts[:3])
    return (255, 0, 0)


def to_pil(t):
    """(3, H, W) float [0, 1] -> PIL RGB."""
    from PIL import Image

    arr = (t.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr, "RGB")
