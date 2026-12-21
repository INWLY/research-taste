"""Bottom-up vision/language towers with explicit gated injection after selected layers.

Use --demo for an original synthetic astronomy example. For a compatible project
pass --config FILE. See references/complex-architecture.md for the model contract.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from architecture import Architecture, Box, INK, GRAY, IRIS, SKY, JADE, blend
from architecture import frozen, flame, state_badge

VISION = "#618542"
LANG = "#77639D"
GATE = "#B66659"
GOLD = "#BA8328"
PEACH = "#B45236"
DEMO = dict(vision_ends=[2, 5, 8], language_ends=[4, 8, 12], prompt="Describe the spiral arms.",
            bands=["Blue", "Visible", "Infrared"], grid=4, freeze_vision=True, freeze_language=False)


def galaxy():
    """Analytic spiral, dust lanes and field stars. Three co-registered toy bands."""
    rng = np.random.default_rng(59)
    y, x = np.mgrid[-1:1:240j, -1:1:240j]
    u, v = .81*x-.59*y, (.59*x+.81*y)*1.48
    r, theta = np.hypot(u, v), np.arctan2(v, u)
    texture = np.zeros_like(x)
    for k in (3, 8, 23, 48, 96):
        phase = rng.uniform(-np.pi, np.pi, (k, k))
        texture += np.fft.ifft2(phase, s=x.shape, axes=(0, 1)).real*240**2/k
    phase = 2*theta - 4.9*np.log(r+.05) + .16*texture
    stars = np.zeros_like(x)
    for px, py, radius in rng.uniform([-1, -1, .003], [1, 1, .011], size=(97, 3)):
        stars += np.exp(-((x-px)**2+(y-py)**2)/(radius**2))
    result = []
    for i, hue in enumerate([[.24, .58, 1.], [.57, .41, .98], [1., .42, .16]]):
        arms = np.exp(2.7*(np.cos(phase-.22*i)-1))*np.exp(-2.2*r)
        glow = np.exp(-(r/(.14+.025*i))**1.4) + .22*np.exp(-2.4*r)
        disk = (arms*1.5+glow*.52)*np.exp(.38*texture)
        rgb = (.085 + 1.15*disk[..., None])*np.array(hue) + .028
        rgb += (stars*1.6+glow*1.5+disk**2*.47)[..., None]
        result.append(np.clip(rgb, 0, 1))
    return result


def read_config(path):
    if path is None:
        return DEMO.copy(), galaxy()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    required = set(DEMO) | {"images"}
    if set(cfg) != required:
        raise ValueError(f"Check config fields: {sorted(required ^ set(cfg))}")
    images = [plt.imread(path.parent / file) for file in cfg.pop("images")]
    if len({im.shape[:2] for im in images}) != 1:
        raise ValueError("Supply registered views with identical dimensions")
    return cfg, [np.repeat(im[..., None], 3, axis=2) if im.ndim == 2 else im for im in images]


def validate(cfg, frames):
    n = len(cfg["vision_ends"])
    if n < 2 or n > 5 or len(cfg["language_ends"]) != n:
        raise ValueError("Give 2 to 5 matched tap pairs. Split larger diagrams by stage.")
    for key in ("vision_ends", "language_ends"):
        prior = 0
        for end in cfg[key]:
            if type(end) is not int or end <= prior:
                raise ValueError(f"{key} must contain increasing positive layer numbers")
            prior = end
    if len(cfg["bands"]) != len(frames) or not 1 <= len(frames) <= 4:
        raise ValueError("Give 1 to 4 images, with one band name per image")
    if type(cfg["grid"]) is not int or not 1 <= cfg["grid"] <= 12:
        raise ValueError("Grid must be an integer from 1 through 12")
    if not all(type(cfg[k]) is bool for k in ("freeze_vision", "freeze_language")):
        raise ValueError("Specify boolean freeze flags")


def stage_range(ends, i):
    first = 1 if i == 0 else ends[i-1]+1
    return str(first) if first == ends[i] else f"{first}–{ends[i]}"


def tower(c, cfg, n):
    # A row spans two independently sized groups of layers. Each row makes one injection.
    last_v, last_h = "patch", "embed"
    count = len(cfg["bands"]) * cfg["grid"]**2
    if n == 2:
        for x, w, key, source, name, hue in [(13, 113, "V0", last_v, "N", VISION),
                                              (185, 145, "H0", last_h, "M", LANG)]:
            if key == "V0" and count < 8:
                width = 12*count
                c.chips(x+(w-width)/2, 194, width, 10, [hue]*count)
            else:
                c.chips(x+w/2-40, 194, 31, 10, [hue]*3)
                c.label(x+w/2, 199, "⋯", 10)
                c.chips(x+w/2+9, 194, 31, 10, [hue]*3)
            c.label(x+w/2, 216, f"{key[0]}₀   ·   {name} × d", 8.5, italic=True)
            c.register(key, Box(x, 193, w, 30), label=f"{key} ({name} × d)", shape=(name, "d"))
            c.link(source, key, "ns", color=hue)
        last_v, last_h = "V0", "H0"
    for i in range(n):
        y = 52 + 62*(n-1-i)
        vi, li = cfg["vision_ends"][i], cfg["language_ends"][i]
        va, la, v, h, gate = [f"{k}{i+1}" for k in ("vision", "language", "V", "H", "gate")]
        c.layer(va, 13, y+32, 113, 18, f"Vision layers  {stage_range(cfg['vision_ends'], i)}",
                VISION, italic=True, radius=7, tint=.27)
        c.layer(la, 185, y+32, 145, 18, f"Language layers  {stage_range(cfg['language_ends'], i)}",
                LANG, italic=True, radius=7, tint=.23)
        c.link(last_v, va, "ns", color=VISION)
        c.link(last_h, la, "ns", color=LANG, at=(.5, .5 if i == 0 else 30/145))
        # Ordered token runs with a representative subset and an explicit omission.
        if count > 7:
            c.chips(19, y+9, 41, 10, [VISION]*4)
            c.label(68, y+13, "⋯", 9.5)
            c.chips(77, y+9, 30, 10, [VISION]*3)
        else:
            c.chips(65-6*count, y+9, 12*count, 10, [VISION]*count)
        c.label(116, y+14, f"$V_{{{vi}}}$", 10.2)
        c.register(v, Box(13, y+8, 113, 13), label=f"V{vi}", shape=("N", "d"))
        c.link(va, v, "ns", color=VISION)
        c.region(181, y-1, 153, 27, GATE, tint=.11, radius=4)
        c.layer(gate, 186, y+4, 58, 17, f"Gate  {i+1}", GATE, shape=("M", "d"),
                italic=True, size=8.5, tint=.24)
        if cfg["freeze_language"]:
            flame(c, 237, y+12.5)
        c.link(v, gate, curve=True, color=VISION)
        c.label(156, y+3, f"{vi} → {li}", 7.8, color=blend(VISION, .74, INK), italic=True)
        c.chips(267, y+7, 37, 10, [LANG, LANG, GOLD, GOLD])
        c.label(318, y+12, f"$H_{{{li}}}$", 10.3)
        c.register(h, Box(264, y+5, 65, 15), label=f"H{li}", shape=("M", "d"))
        c.link(la, h, "ns", at=(.77,.5), color=LANG)
        c.link(h, gate, "we", color=LANG)
        last_v, last_h = v, gate
    c.layer("readout", 183, 3, 64, 18, "LM head", LANG, italic=True, radius=4)
    c.link(last_h, "readout", "ns", color=GATE)
    c.label(296, 12, "Token logits", 9, bold=True, italic=True)
    c.register("logits", Box(269, 4, 54, 16), label="Token logits")
    c.link("readout", "logits", color=LANG)


def gate_detail(c):
    # Read from bottom to top, matching the tower.
    c.region(350, 29, 142, 204, GATE, dashed=True, tint=.055)
    c.label(421, 42, "(b)  Gated injection", 10, bold=True, italic=True)
    c.layer("visual", 358, 205, 51, 18, "Vision  V", VISION, shape=("N", "d"))
    c.layer("hidden", 431, 205, 52, 18, "Text  H", LANG, shape=("M", "d"))
    c.layer("attention", 357, 159, 65, 29, "Cross-\nattention", VISION,
            size=8, tint=.20, shape=("M", "d"))
    c.layer("linear", 434, 166, 35, 18, "Linear", LANG, size=8)
    c.layer("sigmoid", 431, 134, 41, 18, "Sigmoid", LANG, size=8, shape=("M", "d"))
    c.link("visual", "attention", "ns", at=(.5,26.5/65), color=VISION)
    c.link("hidden", "linear", "ns", at=(20.5/52,.5), color=LANG)
    c.link("linear", "sigmoid", "ns", color=LANG)
    c.link("hidden", "attention", "ns", at=(.1,.83), via=((436.2, 195), (410.95, 195)), color=LANG)
    c.label(372, 196, "K, V", 7.5, italic=True)
    c.label(424, 201, "Q", 7.5, italic=True)
    c.merge("modulate", 389.5, 117, "⊙", r=6, shape=("M", "d"))
    c.link("attention", "modulate", "ns", color=VISION)
    c.label(381, 141, "C", 9, italic=True)
    c.link("sigmoid", "modulate", "ne", via=((451.5, 117),), color=LANG)
    c.label(423, 109, "gate  g", 8, italic=True, color=LANG)
    c.merge("residual", 389.5, 84, "+", r=6, shape=("M", "d"))
    c.link("modulate", "residual", "ns", color=GATE)
    c.link("hidden", "residual", "ne", at=(.91,.5), via=((478.32, 84),), color=LANG)
    c.label(438, 75, "Residual  H", 8, color=LANG, italic=True)
    c.layer("updated", 358, 53, 63, 16, "Updated H′", GATE, size=7.8)
    c.link("residual", "updated", "ns", color=GATE)
    c.label(457, 61, "H′ = H + g ⊙ C", 8.6, italic=True)


def attention_shapes(c, base):
    """Schematic per-head matrix products. Color denotes source, never intensity."""
    c.region(350, 238, 142, base-243, IRIS, tint=.07)
    c.label(421, 249, "One attention head", 9, bold=True, italic=True)
    if base > 302:
        c.label(421, 264, "Query × transposed key", 8, italic=True)
        product(c, 280, ("M × k", "k × N", "M × N"), (LANG, VISION, IRIS))
        c.label(421, 310, "Attention × value", 8, italic=True)
    product(c, base-32, ("M × N", "N × v", "M × v"), (IRIS, VISION, GATE))


def product(c, y, labels, colors):
    for x, label, color in zip([376, 421, 466], labels, colors):
        c.planes(x-11, y-8, 22, 16, [color], grid=(3, 4), slant=2)
        c.label(x, y+17, label, 7.6, italic=True)
    c.label(398, y, "×", 10)
    c.label(444, y, "=", 10)


def inputs(c, cfg, frames, base, synthetic):
    g = cfg["grid"]
    # Fixed pitch columns, input heights independent of the number of taps.
    c.layer("patch", 13, base+4, 113, 18, "Patch projection", VISION, italic=True)
    c.layer("embed", 185, base+4, 145, 18, "Token embedding", LANG, italic=True)
    size = min(45, 154/len(frames)-3)
    first = 83-(size+3)*len(frames)/2
    for i, frame in enumerate(frames):
        b = c.image(first+i*(size+3), base+41, size, size, frame)
        if b.w < 18 or b.h < 18:
            raise ValueError("Select more compact input crops")
        for j in range(1, g):
            c.arrow(b.port("n", j/g), b.port("s", j/g), trim=0, head=False, color="white", lw=.28)
            c.arrow(b.port("w", j/g), b.port("e", j/g), trim=0, head=False, color="white", lw=.28)
        c.label(b.center[0], base+94, cfg["bands"][i], 7.4, bold=True, limit=size+2)
    c.register("frames", Box(first, base+41, (size+3)*len(frames)-3, size),
               label="Registered views")
    c.link("frames", "patch", "ns", at=((69.5-first)/((size+3)*len(frames)-3), .5), color=VISION)
    # Token slots are illustrative, not a purported tokenizer trace.
    c.box(179, base+42, 156, 42, "#FEF6E2", edge=blend(GOLD, .8), radius=4)
    c.label(257, base+54, "Text prompt", 8.3, italic=True, color="#855718", bold=True)
    c.label(257, base+70, cfg["prompt"], 8.6, limit=149, parse_math=False)
    c.register("prompt", Box(179, base+42, 156, 42), label=cfg["prompt"])
    c.link("prompt", "embed", "ns", color=GOLD)
    c.label(257, base+94, "M text tokens", 8, italic=True)
    c.region(350, base-2, 142, 104, SKY, dashed=True, tint=.06)
    c.label(421, base+10, "(c)  Patch alignment", 9.5, bold=True, italic=True)
    # Oblique planes and corresponding projected tokens keep the same color order.
    palette = [SKY, IRIS, PEACH, JADE][:len(frames)]
    slab = c.planes(364, base+27, 44, 37, palette, grid=(g, g), slant=7, step=4)
    c.register("views", slab, label="Aligned grids")
    for j, color in enumerate(palette):
        yy = base+46 + (j-(len(palette)-1)/2)*10
        c.chips(433, yy-3, 45, 6, [color]*g, gap=1)
    c.register("patches", Box(433, base+26, 45, 40), label="Patch rows")
    c.link("views", "patches", color=SKY)
    c.label(421, base+77, f"N = {len(frames)} × {g} × {g} = {len(frames)*g*g}", 9, italic=True)
    c.label(421, base+92, "One grid row per view", 7.5, color=GRAY)
    c.label(6, base+115, "Synthetic views" if synthetic else "Registered views", 7.6, color=GRAY,
            italic=True, align="left")
    frozen(c, 136, base+115, SKY)
    c.label(145, base+115, "Frozen", 7.8, align="left")
    flame(c, 195, base+115)
    c.label(204, base+115, "Trainable", 7.8, align="left")
    c.chips(270, base+111, 18, 7, [VISION]*2)
    c.label(294, base+115, "Vision", 7.8, align="left")
    c.chips(338, base+111, 18, 7, [LANG, GOLD])
    c.label(362, base+115, "Language", 7.8, align="left")
    c.label(485, base+115, "⊙  Elementwise", 7.8, align="right")


def build(cfg, frames, *, synthetic=False):
    validate(cfg, frames)
    n = len(cfg["vision_ends"])
    # The detail panel has a fixed minimum height even in a two-tap layout.
    base = 54 + 62*max(n, 3)
    c = Architecture(495, base+125)
    c.model = dict(synthetic=synthetic, grid=cfg["grid"], bands=cfg["bands"],
                   layer_pairs=list(zip(cfg["vision_ends"], cfg["language_ends"])),
                   freeze_vision=cfg["freeze_vision"], freeze_language=cfg["freeze_language"],
                   trainable_gates=True)
    c.label(5, 12, "(a)  Layer-wise visual conditioning", 10.2, bold=True, align="left", italic=True)
    for x, w, col in [(3, 134, VISION), (175, 166, LANG)]:
        c.region(x, 29, w, base-32, col, dashed=True, tint=.108)
    c.label(64, 41, "Visual stream", 9.5, bold=True, italic=True)
    c.label(285, 41, "Language stream", 9.3, bold=True, italic=True)
    state_badge(c, 118, 41, cfg["freeze_vision"])
    state_badge(c, 330, 41, cfg["freeze_language"])
    inputs(c, cfg, frames, base, synthetic)
    tower(c, cfg, n)
    gate_detail(c)
    if n >= 4:
        attention_shapes(c, base)
    c.require(("hidden", "residual"), ("attention", "modulate"), ("sigmoid", "modulate"),
              ("modulate", "residual"), (f"gate{n}", "readout"))
    for i in range(1, n+1):
        c.require((f"V{i}", f"gate{i}"), (f"H{i}", f"gate{i}"))
        if i < n:
            c.require((f"gate{i}", f"language{i+1}"), (f"V{i}", f"vision{i+1}"))
    return c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--config", type=Path)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    cfg, frames = read_config(args.config)
    if list(args.outdir.glob("layered_grounding.*")):
        parser.error("Choose a directory without layered_grounding outputs")
    c = build(cfg, frames, synthetic=args.demo)
    try:
        c.save(args.outdir / "layered_grounding")
    finally:
        plt.close(c.fig)


if __name__ == "__main__":
    main()
