"""A three-branch temporal mixer with an executable synthetic forward example.

The diagram derives spectra, example traces, gates and the output from one pass.
All signals use circular boundaries. This is a demonstration, not a trained model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
import numpy as np

from architecture import Architecture, Box, INK, GRAY, SKY, PINK, PEACH, OCHRE, IRIS, JADE, blend

COLORS = ("#BA647B", "#A44E82", "#713E83")
RATES = (1, 2, 4)
HEAT = LinearSegmentedColormap.from_list("signal", ["#414180", "#BCABD6", "#FFF8F4",
                                                    "#ED9199", "#A03061"])


def signal():
    t = np.arange(64) / 64
    slow = np.sin(2*np.pi*2*t+.25)
    pulse = np.exp(-((t-.615)/.054)**2)
    mid = .53*np.cos(2*np.pi*(6*t+1.6*t*t))
    fast = .34*np.sin(2*np.pi*15*t)
    return np.stack((.4*slow + mid + fast + 1.15*pulse,
                     -.41*slow + .52*fast + .9*np.roll(pulse, 13),
                     .68*np.roll(mid, 9) + .4*np.sin(2*np.pi*4*t) + .6*fast), axis=1)


def forward(x, rates=RATES):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Provide a finite time-by-channel array")
    if len(rates) != 3 or any(type(r) is not int or r < 1 or 2*r >= len(x) for r in rates):
        raise ValueError("Three valid positive dilations are needed")
    spectrum = np.fft.rfft(x, axis=0)
    freq = np.fft.rfftfreq(len(x))
    weight = .85*np.exp(-(freq/.14)**2)
    filtered = spectrum * weight[:, None]
    z = x + np.fft.irfft(filtered, n=len(x), axis=0)
    branches = np.stack([(.25*np.roll(z, r, axis=0) + .5*z +
                          .25*np.roll(z, -r, axis=0)) for r in rates])
    logits = 4*np.mean(branches**2, axis=(1, 2))
    alpha = np.exp(logits-logits.max())
    alpha /= alpha.sum()
    contributions = alpha[:, None, None]*branches
    return dict(x=x, z=z, spectrum=spectrum, filtered=filtered, weight=weight, branches=branches,
                logits=logits, alpha=alpha, contributions=contributions, y=contributions.sum(axis=0))


def ribbon(c, x, width, n, title, hue):
    c.box(x, 3, width, 16, blend(hue, .18), radius=7, z=1)
    c.ax.add_patch(Circle((x+9, 11), 5.85, edgecolor=hue, facecolor=blend(hue, .1),
                          linewidth=.52, zorder=2))
    c.label(x+9, 11, str(n), 8, bold=True, color=blend(hue, .85, INK))
    c.label(x+width/2+6, 11, title, 8.6, bold=True, limit=width-17)


def bars(c, x, y, w, h, v, ymax, col):
    vals = np.asarray(v)
    if vals.min() < 0 or vals.max() > ymax or not np.isfinite(vals).all():
        raise ValueError("Spectrum outside axis")
    pitch = w / len(vals)
    for i, val in enumerate(vals):
        if val > 0:
            height = h*val/ymax
            c.box(x+i*pitch, y+h-height, .74*pitch, height, blend(col, .72), z=3)
    c.arrow((x, y+h), (x+w, y+h), color=col, head=False, trim=0, lw=.5)


def wave_bank(c, x, y, w, h, traces, col, bound):
    c.box(x, y, w, h, blend(col, .04), edge=blend(col, .67), lw=.55, radius=2)
    row = (h-6)/traces.shape[1]
    for i, v in enumerate(traces.T):
        c.spark(x+3, y+3+row*i, w-6, row, v, col, (-bound, bound), fill=False, lw=.62)
    return Box(x, y, w, h)


def top(c, d):
    for i, (x, width, title, col) in enumerate([
            (2, 61, "Input", SKY), (69, 122, "Spectral residual", OCHRE),
            (197, 126, "Dilated filters", PINK), (329, 92, "Scale gates", IRIS),
            (427, 66, "Output", JADE)]):
        ribbon(c, x, width, i+1, title, col)
    c.region(70, 27, 119, 111, OCHRE, dashed=True, tint=.075)
    c.region(198, 27, 124, 111, PINK, dashed=True, tint=.067)
    c.region(330, 27, 90, 111, IRIS, tint=.085, radius=6)
    bound = max(abs(d["x"]).max(), abs(d["y"]).max())
    c.label(29, 38, "Three channels", 7.6, italic=True)
    c.register("input", wave_bank(c, 4, 53, 49, 59, d["x"], SKY, bound), shape=d["x"].shape)
    c.label(28, 124, "$X$", 11.5, color=SKY)
    c.layer("fft", 74, 73, 23, 19, "FFT", PEACH, size=7.6)
    c.link("input", "fft", color=GRAY)
    c.merge("filter", 113, 82.5, "⊙", color=OCHRE)
    c.link("fft", "filter")
    c.register("weight", c.spark(94, 43, 38, 17, d["weight"], OCHRE, (0, 1)), label="W")
    c.label(113, 35, "Filter W", 8.2, italic=True)
    c.link("weight", "filter", "sn", color=OCHRE)
    c.layer("ifft", 129, 73, 24, 19, "iFFT", PEACH, size=7.6, shape=d["x"].shape)
    c.link("filter", "ifft")
    c.merge("z", 174, 82.5, "+", shape=d["x"].shape)
    c.link("ifft", "z")
    c.link("input", "z", "es", at=(.78,.5), via=((62,99.02), (62,114), (174,114)), color=SKY)
    c.label(120, 124, "Identity path", 8, italic=True, color=SKY)
    c.label(174, 67, "$Z$", 11, color=PEACH)
    # Route all three weighted branches to different ports of the sum.
    c.merge("sum", 409, 82.5, "+", shape=d["x"].shape, color=IRIS, r=6.7)
    amax = np.max(np.abs(d["branches"]))
    for i, (r, y, hue) in enumerate(zip(RATES, (46.5, 82.5, 118.5), COLORS)):
        name, feat, op = f"conv{r}", f"H{r}", f"scale{r}"
        c.layer(name, 208, y-8, 39, 16, f"r = {r}", hue, size=8.3, italic=True)
        c.link("z", name, curve=True, color=hue, at=(.5, .5))
        # One column per time step. Color normalization is common to all scales.
        b = c.matrix(263, y-7, 44, 14, d["branches"][i].T, HEAT, -amax, amax, gap=0)
        c.register(feat, b, label=f"H{r}", shape=d["x"].shape)
        c.link(name, feat, color=hue)
        c.label(285, y+13.6, f"$H_{{{r}}}$", 10)
        c.merge(op, 364, y, "⊙", shape=d["x"].shape, color=IRIS, r=5.8)
        c.link(feat, op, color=hue)
        c.label(341, y-12, f"$a_{{{r}}}$", 10, color=IRIS)
        # A scalar gate is broadcast over the whole branch, expanded in detail B.
        bar = c.box(355, y-16, 18, 3.8, blend(IRIS, .15), z=3)
        c.box(355, y-16, 18*float(d["alpha"][i]), 3.8, hue, z=4)
        c.register(f"gate{r}", bar, "broadcast", f"a{r}", d["x"].shape)
        c.link(f"gate{r}", op, "sn", color=hue, lw=.65)
        c.link(op, "sum", ("en", "ew", "es")[i], curve=True, color=hue)
    c.register("output", wave_bank(c, 438, 53, 52, 59, d["y"], JADE, bound), shape=d["y"].shape)
    c.link("sum", "output", color=JADE)
    c.label(464, 38, "Mixed signal", 7.6, italic=True)
    c.label(464, 124, "$Y$", 11.5, color=JADE)
    for x, txt in [(30, "64 × 3"), (129, "Z = X + iFFT(W ⊙ FFT(X))"),
                   (260, "3 taps  ·  spans 3, 5, 9"), (375, "Weighted sum"), (464, "64 × 3")]:
        c.label(x, 150, txt, 8.4, italic=True)
    c.arrow((5, 162), (490, 162), head=False, lw=.6, color="#B5BDCA")


def spectral_detail(c, d):
    c.label(5, 177, "(a)  Frequency selection", 10.1, bold=True, align="left")
    c.label(237, 177, "Channel 1", 7.8, italic=True, color=GRAY, align="right")
    c.arrow((247, 171), (247, 314), color="#B5BDCA", lw=.65, head=False)
    peak = max(abs(d["x"][:, 0]).max(), abs(d["z"][:, 0]).max())
    max_fft = max(abs(d["spectrum"][:, 0]))
    for i, (y, key, trace, col) in enumerate([(202, "spectrum", "x", SKY),
                                              (266, "filtered", "z", PEACH)]):
        c.box(6, y, 81, 33, blend(col, .06), edge=blend(col, .58), radius=3)
        c.spark(9, y+3, 75, 27, d[trace][:, 0], col, (-peak, peak), fill=False, lw=.82)
        c.register(trace+"_wave", Box(6, y, 81, 33))
        bars(c, 133, y+1, 100, 31, abs(d[key][:, 0]), max_fft, col)
        c.register(key, Box(133, y, 100, 33))
        c.label(46, y-7, ("Time signal X", "Residual output Z")[i], 8.2, italic=True)
        c.label(183, y-7, ("FFT magnitude", "Filtered magnitude")[i], 8.2, italic=True)
    c.link("x_wave", "spectrum", color=SKY)
    c.label(110, 211, "FFT", 7.5, bold=True)
    c.link("filtered", "z_wave", "we", color=PEACH)
    c.label(110, 274, "iFFT", 7.5, bold=True)
    c.label(110, 291, "+ X", 8)
    c.link("spectrum", "filtered", "sn", at=(.93, .93), color=OCHRE)
    c.box(139, 239, 77, 13, blend(OCHRE, .21), edge=OCHRE, radius=5)
    c.label(177.5, 245.5, "Multiply by W", 7.8, bold=True)
    c.label(121, 312, "The same axes are used within each column.", 7.6, italic=True, color=GRAY)


def mixing_detail(c, d):
    c.label(257, 177, "(b)  Receptive fields and scale weights", 10, bold=True, align="left")
    gate = c.box(418, 204, 14, 68, blend(IRIS, .17), edge=IRIS, radius=4)
    c.label(*gate.center, "Softmax", 8.5, bold=True, rotation=90)
    c.register("softmax", gate, "operator", "Softmax over scales", shape=(len(RATES),))
    for x, name in [(310, "Dilation"), (365, "Response"), (402, "Logit"), (463, "Weight")]:
        c.label(x, 195, name, 8.2, italic=True)
    bound = np.max(np.abs(d["branches"]))
    for i, (r, col) in enumerate(zip(RATES, COLORS)):
        y = 214 + 24*i
        c.label(268, y, f"r = {r}", 8.5, italic=True)
        for j in range(-4, 5):
            selected = j in (-r, 0, r)
            c.box(307+6.5*j, y-4, 5.6, 8, blend(col, .67) if selected else "white",
                  edge=col if selected else "#BAC1CE", lw=.45, radius=1)
        c.arrow((310-6.5*r, y+5), (310-6.5*r, y+8), (310+6.5*r, y+8), (310+6.5*r, y+5),
                trim=0, radius=0, color=col, lw=.55, head=False)
        c.arrow((341, y), (348, y), color=GRAY, trim=.2)
        trace = c.spark(350, y-9, 31, 18, d["branches"][i, :, 0], col,
                        (-bound, bound), fill=False)
        c.register(f"response{r}", trace, label=f"H{r} (channel 1 shown)")
        logit = f"{d['logits'][i]:.2f}"
        c.label(402, y, logit, 7.8, color=col)
        c.register(f"logit{r}", Box(394, y-5, 16, 10), "reduction", logit)
        c.link(f"response{r}", f"logit{r}", color=col, lw=.65)
        frac = (y-gate.y)/gate.h
        c.link(f"logit{r}", "softmax", at=(.5, frac), color=col, lw=.65)
        bar = c.box(442, y-3.5, 29, 7, blend(col, .12), radius=1)
        c.box(442, y-3.5, 29*float(d["alpha"][i]), 7, col, radius=1, z=3)
        c.register(f"alpha{r}", bar, label=f"a{r}")
        c.link("softmax", f"alpha{r}", at=(frac, .5), color=col, lw=.7)
        c.label(492, y, f"{d['alpha'][i]:.2f}", 8, align="right", color=col, bold=True)
    c.region(257, 281, 235, 21, IRIS, radius=4)
    c.label(374, 291.5, r"$s_r = 4\,\mathrm{mean}_{t,c}\,H_r^2,\quad a = \mathrm{softmax}(s),\quad Y=\sum_r a_r H_r$",
            10.5)
    c.label(374, 312, "Gates use all channels. Traces show channel 1.", 7.6, italic=True, color=GRAY)


def build():
    d = forward(signal())
    c = Architecture(495, 340)
    c.model = dict(synthetic=True, rates=RATES, logits=d["logits"].tolist(),
                   alpha=d["alpha"].tolist(), padding="circular", kernel=[.25, .5, .25])
    top(c, d)
    spectral_detail(c, d)
    mixing_detail(c, d)
    c.require(("input", "z"), ("ifft", "z"), ("sum", "output"))
    for r in RATES:
        c.require((f"logit{r}", "softmax"), ("softmax", f"alpha{r}"),
                  (f"H{r}", f"scale{r}"), (f"gate{r}", f"scale{r}"), (f"scale{r}", "sum"))
    c.label(5, 332, "Synthetic forward pass", 7.5, color=GRAY, italic=True, align="left")
    c.label(489, 332, "Circular padding     ·     Kernel [¼, ½, ¼]     ·     No learned weights",
            7.5, color=GRAY, align="right")
    return c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    if list(args.outdir.glob("temporal_pyramid.*")):
        parser.error("Choose a directory without temporal_pyramid outputs")
    c = build()
    try:
        c.save(args.outdir / "temporal_pyramid")
    finally:
        plt.close(c.fig)


if __name__ == "__main__":
    main()
