"""Schematic of a two-pass network with shared weights and detached guidance.

Reuse two frozen encoders' features at each pass. Only the second output
receives reconstruction supervision. All planes are symbolic.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from architecture import Architecture, Box, blend


# Expected dependencies for the overview and expanded fusion block.
PRODUCERS = {
    'E_v': {'image_v'}, 'E_i': {'image_i'}, 'F_v': {'E_v'}, 'F_i': {'E_i'},
    'Fusion': {'F_v', 'F_i', 'guide'}, 'Decoder': {'Fusion'}, 'Y_t': {'Decoder'},
    'Loss': {'Y_t'}, 'Segmenter': {'Y_t'}, 'g_t': {'Segmenter'}, 'guide': {'zero', 'g_t'},
    'g_split': {'g_prev'}, 'cat_v': {'orig_v', 'g_split'}, 'cat_i': {'orig_i', 'g_split'},
    'Conv_v': {'cat_v'}, 'Conv_i': {'cat_i'}, 'V_t': {'Conv_v'}, 'I_t': {'Conv_i'},
    'V_split': {'V_t'}, 'I_split': {'I_t'}, 'cat_gate': {'V_split', 'I_split'},
    'Conv_gate': {'cat_gate'}, 'Sigmoid': {'Conv_gate'}, 'a_t': {'Sigmoid'},
    'Complement': {'a_t'}, 'mul_v': {'V_split', 'a_t'}, 'mul_i': {'I_split', 'Complement'},
    'sum': {'mul_v', 'mul_i'}, 'H_t': {'sum'}
}


def build():
    c = Architecture(495, 285, serif=False)
    c.fonts = ['DejaVu Sans']
    c.model = dict(iterations=[1, 2], initial_guidance=0, frozen=['E_v', 'E_i', 'Segmenter'],
                   shared_across_passes=['Conv_v', 'Conv_i', 'Conv_gate', 'Decoder'],
                   reconstruction_loss_on_pass=2, feedback_from_pass=1, feedback_to_pass=2)
    V, I, G, F, D, T, K = '#235F97', '#A74B20', '#087668', '#664E97', '#526174', '#A12E55', '#1B2B3B'

    def text(x, y, label, size=8, color=K, bold=False, align='center', **kw):
        return c.label(x, y, label, size, color=color, bold=bold, align=align, **kw)

    def part(key, x, y, w, h, title, extra='', col=D, size=8, extra_size=7.4, role='operator'):
        b = c.box(x, y-h/2, w, h, blend(col, .135), edge=col, radius=3, lw=.72, z=2)
        text(x+w/2, y-(6 if extra else 0), title, size, col, True, limit=w-3)
        if extra:
            text(x+w/2, y+5.8, extra, extra_size, K, limit=w-3)
        return c.register(key, b, role, title+' '+extra)

    def feature(key, x, y, label, col):
        b = c.planes(x, y-10.5, 27, 21, [col]*3, slant=2.6, step=2.7)
        text(x+11.1, y, label, 11.5)
        c.register(key, b, 'feature', label)

    def state(key, x, y, w, label, col=K, size=11.5):
        text(x+w/2, y, label, size, col)
        c.register(key, Box(x, y-8, w, 16), 'state', label)

    def edge(a, b, col=K, sides='ew', **kw):
        c.link(a, b, sides, color=col, **kw)

    def heading(y, letter, title):
        text(3, y, letter, 9.4, F, True, 'left')
        text(23, y, title, 9.4, K, True, 'left')

    # Overview. The same F_v and F_i enter both evaluations of the fusion operator.
    heading(9, '(a)', 'Two-pass image fusion')
    text(171, 9, r'$t=1,2$', 10.3, K)
    text(492, 9, r'Both passes share fusion weights $\Theta$ and decoder weights $\psi$',
         9.4, F, False, 'right')
    for key, yy, title, col in [('v', 43, 'Visible', V), ('i', 80, 'Infrared', I)]:
        text(2, yy, title, 8.1, col, True, 'left')
        c.register('image_'+key, Box(2, yy-8, 39, 16), 'input', title)
        part('E_'+key, 53, yy, 52, 29, 'Encoder', 'Frozen', col, 8.2, 7.5)
        feature('F_'+key, 118, yy, '$F_{'+key+'}$', col)
        edge('image_'+key, 'E_'+key, col)
        edge('E_'+key, 'F_'+key, col)
    part('Fusion', 165, 61.5, 57, 59, 'Fusion', r'$\Theta$   (b)', F, 8.6, 10)
    for key, yy, col in [('v', 43, V), ('i', 80, I)]:
        edge('F_'+key, 'Fusion', col, at=(.5, (yy-32)/59))
    part('Decoder', 254, 61.5, 55, 32, 'Decoder', r'$\psi$', F, 8.1, 10.5)
    text(238, 54, r'$H_t$', 10.5, F)
    edge('Fusion', 'Decoder', F)
    state('Y_t', 330, 61.5, 19, r'$Y_t$')
    edge('Decoder', 'Y_t', F)
    part('Segmenter', 374, 61.5, 65, 32, 'Segmenter', 'Frozen', D, 8.1, 7.5)
    edge('Y_t', 'Segmenter')
    state('g_t', 462, 61.5, 24, r'$g_t$', G, 12.5)
    edge('Segmenter', 'g_t', G)
    part('Loss', 246, 100, 187, 19, r'Reconstruction loss on $Y_2$ only', col=T, size=9.4, role='training')
    edge('Y_t', 'Loss', T, 'sn', kind='training')
    text(349, 84, 'Training only', 7.4, T, False, 'left')
    text(98, 103.5, 'Same spatial resolution', 8.0, D)
    text(176, 105, r'$g_{t-1}$', 10.5, G)
    text(5, 118, 'Pass 1', 8, G, True, 'left')
    state('zero', 49, 118, 36, r'$g_0=0$', G, 10.5)
    c.dot('guide', 193.5, 118, G)
    edge('zero', 'guide', G, head=False, lw=1.2)
    edge('guide', 'Fusion', G, 'ns', lw=1.2)
    edge('g_t', 'guide', G, 'se', via=[(474, 118)], kind='feedback',
         stop_gradient=True, stop_at=.28, lw=1.25)
    text(312, 129, r'Return $g_1$ to pass 2. Double bars mark stop-gradient.', 9.5, G)
    c.arrow((2, 140), (493, 140), color='#BDCAD4', head=False, lw=.65, trim=0)

    # One fusion pass. The two branch convolutions have distinct weights.
    heading(153, '(b)', r'Fusion $\Theta$')
    text(116, 153, 'C = concatenate', 7.7, D)
    text(257, 153, r'$a_t = \mathrm{sigmoid}(\mathrm{Conv}_{1\times1}([V_t,I_t]))$', 10.6, F)
    text(491, 153, r'$H_t = a_t \odot V_t + (1-a_t)\odot I_t$', 11.5, F, False, 'right')
    c.region(192, 201, 173, 42, F, tint=.073, radius=5)
    c.region(2, 165, 353, 34, V, tint=.055, radius=6)
    c.region(2, 243, 353, 34, I, tint=.055, radius=6)
    for key, yy, out, col in [('v', 182, 'V', V), ('i', 260, 'I', I)]:
        feature('orig_'+key, 5, yy, '$F_{'+key+'}$', col)
        c.merge('cat_'+key, 69, yy, 'C', r=7.3, color=col)
        edge('orig_'+key, 'cat_'+key, col)
        part('Conv_'+key, 91, yy, 55, 29, '3 × 3 conv', r'$K_{'+key+'}$', col, 8, 10.7)
        edge('cat_'+key, 'Conv_'+key, col)
        feature(out+'_t', 161, yy, '$'+out+'_t$', col)
        edge('Conv_'+key, out+'_t', col)
        c.dot(out+'_split', 209, yy, col)
        edge(out+'_t', out+'_split', col, head=False)
        c.merge('mul_'+key, 390, yy, '⊙', r=7.25, color=col)
        edge(out+'_split', 'mul_'+key, col)
    state('g_prev', 5, 221, 31, r'$g_{t-1}$', G, 11.5)
    c.dot('g_split', 69, 221, G)
    edge('g_prev', 'g_split', G, head=False, lw=1.15)
    edge('g_split', 'cat_v', G, 'ns', lw=1.15)
    edge('g_split', 'cat_i', G, 'sn', lw=1.15)
    c.merge('cat_gate', 209, 221, 'C', r=7.3, color=F)
    edge('V_split', 'cat_gate', V, 'sn')
    edge('I_split', 'cat_gate', I, 'ns')
    part('Conv_gate', 230, 221, 56, 20, '1 × 1 conv', col=F)
    part('Sigmoid', 298, 221, 52, 20, 'Sigmoid', col=F)
    edge('cat_gate', 'Conv_gate', F)
    edge('Conv_gate', 'Sigmoid', F)
    c.dot('a_t', 390, 221, F)
    edge('Sigmoid', 'a_t', F, head=False)
    text(369, 213, r'$a_t$', 11, F)
    edge('a_t', 'mul_v', F, 'ns')
    text(401, 204, r'$a_t$', 10.5, F)
    part('Complement', 373, 237, 34, 15, r'$1-a_t$', col=F, size=10.1)
    edge('a_t', 'Complement', F, 'sn')
    edge('Complement', 'mul_i', F, 'sn')
    c.merge('sum', 439, 221, '+', r=7.3, color=F)
    edge('mul_v', 'sum', V, 'en', via=[(439, 182)])
    edge('mul_i', 'sum', I, 'es', via=[(439, 260)])
    feature('H_t', 463, 221, r'$H_t$', F)
    edge('sum', 'H_t', F)

    c.require(('Y_t', 'Loss', 'training'), ('g_t', 'guide', 'feedback'))
    for key, sources in PRODUCERS.items():
        actual = [e['source'] for e in c.links if e['target'] == key]
        if set(actual) != sources or len(actual) != len(sources):
            raise ValueError(f"Check inputs to {key}: expected {sources}, got {actual}")
    return c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    if list(args.outdir.glob("feedback_fusion.*")):
        parser.error("Choose a directory without feedback_fusion outputs")
    c = build()
    try:
        c.save(args.outdir / "feedback_fusion")
    finally:
        plt.close(c.fig)


if __name__ == "__main__":
    main()
