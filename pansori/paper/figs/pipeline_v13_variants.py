"""Rebuild Fig. 1 on a narrower canvas with larger type, in three levels of detail.

Every shape is cloned from v11's slide (pipeline_v11_rosvot_fixed.pptx), so colours, icons
and line styles are the user's own. Usage: unzip pipeline_v11_rosvot_fixed.pptx into <dir>, then
pipeline_v13_variants.py <dir>/ppt/slides/slide1.xml <dir> <A|B|C> and zip <dir> back up.

A  training wiring: boundaries feed Variance and Acoustic, notes+f0 feed Variance, f0 alone
   feeds Acoustic; tool names; note-gaps arrow.
B  synthesis chain: every label enters Variance, which feeds Acoustic and the vocoder;
   tool names; note-gaps arrow.
C  minimal: labels enter the singing-model box; no tool names, no dashed arrow.
"""
import copy
import os
import sys

from lxml import etree

P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
ns = {'p': P, 'a': A}
E = 914400

src, out_dir, version = sys.argv[1], sys.argv[2], sys.argv[3]
tree = etree.parse(src)
spTree = tree.getroot().find('.//p:cSld/p:spTree', ns)
T = {sp.find('.//p:cNvPr', ns).get('id'): sp for sp in spTree.iter('{%s}sp' % P)}
for sp in list(T.values()):
    spTree.remove(sp)
next_id = [2]

# Type sizes on a ~13.5" canvas print at ~0.46x in the paper: 17 pt -> ~8 pt.
SZ_FRAME, SZ_STEP, SZ_TOOL, SZ_CAP, SZ_MODEL, SZ_TAG = 2100, 2000, 1700, 1800, 1900, 1700


def emu(v):
    return str(int(round(v * E)))


def geom(sp):
    off, ext = sp.find('.//a:off', ns), sp.find('.//a:ext', ns)
    return [int(v) / E for v in (off.get('x'), off.get('y'), ext.get('cx'), ext.get('cy'))]


def place(sp, x, y, w, h):
    off, ext = sp.find('.//a:off', ns), sp.find('.//a:ext', ns)
    off.set('x', emu(x)); off.set('y', emu(y)); ext.set('cx', emu(w)); ext.set('cy', emu(h))


def clone(tid):
    sp = copy.deepcopy(T[tid])
    c = sp.find('.//p:cNvPr', ns)
    c.set('id', str(next_id[0])); next_id[0] += 1
    spTree.append(sp)
    return sp


def text(tid, lines, x, y, w, h, size, align=None, color=None):
    """Clone a text box and set its lines (one paragraph per line) and size."""
    sp = clone(tid)
    place(sp, x, y, w, h)
    body = sp.find('.//p:txBody', ns)
    paras = body.findall('a:p', ns)
    for extra in paras[1:]:
        body.remove(extra)
    proto = paras[0]
    body.remove(proto)
    for line in ([lines] if isinstance(lines, str) else lines):
        p = copy.deepcopy(proto)
        p.find('.//a:t', ns).text = line
        for r in p.iter('{%s}rPr' % A, '{%s}endParaRPr' % A):
            r.set('sz', str(size))
        if align:
            p.find('a:pPr', ns).set('algn', align)
        if color:
            p.find('.//a:rPr//a:srgbClr', ns).set('val', color)
        body.append(p)
    return sp


def line(tid, x1, y1, x2, y2, arrow):
    sp = clone(tid)
    xf = sp.find('.//a:xfrm', ns)
    for k in ('flipH', 'flipV'):
        xf.attrib.pop(k, None)
    if x2 < x1: xf.set('flipH', '1')
    if y2 < y1: xf.set('flipV', '1')
    place(sp, min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
    ln = sp.find('.//a:ln', ns)
    for te in ln.findall('a:tailEnd', ns):
        ln.remove(te)
    if arrow:
        etree.SubElement(ln, '{%s}tailEnd' % A, type='triangle')


def path(tid, pts, arrow=True):
    """Orthogonal polyline; the arrowhead goes on the last segment only."""
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        line(tid, *a, *b, arrow and i == len(pts) - 2)


def icon(box_id, part_ids, x, y, s):
    """Copy an icon (its box plus inner shapes) to (x, y) with side s."""
    ox, oy, ow, _ = geom(T[box_id])
    k = s / ow
    for tid in [box_id] + part_ids:
        sx, sy, sw, sh = geom(T[tid])
        sp = clone(tid)
        place(sp, x + (sx - ox) * k, y + (sy - oy) * k, sw * k, sh * k)
        for r in sp.iter('{%s}rPr' % A, '{%s}endParaRPr' % A):
            if r.get('sz'):
                r.set('sz', str(int(int(r.get('sz')) * k)))


def rng(a, b):
    return [str(i) for i in range(a, b + 1)]


ICONS = {
    'rec': ('4', rng(5, 19)), 'voc': ('20', rng(21, 34)), 'seg': ('35', rng(36, 54)),
    'pho': ('55', ['56']), 'bnd': ('57', rng(58, 63)), 'not': ('81', rng(82, 86)),
}
BLUE, BLUE_PLAIN, GRAY, DASH, ORANGE = '72', '92', '100', '98', '110'

# ---------------------------------------------------------------- layout
S = 0.72                      # icon side
G = 0.06                      # icon-to-arrow gap
X0 = 0.44
ARROWS = [1.50, 2.10, 1.95, 1.55]   # Vocal Extraction, Segmentation, Transcription, Alignment
xs = [X0]
for a in ARROWS:
    xs.append(xs[-1] + S + 2 * G + a)
TOP = 0.98                    # icon row 1
CY = TOP + S / 2
BOT = 2.72                    # icon row 2 (notes, f0)
CY2 = BOT + S / 2
PRE_R = xs[-1] + S + 0.17
M_L = PRE_R + 0.22            # singing-model frame
M_W = 2.05
W = M_L + M_W + 0.12
H = 4.22
FRAME_T, FRAME_B = 0.10, H - 0.10
tools = version in ('A', 'B')

# ---------------------------------------------------------------- preprocessing frame
f = clone('2'); place(f, 0.12, FRAME_T, PRE_R - 0.12, FRAME_B - FRAME_T)
text('3', 'Preprocessing', 0.30, 0.16, 2.4, 0.36, SZ_FRAME)

names = ['rec', 'voc', 'seg', 'pho', 'bnd']
caps = ['recordings', 'singing vocals', 'segments', 'phonemes', 'boundaries']
for n, x, c in zip(names, xs, caps):
    icon(*ICONS[n], x, TOP, S)
    text('64', c, x + S / 2 - 1.0, TOP + S + 0.06, 2.0, 0.30, SZ_CAP)

steps = [(['Vocal', 'Extraction'], 'HT-Demucs'), (['Segmentation'], '≤ 6 s'),
         (['Transcription'], 'Whisper + libretto'), (['Alignment'], 'MFA → SOFA')]
for i, (title, tool) in enumerate(steps):
    x1, x2 = xs[i] + S + G, xs[i + 1] - G
    line(BLUE, x1, CY, x2, CY, True)
    th = 0.33 * len(title)
    text('70', title, x1 - 0.1, CY - 0.06 - th, x2 - x1 + 0.2, th, SZ_STEP)
    if tools:
        text('71', tool, x1 - 0.1, CY + 0.07, x2 - x1 + 0.2, 0.28, SZ_TOOL)

# notes, f0 under phonemes
nx = xs[3]
icon(*ICONS['not'], nx, BOT, S)
text('64', 'notes, f0', nx + S / 2 - 1.0, BOT + S + 0.06, 2.0, 0.30, SZ_CAP)

# Pitch Extraction: segments -> notes, f0
sx = xs[2] + S / 2
path(BLUE_PLAIN, [(sx, TOP + S + 0.42), (sx, CY2), (nx - G, CY2)])
text('70', 'Pitch Extraction', sx + 0.1, CY2 - 0.40, nx - sx - 0.2, 0.33, SZ_STEP)
if tools:
    text('71', 'RMVPE', sx + 0.1, CY2 + 0.07, nx - sx - 0.2, 0.28, SZ_TOOL)

# Note Extraction: singing vocals (whole track) -> notes, f0
vx = xs[1] + S / 2
NY = FRAME_B - (0.42 if tools else 0.22)
path(BLUE_PLAIN, [(vx, TOP + S + 0.42), (vx, NY), (nx - 0.22, NY), (nx - 0.22, CY2 + 0.18),
                  (nx - G, CY2 + 0.18)])
gx = xs[2] - G - 0.25          # x of the note-gaps arrow; Note Extraction's text stays left of it
NT_R = gx - 0.10 if version in ('A', 'B') else nx - 0.40
text('70', 'Note Extraction', vx + 0.12, NY - 0.40, NT_R - vx - 0.12, 0.33, SZ_STEP)
if tools:
    text('71', 'ROSVOT', vx + 0.12, NY + 0.06, NT_R - vx - 0.12, 0.28, SZ_TOOL)

# ROSVOT's note gaps decide where long stretches are cut (01_segment.py:196-198)
if version in ('A', 'B'):
    line(DASH, gx, NY, gx, CY + 0.07, True)
    text('99', 'note gaps', gx - 1.45, (CY + NY) / 2 - 0.15, 1.35, 0.30, SZ_TAG, align='r')

# ---------------------------------------------------------------- singing model
m = clone('102'); place(m, M_L, FRAME_T, M_W, FRAME_B - FRAME_T)
text('103', 'Singing model', M_L, 0.16, M_W, 0.36, SZ_FRAME)

BW, BH = 1.25, 0.50
BX = M_L + M_W - BW - 0.18 if version != 'C' else M_L + (M_W - BW) / 2
CXm = BX + BW / 2
rows = [('Variance', CY - BH / 2 - 0.02), ('Acoustic', CY + 0.56), ('Vocoder', CY + 1.36)]
for name, y in rows:
    b = clone('104'); place(b, BX, y, BW, BH)
    text('105', name, BX, y, BW, BH, SZ_MODEL)
for (_, y1), (_, y2) in zip(rows, rows[1:]):
    line(ORANGE, CXm, y1 + BH, CXm, y2, True)
VY, AY, CY3 = rows[0][1], rows[1][1], rows[2][1]
line(ORANGE, CXm, CY3 + BH, CXm, CY3 + BH + 0.17, True)

# waveform, recentred and scaled under the column
bars = [T[i] for i in rng(113, 146)]
g = [geom(b) for b in bars]
ox = (min(v[0] for v in g) + max(v[0] + v[2] for v in g)) / 2
oy = (min(v[1] for v in g) + max(v[1] + v[3] for v in g)) / 2
span = max(v[0] + v[2] for v in g) - min(v[0] for v in g)
k = (BW - 0.10) / span
wy = CY3 + BH + 0.36
for b, (x, y, w, h) in zip(bars, g):
    sp = copy.deepcopy(b)
    sp.find('.//p:cNvPr', ns).set('id', str(next_id[0])); next_id[0] += 1
    spTree.append(sp)
    place(sp, CXm + (x - ox) * k, wy + (y - oy) * k * 0.9, w * k, h * k * 0.9)
text('147', 'waveform', CXm - 1.0, wy + 0.19, 2.0, 0.30, SZ_CAP)

# inputs
END = BX - 0.06
bx_r = xs[4] + S + 0.06
n_r = nx + S + 0.06
if version == 'A':
    # boundaries (with their phonemes) -> Variance and Acoustic
    jx = PRE_R + 0.11
    line(GRAY, bx_r, CY, END, CY, True)
    path(GRAY, [(jx, CY), (jx, AY + 0.15), (END, AY + 0.15)])
    # notes and f0 -> Variance; f0 alone -> Acoustic (modules/toplevel.py:84-86, 232-235)
    rx = M_L + 0.22
    hop = 0.05
    line(GRAY, n_r, CY2, rx, CY2, False)
    line(GRAY, rx, CY2, rx, AY + 0.15 + hop, False)
    line(GRAY, rx, AY + 0.15 - hop, rx, VY + BH - 0.10, False)
    line(GRAY, rx, VY + BH - 0.10, END, VY + BH - 0.10, True)
    line(GRAY, rx, AY + BH - 0.12, END, AY + BH - 0.12, True)
    text('99', 'f0', rx + 0.02, AY + BH - 0.09, END - rx, 0.28, SZ_TAG, align='ctr', color='666666')
elif version == 'B':
    # every label enters Variance; Acoustic gets durations and f0 from it
    rx = M_L + 0.22
    line(GRAY, bx_r, CY, END, CY, True)
    path(GRAY, [(n_r, CY2), (rx, CY2), (rx, VY + BH - 0.10), (END, VY + BH - 0.10)])
else:
    # both label groups enter the model box, no per-model claim
    line(GRAY, bx_r, CY, M_L - 0.04, CY, True)
    line(GRAY, n_r, CY2, M_L - 0.04, CY2, True)

# ---------------------------------------------------------------- write
tree.write(os.path.join(out_dir, 'ppt/slides/slide1.xml'), xml_declaration=True,
           encoding='UTF-8', standalone=True)
pres = os.path.join(out_dir, 'ppt/presentation.xml')
pt = etree.parse(pres)
sz = pt.getroot().find('p:sldSz', ns)
sz.set('cx', emu(W)); sz.set('cy', emu(H))
pt.write(pres, xml_declaration=True, encoding='UTF-8', standalone=True)
print(f'{version}: {W:.2f} x {H:.2f} in')
