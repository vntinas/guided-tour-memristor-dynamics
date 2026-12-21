"""Box 2 figure: labels only (same data, same drawing). rest point -> equilibrium, route wording, start -> initial state."""
import os, sys, pymupdf
HERE = os.path.dirname(os.path.abspath(__file__)); SP = os.path.dirname(os.path.dirname(HERE)); F = os.path.join(SP, 'figures')
MAP = {'1.5 V write, no rest point': '1.5 V write, no equilibrium', '1.5 V write route': '1.5 V write', 'no-pulse route, 0 V': 'no input, 0 V', 'start': 'initial state', 'end state relative to 1111': 'final state relative to 1111'}
d = pymupdf.open(os.path.join(F, 'fig_b5_patterns_v2.pdf')); p = d[0]; todo = []
for b in p.get_text('dict')['blocks']:
    for l in b.get('lines', []):
        t = ''.join(s['text'] for s in l['spans']).strip()
        if '--list' in sys.argv: print(t, [round(x, 1) for x in l['bbox']], l['spans'][0]['size'], l['dir'])
        if t in MAP: todo.append((t, l))
print([t for t, _ in todo]); assert len(todo) == len(MAP)
for t, l in todo: p.add_redact_annot(pymupdf.Rect(l['bbox']) + (0.3, 1.2, -0.3, -1.2), fill=None)
p.apply_redactions(images=0, graphics=0)
font = 'C:/Windows/Fonts/Carlito-Regular.ttf'; ft = pymupdf.Font(fontfile=font)
for t, l in todo:
    s = l['spans'][0]; n = MAP[t]; c = tuple(((s['color'] >> k) & 255) / 255 for k in (16, 8, 0)); w = ft.text_length(n, s['size']); o = pymupdf.Point(s['origin']); vert = abs(l['dir'][1]) > .9
    if vert: o.y = (l['bbox'][1] + l['bbox'][3]) / 2 + w / 2
    elif t == '1.5 V write route': o.x = l['bbox'][2] - w
    p.insert_text(o, n, fontsize=s['size'], fontname='carl', fontfile=font, color=c, rotate=90 if vert else 0)
d.save(os.path.join(F, 'fig_b5_patterns_v3.pdf'), garbage=3, deflate=True); p.get_pixmap(dpi=120).save(os.path.join(HERE, 's5', 'fig_b5_patterns_v3.png'))
