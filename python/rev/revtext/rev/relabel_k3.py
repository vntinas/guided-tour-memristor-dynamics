"""Three-cell figure: labels only (same data and drawing)."""
import os, pymupdf
HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'figures')
MAP = {'at the start': 'initial state', 'after locking, 60 of 64 starts': 'after locking, 60 of 64 cases', 'after locking, 4 of 64 starts': 'after locking, 4 of 64 cases'}
d = pymupdf.open(os.path.join(F, 'fig_s6_k3_v7.pdf')); p = d[0]
todo = [s for b in p.get_text('dict')['blocks'] for l in b.get('lines', []) for s in l['spans'] if s['text'].strip() in MAP]; assert len(todo) == 4
for s in todo: p.add_redact_annot(pymupdf.Rect(s['bbox']) + (0.3, 1.2, -0.3, -1.2), fill=None)
p.apply_redactions(images=0, graphics=0); font = 'C:/Windows/Fonts/Carlito-Regular.ttf'; ft = pymupdf.Font(fontfile=font)
for s in todo:
    n = MAP[s['text'].strip()]; c = tuple(((s['color'] >> k) & 255) / 255 for k in (16, 8, 0)); x = (s['bbox'][0] + s['bbox'][2]) / 2 - ft.text_length(n, s['size']) / 2
    p.insert_text(pymupdf.Point(x, s['origin'][1]), n, fontsize=s['size'], fontname='carl', fontfile=font, color=c)
d.save(os.path.join(F, 'fig_s6_k3_v8.pdf'), garbage=3, deflate=True)
