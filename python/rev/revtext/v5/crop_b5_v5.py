"""v5 Box 2 figure: same drawing, split into the top row (a),(b), panel (c), and panel (d) for the supplement.
Only cropping and removal of the '(d)' label. No data are changed."""
import os, pymupdf
HERE = os.path.dirname(os.path.abspath(__file__)); SP = os.path.dirname(os.path.dirname(HERE)); F = os.path.join(SP, 'figures')
SRC = os.path.join(F, 'fig_b5_patterns_v3.pdf')
src = pymupdf.open(SRC); W, H = src[0].rect.width, src[0].rect.height
# report the vertical extent of text in each row, to choose the cut
for b in src[0].get_text('dict')['blocks']:
    for l in b.get('lines', []):
        t = ''.join(s['text'] for s in l['spans']).strip(); y0, y1 = l['bbox'][1], l['bbox'][3]
        if 150 < y1 < 200 or 'state x' in t: print('text', repr(t), [round(v, 1) for v in l['bbox']])
def crop(doc, clip, name):
    out = pymupdf.open(); pg = out.new_page(width=clip.width, height=clip.height)
    pg.show_pdf_page(pg.rect, doc, 0, clip=clip); out.save(os.path.join(F, name), garbage=3, deflate=True)
    out[0].get_pixmap(dpi=150).save(os.path.join(HERE, name.replace('.pdf', '.png')))
CUT, XC, XD = 172.0, 272.0, 274.0
crop(src, pymupdf.Rect(0, 0, W, CUT), 'fig_b5_patterns_v5_ab.pdf')
crop(src, pymupdf.Rect(0, CUT, XC, H), 'fig_b5_patterns_v5_c.pdf')
d = pymupdf.open(SRC); p = d[0]; hit = []
for b in p.get_text('dict')['blocks']:
    for l in b.get('lines', []):
        if ''.join(s['text'] for s in l['spans']).strip() == '(d)': hit.append(l['bbox'])
assert len(hit) == 1, hit
p.add_redact_annot(pymupdf.Rect(hit[0]) + (0.3, 1.2, -0.3, -1.2), fill=None); p.apply_redactions(images=0, graphics=0)
crop(d, pymupdf.Rect(XD, CUT + 6, W, H), 'fig_b5_rates_supp_v5.pdf')
print('done')
