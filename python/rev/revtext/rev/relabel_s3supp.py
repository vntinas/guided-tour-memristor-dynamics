"""Supplementary figures S2: only the color-scale label changes from g_theta to F_theta (same data, same drawing)."""
import os as _os
_REPO = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_REPO, 'REPO_ROOT')): _REPO = _os.path.dirname(_REPO)
_REPO = _REPO.replace('\\', '/')
import os, sys
import pymupdf
HERE = os.path.dirname(os.path.abspath(__file__)); SP = os.path.dirname(os.path.dirname(HERE)); F = os.path.join(SP, 'figures')
sys.path.insert(0, _REPO + r'/sims/figures/style')
import partii_style as PS
PS.apply(palette='nmdc')
import matplotlib.pyplot as plt
plt.rcParams['figure.constrained_layout.use'] = False
for src, dst, lab in (('fig_s3_algos_v3', 'fig_s3_algos_v4', r'$\log_{10}\, F_\theta(x)$ (1/s)'), ('fig_s3_bidir_v3', 'fig_s3_bidir_v4', r'$\log_{10}\,|F_\theta(x)|$ (1/s)')):
    doc = pymupdf.open(os.path.join(F, src + '.pdf')); p = doc[0]
    sp = [s for b in p.get_text('dict')['blocks'] for l in b.get('lines', []) if abs(l['dir'][1]) > .9 for s in l['spans']]
    grp = [s for s in sp if s['text'].strip() and s['bbox'][1] < p.rect.height / 2]; key = [s for s in grp if 'log' in s['text'] or s['text'].strip() in ('log', 'l')]
    x0 = key[0]['bbox'][0]; mem = [s for s in grp if abs(s['bbox'][0] - x0) < 9]
    r = pymupdf.Rect(mem[0]['bbox'])
    for s in mem: r |= pymupdf.Rect(s['bbox'])
    r = pymupdf.Rect(r.x0 - .8, r.y0 - 2, r.x1 + .8, r.y1 + 2); print(src, r, [s['text'] for s in mem])
    p.add_redact_annot(r, fill=None); p.apply_redactions(images=0, graphics=0)
    fig = plt.figure(figsize=(r.width / 72 + .02, r.height / 72 + .25)); fig.set_layout_engine('none'); fig.patch.set_alpha(0)
    fig.text(.5, .5, lab, rotation=90, ha='center', va='center', fontsize=PS.FS['label'], color=plt.rcParams['axes.labelcolor']); t = os.path.join(HERE, '_lab_'+dst+'.pdf'); fig.savefig(t, transparent=True); plt.close(fig)
    L = pymupdf.open(t); c = r.tl + (r.br - r.tl) * .5; w, h = L[0].rect.width, L[0].rect.height
    p.show_pdf_page(pymupdf.Rect(c.x - w / 2, c.y - h / 2, c.x + w / 2, c.y + h / 2), L, 0); doc.save(os.path.join(F, dst + '.pdf'), garbage=3, deflate=True)
    p.get_pixmap(dpi=100).save(os.path.join(HERE, dst + '.png'))
