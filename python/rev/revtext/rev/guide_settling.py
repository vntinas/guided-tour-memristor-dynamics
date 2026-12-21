"""Adds the design guide (x_s = 0.5) to Fig. 6(b),(c) of operational_settling_v5.pdf. Values from review/verify/v_design.py."""
import fitz, numpy as np, os
SP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d = fitz.open(os.path.join(SP, 'figures', 'operational_settling_v5.pdf')); p = d[0]
y = lambda s: 147.5 - s * (147.5 - 11.43)
xb = lambda R: 201.31 + (327.39 - 201.31) * np.log(R) / np.log(50)
xc = lambda V: 344.01 + (470.09 - 344.01) * (V - .2) / .8
rose = (0.61, 0.13, 0.22)
for x0, x1 in ((201.31, xb(7.891)), (344.01, xc(0.6355))):
    for col, w, dash in (((1, 1, 1), 2.6, None), (rose, 1.5, '[1.5 2.2] 0')):
        for a, b in (((x0, y(.5)), (x1, y(.5))), ((x1, y(.5)), (x1, 147.5))):
            s = p.new_shape(); s.draw_line(a, b); s.finish(color=col, width=w, dashes=dash, lineCap=0 if dash else 0, stroke_opacity=0.75 if col == (1, 1, 1) else 1); s.commit()
    s = p.new_shape(); s.draw_circle((x1, y(.5)), 2.6); s.finish(color=rose, fill=(1, 1, 1), width=1.1); s.commit()
d.save(os.path.join(SP, 'figures', 'operational_settling_v6.pdf'), garbage=3, deflate=True)
p.get_pixmap(dpi=130).save(os.path.join(SP, 'revtext', 'rev', 'operational_settling_v6.png'))
