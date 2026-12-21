"""Section 3 figures of the revision. Data computed from the JART equations of Appendix A (review/verify/s3calc.py).
  s3_cell_timing_v1.pdf            waveforms of four write-read cycles, stepped gate from x0 = 0.1 (panel b; the cell drawing of panel a is not included)
  pulse_maps_v7.pdf (two columns)  state during one pulse, pulse map, sensitivity
  programming_protocols_v7.pdf     gate schedules on the rate map, read current with identical and stepped writes
  read_disturb_v1.pdf (one column) read current under repeated reads, number of reads until the upper limit of the accepted interval
"""
import os as _os
_REPO = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_REPO, 'REPO_ROOT')): _REPO = _os.path.dirname(_REPO)
_REPO = _REPO.replace('\\', '/')
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); SP = os.path.dirname(os.path.dirname(HERE)); OUT = os.path.join(SP, 'figures')
sys.path.insert(0, os.path.join(SP, 'review', 'verify'))
sys.path.insert(0, _REPO + r'/sims/figures/style')
import s3calc as S
import partii_style as PS
PS.apply()
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams['figure.constrained_layout.use'] = False
TEAL, TT, ROSE, INK, GRAY, MUTE, AMBER, SLATE = PS.TEAL, PS.TEAL_T, PS.ROSE, PS.INK, PS.GRAY, PS.MUTE, PS.AMBER, PS.SLATE
X0 = [(.06, 'o', '-'), (.10, 's', (0, (5, 2))), (.14, '^', (0, (3, 1.5, 1, 1.5)))]
f6 = S.Flow(.7, .6); W = S.W


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'), dpi=300); fig.savefig(os.path.join(HERE, name + '.png'), dpi=170); plt.close(fig)


def timing():
    fig = plt.figure(figsize=(PS.W2_IN, 2.95)); fig.set_layout_engine('none')
    gs = fig.add_gridspec(4, 1, left=.565, right=.985, top=.915, bottom=.135, hspace=.16, height_ratios=[.8, .8, 1.15, 1.15])
    ax = [fig.add_subplot(gs[k]) for k in range(4)]
    s = S.seq(.1, S.step, 19); first = 5; cyc = range(first, first + 4)
    t, U, G, x, i, smp = [], [], [], [], [], []
    xb = s[first - 2][0]
    for c, n in enumerate(cyc):
        t0 = 11 * c; vg = S.step(n); fl = S.Flow(.7, vg); tw = np.linspace(0, 5, 160)
        xw = np.array([xb if a == 0 else fl.map(xb, a * 1e-6) for a in tw])
        iw = np.array([S.j.I(.7 - S.j.d_of(.7, vg, a), a) for a in xw]) * 1e6; xe = xw[-1]; ir = S.h(xe) * 1e6
        for tt, u, g, xx, ii in ((tw, .7, vg, xw, iw), ([5, 6], 0, 0, [xe] * 2, [0, 0]), ([6, 7], .2, .6, [xe] * 2, [ir, ir]), ([7, 11], 0, 0, [xe] * 2, [0, 0])):
            t += list(t0 + np.asarray(tt, float)); U += [u] * len(tt); G += [g] * len(tt); x += list(xx); i += list(ii)
        smp.append((t0 + 7, ir, xe, n)); xb = xe
    for a, y, lab, lim, tk in zip(ax, (U, G, x, i), (r'$U$ (V)', r'$V_g$ (V)', r'$x$', r'$i_m$ ($\mu$A)'), ((-.06, .86), (-.06, .86), (.1, .315), (-4, 48)), ((0, .7), (0, .6), (.1, .2, .3), (0, 20, 40))):
        for c in range(4): a.axvspan(11 * c, 11 * c + 5, color=PS.SLATE_L, lw=0, zorder=0); a.axvspan(11 * c + 6, 11 * c + 7, color=PS.TEAL_L, lw=0, zorder=0)
        a.plot(t, y, color=INK, lw=1.2, solid_joinstyle='miter'); a.set(ylabel=lab, xlim=(0, 44), ylim=lim, yticks=tk); a.yaxis.set_label_coords(-.1, .5)
        a.set_xticks([0, 11, 22, 33, 44]);
        if a is not ax[-1]: a.set_xticklabels([])
    for ts, ir, xe, n in smp:
        ax[3].plot(ts, ir, 'o', ms=4, color=TEAL, mec=PS.WHITE, mew=.6, zorder=6, clip_on=False)
        ax[0].text(ts - 4.5, .80, 'write', ha='center', va='bottom', color=SLATE, fontsize=7.5) if 0 else None
    ax[0].text(2.5, .91, 'write', ha='center', va='bottom', color=SLATE, fontsize=8.25); ax[0].text(6.5, .91, 'read', ha='center', va='bottom', color=TT, fontsize=8.25)
    ax[3].set_xlabel(r'time ($\mu$s)'); fig.align_ylabels(ax)
    kw = dict(fontsize=PS.FS['tag'], fontweight='bold', color=INK, va='bottom'); fig.text(.005, .925, '(a)', **kw); fig.text(.497, .925, '(b)', **kw); fig.savefig(os.path.join(HERE, '_base.pdf'), dpi=300); plt.close(fig)
    import pymupdf
    with pymupdf.open(os.path.join(HERE, '_base.pdf')) as base:
        base.save(os.path.join(OUT, 's3_cell_timing_v1.pdf'), garbage=3, deflate=True); base[0].get_pixmap(dpi=170).save(os.path.join(HERE, 's3_cell_timing_v1.png'))
    os.remove(os.path.join(HERE, '_base.pdf'))
    print('timing samples', [(n, round(ir, 2), round(xe, 4)) for _, ir, xe, n in smp], 'max write current', max(i))


def maps():
    fig = plt.figure(figsize=(PS.W2_IN, 2.45)); fig.set_layout_engine('none')
    gs = fig.add_gridspec(1, 3, left=.062, right=.985, top=.925, bottom=.175, wspace=.3)
    a, b, c = (fig.add_subplot(gs[k]) for k in range(3))
    starts = (.06, .10, .14, .18, .22, .26, .30, .34, .40); cm = LinearSegmentedColormap.from_list('st', [PS.TEAL_L, TEAL, INK])
    cols = [cm(.12 + .88 * k / 8) for k in range(9)]; tt = np.linspace(0, 5, 120); xg = np.linspace(.06, .5, 881)
    ph = np.array([f6.map(u, W) for u in xg]); se = f6.rate(ph) / f6.rate(xg)
    xm = xg[f6.rate(xg).argmax()]; xc = S.brentq(lambda u: f6.rate(f6.map(u, W)) / f6.rate(u) - 1, .12, .17); print('xm', xm, 'xc', xc)
    for k, u in enumerate(starts):
        y = [u if q == 0 else f6.map(u, q * 1e-6) for q in tt]; a.plot(tt, y, color=cols[k], lw=1.4); a.plot(0, u, '>', ms=3.4, color=cols[k], clip_on=False, zorder=5); a.plot(5, y[-1], 'o', ms=3.8, color=cols[k], mec=PS.WHITE, mew=.5, clip_on=False, zorder=5)
        if y[-1] - u > .01: b.annotate('', xy=(u, y[-1]), xytext=(u, u), arrowprops=dict(arrowstyle='-|>', color=cols[k], lw=.9, mutation_scale=8, shrinkA=0, shrinkB=1.5))
        b.plot(u, y[-1], 'o', ms=3.6, color=cols[k], mec=PS.WHITE, mew=.5, zorder=5)
    a.set(xlabel=r'time during the pulse ($\mu$s)', ylabel=r'state $x$', xlim=(0, 5), ylim=(.04, .42))
    b.plot([.06, .5], [.06, .5], color=PS.GHOST, lw=2.6, solid_capstyle='butt', zorder=0); b.plot(xg, ph, color=INK, lw=1.4)
    b.text(.187, .245, r'$\Delta x$', color=TT, ha='left', va='center'); b.text(.335, .27, 'identity', color=GRAY, ha='left', va='center')
    b.set(xlabel=r'initial state $x$', ylabel=r'final state $\Phi_\theta^\tau(x)$', xlim=(.06, .5), ylim=(.04, .5))
    c.semilogy(xg, se, color=INK, lw=1.4); c.axhline(1, color=MUTE, dashes=(1, 2), lw=1); c.axhspan(1, 30, color=ROSE, alpha=.06, lw=0, zorder=0); c.axhspan(.03, 1, color=TEAL, alpha=.06, lw=0, zorder=0)
    c.plot(xc, 1, 'o', ms=4.5, color=TEAL, mec=PS.WHITE, mew=.6, zorder=6)
    c.text(.49, 12, 'local expansion', color=ROSE, ha='right', va='center'); c.text(.49, .052, 'local contraction', color=TT, ha='right', va='center')
    c.set(xlabel=r'initial state $x$', ylabel=r'sensitivity $\mathrm{d}\Phi_\theta^\tau/\mathrm{d}x$', xlim=(.06, .5), ylim=(.03, 30))
    for q in (b, c): q.axvline(xm, color=ROSE, dashes=(4, 1.5, 1, 1.5), lw=1, zorder=0); q.axvline(xc, color=TEAL, dashes=(4, 2), lw=1, zorder=0)
    a.axhline(xm, color=ROSE, dashes=(4, 1.5, 1, 1.5), lw=1, zorder=0)
    for q, t in zip((a, b, c), 'abc'): PS.panel_tag(q, t)
    save(fig, 'pulse_maps_v7')


def ratemap():
    p = os.path.join(HERE, 's3_ratemap.npz')
    if os.path.exists(p): d = np.load(p); return d['v'], d['x'], d['r']
    v = np.linspace(.45, .70, 101); x = np.linspace(.04, .42, 191); r = np.array([[S.F(.7, a, b) for a in v] for b in x]); np.savez(p, v=v, x=x, r=r); return v, x, r


def protocols():
    fig = plt.figure(figsize=(PS.W2_IN, 3.55)); fig.set_layout_engine('none')
    L = fig.add_gridspec(1, 1, left=.062, right=.455, top=.945, bottom=.125); R = fig.add_gridspec(2, 1, left=.545, right=.99, top=.945, bottom=.125, hspace=.14)
    a = fig.add_subplot(L[0]); b = fig.add_subplot(R[0]); c = fig.add_subplot(R[1])
    v, x, r = ratemap(); cm = LinearSegmentedColormap.from_list('r', ['#F4F6FB', '#C9D6EA', '#8CA9D0', '#4F79B4', '#274F8E'])
    im = a.pcolormesh(v, x, np.log10(r), cmap=cm, vmin=-2, vmax=6, shading='gouraud', rasterized=True)
    cs = a.contour(v, x, np.log10(r), levels=[0, 2, 4], colors='white', linewidths=.8)
    a.clabel(cs, fmt=lambda q: r'$10^{%d}$' % q, fontsize=8.25, colors='white', manual=[(.468, .30), (.66, .395), (.56, .30)]) if 0 else None
    a.axhspan(S.xm, S.xp, color=PS.TEAL_L, alpha=.85, lw=0, zorder=2)
    for g, n, col, ls, mk in ((S.same, 20, INK, (0, (4, 2)), 'o'), (S.step, 19, INK, '-', 's'), (S.coarse, 4, AMBER, '-', 'X')):
        q = S.seq(.1, g, n); px, py, xb = [], [], .1
        for k in range(n): px += [g(k + 1)] * 2; py += [xb, q[k][0]]; xb = q[k][0]
        a.plot(px, py, color=col, lw=1.3, ls=ls, zorder=4); a.plot([g(k + 1) for k in range(n)], [s[0] for s in q], mk, ms=3.4 if mk != 'X' else 5, mfc=PS.WHITE if mk != 'X' else AMBER, mec=col if mk != 'X' else PS.WHITE, mew=.7 if mk != 'X' else .4, ls='none', zorder=5)
    box = dict(boxstyle='round,pad=.15', fc=PS.WHITE, ec='none', alpha=.85)
    a.text(.4915, .078, 'stepped', color=INK, bbox=box, zorder=6); a.text(.578, .078, 'identical', color=INK, bbox=box, zorder=6); a.text(.656, .245, 'coarse', color='#A66F14', bbox=box, zorder=6)
    a.set(xlabel=r'gate voltage $V_g$ (V)', ylabel=r'state $x$', xlim=(.45, .70), ylim=(.04, .42), xticks=[.45, .5, .55, .6, .65, .7])
    ca = a.inset_axes([.05, .90, .40, .035]); cb = fig.colorbar(im, cax=ca, orientation='horizontal', ticks=[-2, 0, 2, 4, 6]); cb.ax.set_xticklabels([r'$10^{%d}$' % q for q in (-2, 0, 2, 4, 6)], fontsize=8.25); ca.set_title(r'$F_\theta$ (s$^{-1}$)', fontsize=8.25, pad=2); cb.outline.set_linewidth(.5)
    for ax, g, nm in ((b, S.same, 'i'), (c, S.step, 's')):
        ax.axhspan(-2, 2, color=PS.TEAL_L, zorder=0); ax.axhline(0, color=TEAL, dashes=(1, 2), lw=1, zorder=1)
        for x0, mk, ls in X0:
            e = [100 * s[2] for s in S.seq(x0, g, 40)]; n = np.arange(1, 41); ax.plot(n, e, color=INK, lw=1.3, ls=ls, marker=mk, ms=3, mfc=PS.WHITE, mec=INK, mew=.7, markevery=4, label=rf'$x_0$ = {x0:.2f}')
            if nm == 'i': ax.plot(20, e[19], mk, ms=5.5, color=INK, zorder=6)
            else:
                st = next(k for k in range(40) if e[k] >= -2); ax.plot(st + 1, e[st], mk, ms=5.5, color=INK, zorder=6); ax.plot(27, e[26], mk, ms=5.5, mfc=PS.WHITE, mec=INK, mew=1, zorder=5)
        ax.set(xlim=(0, 40), ylim=(-14, 7), yticks=[-10, -5, 0, 5], ylabel=r'deviation from $I_*$ (%)')
    b.axvspan(23, 35, ymin=0, ymax=1, color=PS.GHOST, alpha=.55, lw=0, zorder=-1); b.set_xticklabels([])
    q = S.seq(.1, S.coarse, 4); c.plot(range(1, 5), [100 * s[2] for s in q], color=AMBER, lw=1.3); c.plot(4, 100 * q[-1][2], 'X', ms=6, color=AMBER, mec=PS.WHITE, mew=.4, zorder=6); c.text(4.9, 100 * q[-1][2], 'coarse', color='#A66F14', va='center')
    b.legend(loc='lower right', handlelength=2.6, ncol=1, borderaxespad=.2); c.set_xlabel(r'number of writes $n$')
    for q, t in zip((a, b, c), 'abc'): PS.panel_tag(q, t)
    save(fig, 'programming_protocols_v7')


def disturb():
    fig = plt.figure(figsize=(PS.W1_IN, 3.6)); fig.set_layout_engine('none')
    gs = fig.add_gridspec(2, 1, left=.15, right=.955, top=.955, bottom=.115, hspace=.42); a = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1])
    a.axhspan(-2, 2, color=PS.TEAL_L, zorder=0); a.axhline(0, color=TEAL, dashes=(1, 2), lw=1); a.axhline(2, color=TEAL, lw=1)
    cols = {.2: TEAL, .25: SLATE, .3: INK}
    for U, col in cols.items():
        q = S.Flow(U, .6); T = float(q.T(.42) - q.T(.35)); t = np.logspace(5, 12, 400) * 1e-6; t = t[t < T]; xs = np.array([q.map(.35, u) for u in t])
        a.semilogx(t * 1e6, [100 * (S.h(u) / S.Istar - 1) for u in xs], color=col, lw=1.4, label=rf'{U:.2f} V'); a.plot(q.time(.35, S.xp) * 1e6, 2, 'o', ms=5.5, color=col, mec=PS.WHITE, mew=.8, zorder=5)
    a.set(xlim=(1e5, 1e12), ylim=(-.8, 12), xlabel=r'number of $1\,\mu$s reads', ylabel='read current change (%)'); a.legend(loc='upper left', handlelength=1.8)
    U = np.linspace(.1, .4, 16); N = [S.Flow(u, .6).time(.35, S.xp) * 1e6 for u in U]; b.semilogy(U, N, color=INK, lw=1.4)
    for u, col in cols.items(): b.plot(u, S.Flow(u, .6).time(.35, S.xp) * 1e6, 'o', ms=5.5, color=col, mec=PS.WHITE, mew=.8, zorder=5)
    b.set(xlim=(.1, .4), ylim=(1e5, 1e13), yticks=[1e5, 1e7, 1e9, 1e11, 1e13], xlabel=r'read voltage $U_r$ (V)', ylabel='reads until the upper limit'); b.grid(True, which='major', color=PS.GHOST, lw=.5); b.set_axisbelow(True)
    for q, t in zip((a, b), 'ab'): PS.panel_tag(q, t)
    print('N at .1,.2,.3,.4', [S.Flow(u, .6).time(.35, S.xp) * 1e6 for u in (.1, .2, .3, .4)]); save(fig, 'read_disturb_v1')


if __name__ == '__main__':
    for k in (sys.argv[1:] or ['timing', 'maps', 'protocols', 'disturb']): globals()[k]()
