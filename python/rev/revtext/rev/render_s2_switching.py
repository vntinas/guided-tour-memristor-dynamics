"""Fig. 4 of the revision (isolated cell). Data computed from the JART equations of Appendix A (review/verify/v_jart.py)."""
import os as _os
_REPO = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_REPO, 'REPO_ROOT')): _REPO = _os.path.dirname(_REPO)
_REPO = _REPO.replace('\\', '/')
import io, contextlib, sys, os
import numpy as np
from scipy.integrate import cumulative_trapezoid
HERE = os.path.dirname(os.path.abspath(__file__)); SP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(SP, 'review', 'verify'))
sys.path.insert(0, _REPO + r'/sims/figures/style')
with contextlib.redirect_stdout(io.StringIO()):
    import v_jart as j
import partii_style as PS
PS.apply()
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

TEAL, ROSE, INK, GRAY, MUTE, AMBER = PS.TEAL_T, PS.ROSE, PS.INK, PS.GRAY, PS.MUTE, PS.AMBER
TL, RL = '#7FBDBA', '#D28B98'
cm = LinearSegmentedColormap.from_list('T', ['#FFF7EA', '#F6D9A8', '#E9A67C', '#C8635A'])
norm = Normalize(293, 1700)

x = np.linspace(0.0, 1.0, 801)
xx = np.r_[1e-4, x[1:-1], 1 - 1e-6]
def prof(V):
    r = [j.f(V, a, True) for a in xx]
    return np.abs([a[0] for a in r]), np.array([a[1] for a in r])
def cum(V, a, b, n=6001):
    s = np.linspace(a, b, n); g = 1 / np.abs([j.f(V, u) for u in s]); c = cumulative_trapezoid(g, np.abs(s - a), initial=0)
    return s, c / c[-1], c[-1]
def tf(V, a, b, n=1601):
    s = np.linspace(a, b, n); return np.trapezoid(1 / np.abs([j.f(V, u) for u in s]), np.abs(s - a))

plt.rcParams['figure.constrained_layout.use'] = False
fig = plt.figure(figsize=(PS.W2_IN, 6.9)); fig.set_layout_engine('none')
gs = fig.add_gridspec(3, 2, left=0.085, right=0.985, top=0.955, bottom=0.062, hspace=0.36, wspace=0.22, height_ratios=[1.1, 1, 1.35])
fs, small = 8.25, 7.5

# (a),(b) switching rate, shaded by temperature
for k, (V, col, dash, t) in enumerate(((0.7, TEAL, '-', 'a'), (-1.0, ROSE, (0, (4, 2)), 'b'))):
    ax = fig.add_subplot(gs[0, k]); r, T = prof(V); lo = 1e-2 if k else 1e0
    ax.set_yscale('log'); im = ax.pcolormesh(xx, [lo, 1e12], np.vstack([T, T]), cmap=cm, norm=norm, shading='gouraud', rasterized=True, zorder=1)
    poly = ax.fill_between(xx, lo, np.maximum(r, lo), fc='none', ec='none'); im.set_clip_path(poly.get_paths()[0], ax.transData)
    ax.semilogy(xx, r, color=col, lw=1.6, ls=dash, zorder=4); fx = np.linspace(.42, .5, 801); fr = np.abs([j.f(V, u) for u in fx]); xm, rm = fx[np.argmax(fr)], fr.max()
    ax.plot(xm, rm, 'o', mfc='w', mec=col, mew=1.2, ms=5, zorder=5)
    ax.annotate('maximum rate\n$x=%.2f$' % xm, (xm, rm), (0.69, rm * (0.6 if k == 0 else 0.9)), fontsize=fs, color=INK,
                arrowprops=dict(arrowstyle='-', lw=0.5, color=GRAY), va='center')
    for g in (0.1, 0.9): ax.axvline(g, color=MUTE, lw=0.6, ls=(0, (1, 1.8)), zorder=2)
    ax.set_xlim(0, 1); ax.set_ylim(lo, 1e13 if k == 0 else 1e10); ax.set_xlabel('State $x$'); ax.set_ylabel(r'Switching rate $|\dot{x}|$ (s$^{-1}$)')
    y0 = lo * (6 if k == 0 else 6)
    ax.annotate('', (0.78 if k == 0 else 0.22, y0), (0.22 if k == 0 else 0.78, y0), arrowprops=dict(arrowstyle='-|>', color=col, lw=1.2))
    ax.text(0.5, y0 * 2.2, '$v_m=%s%.1f$ V' % ('' if V > 0 else '-', abs(V)), ha='center', va='bottom', fontsize=fs, color=col, bbox=dict(fc='w', ec='none', alpha=0.75, pad=1))
    PS.panel_tag(ax, t)
    cax = ax.inset_axes([0.03, 0.83, 0.27, 0.055]); cb = fig.colorbar(ScalarMappable(norm, cm), cax=cax, orientation='horizontal', ticks=[400, 1000, 1600])
    cb.ax.tick_params(labelsize=small, length=2, pad=1); cb.outline.set_linewidth(0.4); cax.set_title('Temperature (K)', fontsize=small, color=GRAY, pad=2)

# (c),(d) cumulative switching time
out = []
for k, (VV, a, b, cols, t) in enumerate((((0.7, 0.4), .1, .9, (TEAL, TL), 'c'), ((-1.0, -0.7), .9, .1, (ROSE, RL), 'd'))):
    ax = fig.add_subplot(gs[1, k])
    for s0 in ((.1, .14), (.86, .9)): ax.axvspan(*s0, color='#EFE7DC', lw=0, zorder=0)
    ax.plot([a, b], [0, 1], color=PS.GHOST, lw=2.6, zorder=1); ax.text(0.45 if k == 0 else 0.53, 0.4375 if k == 0 else 0.4625, 'constant rate', rotation=27 if k == 0 else -27, ha='center', va='center', fontsize=small, color=GRAY, rotation_mode='anchor', bbox=dict(fc='w', ec='none', pad=0.6))
    for V, c, d in zip(VV, cols, ('-', (0, (4, 2)))):
        s, c1, T = cum(V, a, b); out.append((V, T, np.interp(.04, np.abs(s - a), c1) + 1 - np.interp(.76, np.abs(s - a), c1)))
        lab = ('%.0f ns' % (T * 1e9) if T < 1e-6 else '%.0f ms' % (T * 1e3) if T < 1 else '%.0f s' % T)
        ax.plot(s, c1, color=c, lw=1.5, ls=d, zorder=3, label='$%s%.1f$ V, $t_f=$ %s' % ('' if V > 0 else '-', abs(V), lab))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.03); ax.set_xlabel('State $x$'); ax.set_ylabel('Fraction of the switching time')
    ax.legend(loc='lower right' if k == 0 else 'upper right', bbox_to_anchor=(0.86, 0.0) if k == 0 else (0.86, 0.99), fontsize=fs, frameon=False, handlelength=2.4)
    PS.panel_tag(ax, t)

# (e) switching time against amplitude
ax = fig.add_subplot(gs[2, :]); Vs = np.linspace(.05, .72, 68); Vr = np.linspace(-1.2, -.1, 80)
ts = np.array([tf(V, .1, .9) for V in Vs]); tr = np.array([tf(V, .9, .1) for V in Vr]); yr = 10 * 365.25 * 86400
ax.axvspan(0, .8, color=PS.TEAL_L, alpha=.55, lw=0); ax.axvspan(-1.32, 0, color=PS.ROSE_L, alpha=.6, lw=0); ax.axvline(0, color=GRAY, lw=.6)
ax.semilogy(Vs, ts, color=TEAL, lw=1.6); ax.semilogy(Vr, tr, color=ROSE, lw=1.6, ls=(0, (4, 2)))
ax.axhline(yr, color=INK, lw=.8, ls=(0, (4, 2))); ax.axhline(1e-6, color='#9A6A14', lw=.8, ls=(0, (4, 2)))
ax.text(-1.29, yr * .35, 'continuous read, ten years', fontsize=fs, color=INK, va='top'); ax.text(-1.29, 2e-6, r'write, 1 $\mu$s', fontsize=fs, color='#8A5E10', va='bottom')
iv = lambda V, t, T: np.interp(np.log(T), np.log(t)[::-1] if t[0] > t[-1] else np.log(t), V[::-1] if t[0] > t[-1] else V)
v10, v1, r10 = iv(Vs, ts, yr), iv(Vs, ts, 1e-6), iv(Vr, tr, yr)
for V, T, c in ((v10, yr, TEAL), (v1, 1e-6, TEAL), (r10, yr, ROSE)): ax.plot(V, T, 'D', mfc='w', mec=c, mew=1.1, ms=4.5, zorder=5)
ax.text(v10 + .025, yr * 1.8, '$%.2f$ V' % v10, color=TEAL, fontsize=fs, va='bottom'); ax.text(v1 - .015, 2.2e-7, '$%.2f$ V' % v1, color=TEAL, fontsize=fs, va='center', ha='right'); ax.text(r10 - .02, yr * 3, '$-%.2f$ V' % abs(r10), color=ROSE, fontsize=fs, va='bottom', ha='right')
for T in (1e-3, .1, 10.):
    ax.plot(iv(Vs, ts, T), T, 'o', color=TEAL, ms=4.6, mec='w', mew=.6, zorder=5); ax.plot(iv(Vr, tr, T), T, 'o', color=ROSE, ms=4.6, mec='w', mew=.6, zorder=5)
ax.annotate('', (v10, 1e-9), (v1, 1e-9), arrowprops=dict(arrowstyle='<->', color=TEAL, lw=1)); ax.text((v10 + v1) / 2, 1.8e-9, '$%.2f$ V' % (v1 - v10), ha='center', va='bottom', fontsize=fs, color=TEAL)
ax.annotate('', (.755, 1e-6), (.755, yr), arrowprops=dict(arrowstyle='<->', color=TEAL, lw=1)); ax.text(.742, 20, '%.1f decades' % np.log10(yr / 1e-6), rotation=90, ha='right', va='center', fontsize=fs, color=TEAL)
for V, y in ((v10, yr), (v1, 1e-6)): ax.plot([V, V], [1e-9, y], color=TEAL, lw=.5, ls=(0, (1, 1.8)))
ax.text(.40, 4e11, 'SET, $x$ from 0.1 to 0.9', color=TEAL, fontsize=fs, ha='center', va='center'); ax.text(-.66, 4e11, 'RESET, $x$ from 0.9 to 0.1', color=ROSE, fontsize=fs, ha='center', va='center')
ax.set_xlim(-1.32, .8); ax.set_ylim(1e-10, 3e12); ax.set_xlabel('Device voltage $v_m$ (V)'); ax.set_ylabel('Switching time $t_f$ (s)'); PS.panel_tag(ax, 'e')
print(out, v10, v1, r10, np.log10(yr / 1e-6), tr[0])
fig.savefig(os.path.join(SP, 'figures', 's2_switching_v6.pdf'))
fig.savefig(os.path.join(HERE, 's2_switching_v6.png'), dpi=110)
