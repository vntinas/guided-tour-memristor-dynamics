"""Batch B5-0: new Fig. 15 (task schematic) + caption + intro sentence.
--preview : patch prev_b5/build_split3/box05.tex (also swaps Fig. 16 to the patterns figure)
--apply   : patch build_split3/box05.tex (backup box05.pre_fig15.bak)
--pdf     : batch pdf source + overlap text"""
import sys, re, shutil
from pathlib import Path

H = Path(__file__).resolve().parent
SP = H.parent

FIG_OLD_START = r"\begin{center}" + "\n" + r"\begin{tikzpicture}"
FIG_OLD_END = r"\label{fig:b5_art}}\par}"

NEW_FIG = r"""\begin{center}
\includegraphics[width=0.94\linewidth]{../figures/fig_b5_task.pdf}
\end{center}
\vspace{-8pt}{\footnotesize\caption{From an image task to one node. Schematic of the digit task of
Du \emph{et al.} \cite{du2017reservoir}, redrawn after their Fig.~1c,d. Each row of a $5\times4$
binary image becomes a four-slot pulse stream, with a write for a white pixel and no input for a
black one, and drives one volatile memristor. One read of each device after its stream gives the
reservoir state $\bar{y}_1$ to $\bar{y}_5$, and only the $5\times10$ readout weights $\Theta$ are
trained to name the digit. Du \emph{et al.} applied the same scheme to handwritten digits with 88
devices \cite{du2017reservoir}. This Box studies a single node, the WO$_x$ device drawn below at
rest, after a burst of pulses and while relaxing toward rest. V$_\mathrm{O}$-rich and
V$_\mathrm{O}$-poor mark regions of high and low oxygen-vacancy concentration. The device drawing
is a schematic illustration and shows no data.\label{fig:b5_art}}\par}"""

SENT_OLD = r"Figure~\ref{fig:b5_art} illustrates such a device at rest, after a burst and while relaxing."
SENT_NEW = (r"In their digit task each row of an image becomes a pulse stream for one device, and a trained "
            r"readout names the digit from the final reads (Fig.~\ref{fig:b5_art}).")


def patch(s):
    a = s.index(FIG_OLD_START)
    b = s.index(FIG_OLD_END) + len(FIG_OLD_END)
    s = s[:a] + NEW_FIG + s[b:]
    assert SENT_OLD in s
    return s.replace(SENT_OLD, SENT_NEW)


if "--preview" in sys.argv:
    p = SP / "prev_b5" / "build_split3" / "box05.tex"
    s = patch(p.read_text(encoding="utf8"))
    s = s.replace("fig_b5_maps_v4.pdf", "fig_b5_patterns.pdf")
    p.write_text(s, encoding="utf8")
    print("preview patched")
if "--apply" in sys.argv:
    p = SP / "build_split3" / "box05.tex"
    shutil.copy(p, p.with_name("box05.pre_fig15.bak"))
    p.write_text(patch(p.read_text(encoding="utf8")), encoding="utf8")
    print("applied")
if "--pdf" in sys.argv:
    cap = NEW_FIG.split(r"\caption{", 1)[1].rsplit(r"\label", 1)[0]
    plain = cap + " " + SENT_NEW
    plain = re.sub(r"\\cite\{[^}]*\}|\\ref\{[^}]*\}", " ", plain)
    plain = re.sub(r"\$[^$]*\$", " ", plain)
    plain = re.sub(r"\\[a-zA-Z]+", " ", plain)
    (SP / "overlap" / "b5f15.txt").write_text(plain, encoding="utf8")
    print("overlap text written")
