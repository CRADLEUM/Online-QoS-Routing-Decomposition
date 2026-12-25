import subprocess
import tempfile
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(exist_ok=True)


PREAMBLE = r'''\documentclass[border=3pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{amsmath,amssymb}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots,fillbetween}
\pgfplotsset{compat=1.18}
\definecolor{cBlue}{HTML}{0072B2}
\definecolor{cOrange}{HTML}{D55E00}
\definecolor{cAmber}{HTML}{E69F00}
\definecolor{cTeal}{HTML}{009E73}
\definecolor{cPurple}{HTML}{AA4499}
\definecolor{cSky}{HTML}{56B4E9}
\definecolor{cGray}{HTML}{666666}
\begin{document}
'''


STYLE = r'''tick label style={font=\footnotesize},label style={font=\footnotesize},
title style={font=\footnotesize\bfseries},
legend style={font=\footnotesize,draw=none,fill=none,cells={anchor=west},at={(0.5,-0.27)},anchor=north,legend columns=2,column sep=5pt,row sep=2pt},scaled y ticks=false,
ymajorgrids=true,grid style={dotted,black!25},axis lines*=left'''


def compile_fig(body,name):
    source=PREAMBLE+body+'\n\\end{document}\n'
    (OUT/f'{name}.tex').write_text(source)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);(p/'figure.tex').write_text(source)
        r=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','figure.tex'],cwd=p,capture_output=True,text=True)
        if r.returncode:raise RuntimeError(r.stdout[-5000:])
        (OUT/f'{name}.pdf').write_bytes((p/'figure.pdf').read_bytes())
    print('Built',name)
