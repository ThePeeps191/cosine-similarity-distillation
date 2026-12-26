"""ICML-format paper from v3/*.tex plus appendix material of the committed version. SLOT comments are filled from v3/slot_*.tex when present."""
import os,re
R=lambda f:open(f).read()
old=R('stage3/paper/template.tex'); a=R('stage3/paper/appendices_theory.tex')
bar="% ============================================================================\n"
def between(t,x,y): i=t.index(x); return t[i:t.index(y,i+1)]
title=R('v3/title.tex').strip()
main=R('v3/main_a.tex')+"\n"+R('v3/main_b.tex'); abstract=R('v3/abstract.tex')
def slot(t):
    def f(m):
        p=f"v3/slot_{m.group(1).lower()}.tex"; return R(p).rstrip() if os.path.exists(p) else ""
    for _ in range(3): t=re.sub(r"%SLOT-([A-Z]+)",f,t)
    return t
main,abstract=slot(main),slot(abstract)
pre=r'''% !TEX root = template.tex
\documentclass{article}

% Double-blind toggle: \anonymoustrue for submission, \anonymousfalse for the preprint with author names
\newif\ifanonymous
\anonymousfalse
% \anonymoustrue

\usepackage[T1]{fontenc}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{float}
\usepackage{hyperref}
\ifanonymous
\usepackage{icml2026}
\else
\usepackage[preprint]{icml2026}
\fi
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{mathtools}
\usepackage{amsthm}
\usepackage{nicefrac}

\newtheorem{proposition}{Proposition}
\newtheorem{lemma}{Lemma}
\newtheorem{theorem}{Theorem}
\newtheorem{corollary}{Corollary}
\newtheorem*{restate}{Restatement}

\icmltitlerunning{@SHORT@}
\hypersetup{pdftitle={@TITLE@}, pdfsubject={cs.LG, cs.CV}, pdfkeywords={knowledge distillation, quantization, rate-distortion, neural collapse}}
\ifanonymous
\hypersetup{pdfauthor={Anonymous}}
\else
\hypersetup{pdfauthor={Danny Wang}}
\fi

\begin{document}

\twocolumn[
\icmltitle{@TITLE@}
\begin{icmlauthorlist}
\ifanonymous
\icmlauthor{Anonymous Author(s)}{anon}
\else
\icmlauthor{Danny Wang}{ind}
\fi
\end{icmlauthorlist}
\ifanonymous
\icmlaffiliation{anon}{Anonymous Institution}
\icmlcorrespondingauthor{Anonymous}{anonymous@submission}
\else
\icmlaffiliation{ind}{Independent Research, Calgary, Canada}
\icmlcorrespondingauthor{Danny Wang}{dannywang930@gmail.com}
\fi
\icmlkeywords{knowledge distillation, quantization, rate-distortion, neural collapse}
\vskip 0.3in
]
\printAffiliationsAndNotice{}

\begin{abstract}
'''
short,ti=title.split('\n')
pre=pre.replace('@SHORT@',short).replace('@TITLE@',ti)
impact=r'''
\section*{Impact Statement}
This paper studies how to store teacher outputs compactly for knowledge distillation. Smaller tables make it cheaper to train small models and to share teacher outputs. We see no societal consequences beyond those of model compression in general.

'''
# --- appendix ---
worth=between(old,bar+"\\section{What a Label Is Worth}",bar+"\\section{Scalar Codes and Conditioning}")
law=between(old,bar+"\\section{Scalar Codes and Conditioning}",bar+"\\section{Three Ways to Secure Class Identity}")
value="\\section{The Value of a Label}\n\\label{app:value}\n\n"+worth[worth.index("Let $X$ be a teacher"):]
value=value.replace("Section~\\ref{sec:state} adds them.","Figure~\\ref{fig:total} includes them.").replace("(Appendix~\\ref{app:value})","(proof below)")
value=re.sub(r"\n% =+\n?$","\n",value.rstrip()+"\n")
howmuch=between(law,"\\paragraph{How much conditioning","\\paragraph{Condition before PCA.}")
fig3=between(law,"\\begin{figure}[t]","\\paragraph{Logits.}")
logits=law[law.index("An INT8 copy of the projected"):]
i=logits.index("We measure predictive distortion"); j=logits.index("At $r=16$ on ResNet-32")
low="\\section{Conditioned Scalar Codes at Low Rates}\n\\label{app:lowrate}\n\n"+fig3+logits[:i]+logits[j:].rstrip()+" The first term of Theorem~\\ref{thm:prepca} vanishes by $r = 124$, where Post-PCA and Pre-PCA perform alike (Figure~\\ref{fig:lowrate}a). A $256$-way $k$-means index with rank-12 scalar residuals, which needs no label, matches the label-conditioned scalar code ($0.046$ against $0.045$).\n\n"
app=R('v2_proof.tex').replace("\\paragraph{Numerical check.}",R('v2_floor_table.tex')+"\n\\paragraph{Numerical check.}")+"\n"+R('v3/app_groups.tex')
th=a[a.index("\\section{Exact Conditional"):]
# proof of the value theorem moves next to its statement
vi=th.index("\\subsection{Value of a Label: Proof"); vj=th.index("\\section{Finite-Rank Spherical")
vproof=th[vi:vj].replace("\\subsection{Value of a Label: Proof of Theorem~\\ref{thm:value}}\n\\label{app:value}\n","\\paragraph{Proof of Theorem~\\ref{thm:value}.}\n")
vproof=re.sub(r"\n% =+\s*$","\n",vproof)
th=th[:vi]+th[vj:]
app+=value+"\n"+vproof+"\n"+low+th
rest=old[old.index("\\section{Predictor Details, Training Checkpoints"):old.index("\\end{document}")]
rest=rest.replace("\\begin{proposition}[Class-Conditional Distortion Identity]",howmuch.strip()+"\n\n\\begin{proposition}[Class-Conditional Distortion Identity]",1)
rest=rest.replace("\\subsection{A Metric That Failed}",R("v3/app_intervention.tex")+R("v3/app_lossweight.tex")+"\\subsection{A Metric That Failed}",1)
app+="\n"+rest
app=app.replace("\\ref{sec:state}","\\ref{sec:remove}").replace("\\ref{sec:law}","\\ref{sec:remove}").replace("Section~\\ref{sec:worth}","Appendix~\\ref{app:value}")
app=app.replace("[H]","[h]")
setup="Center the teacher features"
if "\\emph{Global} codes" not in app: pass
doc=pre+abstract.strip()+"\n\\end{abstract}\n\n"+main+impact+"\\bibliographystyle{icml2026}\n\\bibliography{references}\n\n\\newpage\n\\appendix\n\\onecolumn\n\\input{appendices_theory}\n\n\\end{document}\n"
open('mirror/paper/template.tex','w').write(doc); open('mirror/paper/appendices_theory.tex','w').write(app)
