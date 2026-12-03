"""Build the journal submission bundle from the editable sources.

Sources (edit these):
    paper/_paper_sn.tex            Springer Nature manuscript (uses \\input{tables/...})
    paper/Supplementary_Files.tex  supplementary tables S1-S4 (uses \\input{tables/...})
    paper/tables/tabNN-*.tex       one file per table (written by analysis.ipynb, except tab01-tab04)
    paper/_references.bib, fig01-06.pdf, sn-jnl.cls, sn-basic.bst

Output (paper/submission/, flat, no sub-folders):
    manuscript/            main.tex with all tables inlined, references.bib, main.bbl, sn-jnl.cls,
                           sn-basic.bst, fig01-06.pdf, main.pdf   (the .zip contains all but main.pdf)
    manuscript.zip         single flat ZIP with the LaTeX source files
    Supplementary_Files.tex / .pdf

Run from anywhere:  python paper/build_submission.py
"""
import os
import re
import shutil
import subprocess
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "submission")
MAN = os.path.join(OUT, "manuscript")
FIGS = [f"fig0{i}.pdf" for i in range(1, 7)]
AUX = (".aux", ".log", ".out", ".blg", ".fls", ".fdb_latexmk", ".synctex.gz", ".toc", ".lof", ".lot")


def inline_inputs(text):
    """Replace \\input{tables/<file>} by the file content so that the result needs no sub-folders."""
    def sub(m):
        with open(os.path.join(HERE, m.group(1)), encoding="utf8") as f:
            return f.read().rstrip("\n")
    out, n = re.subn(r"\\input\{(tables/[^}]+)\}", sub, text)
    assert "\\input{" not in out, "unresolved \\input"
    return out, n


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return r


def latex(name, cwd, bib=False):
    run(["pdflatex", "-interaction=nonstopmode", name + ".tex"], cwd)
    if bib:
        run(["bibtex", name], cwd)
        run(["pdflatex", "-interaction=nonstopmode", name + ".tex"], cwd)
    r = run(["pdflatex", "-interaction=nonstopmode", name + ".tex"], cwd)
    log = open(os.path.join(cwd, name + ".log"), encoding="utf8", errors="ignore").read()
    errors = re.findall(r"^! .*$", log, re.M)
    undefined = re.findall(r"(?:Citation|Reference) `[^']*' [^\n]*undefined", log)
    return errors, undefined


def clean(cwd, name):
    for ext in AUX:
        p = os.path.join(cwd, name + ext)
        if os.path.exists(p):
            os.remove(p)


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(MAN)

    # ---- manuscript
    with open(os.path.join(HERE, "_paper_sn.tex"), encoding="utf8") as f:
        tex = f.read()
    tex, n = inline_inputs(tex)
    assert "\\bibliography{_references}" in tex
    tex = tex.replace("\\bibliography{_references}", "\\bibliography{references}")
    with open(os.path.join(MAN, "main.tex"), "w", encoding="utf8") as f:
        f.write(tex)
    for src, dst in [("_references.bib", "references.bib"), ("sn-jnl.cls", "sn-jnl.cls"), ("sn-basic.bst", "sn-basic.bst")] + [(g, g) for g in FIGS]:
        shutil.copy(os.path.join(HERE, src), os.path.join(MAN, dst))
    errors, undefined = latex("main", MAN, bib=True)
    print(f"manuscript: {n} tables inlined; errors={errors}; undefined={undefined}")
    clean(MAN, "main")

    # ---- flat zip (LaTeX source bundle)
    zpath = os.path.join(OUT, "manuscript.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in sorted(os.listdir(MAN)):
            if fn != "main.pdf":
                z.write(os.path.join(MAN, fn), arcname=fn)
    print("zip:", sorted(zipfile.ZipFile(zpath).namelist()))

    # ---- supplementary files
    with open(os.path.join(HERE, "Supplementary_Files.tex"), encoding="utf8") as f:
        sup, n2 = inline_inputs(f.read())
    with open(os.path.join(OUT, "Supplementary_Files.tex"), "w", encoding="utf8") as f:
        f.write(sup)
    errors, undefined = latex("Supplementary_Files", OUT)
    print(f"supplementary: {n2} tables inlined; errors={errors}; undefined={undefined}")
    clean(OUT, "Supplementary_Files")


if __name__ == "__main__":
    main()
