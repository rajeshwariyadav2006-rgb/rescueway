"""
Produce the Word (.docx) export of the paper.

pandoc reads LaTeX well but not IEEEtran-specific or macro-heavy LaTeX:
\\input{macros} definitions vanish, $\\pm$ inside tight table cells is
dropped (merging "26.3±7.7" into "26.37.7"), \\cmidrule leaks as literal
text, and \\ref{...} renders as "[tab:shield]". Rather than fight each
symptom in the output, this script rewrites paper_build.tex into a
pandoc-friendly equivalent:

  1. every \\RW... macro is textually expanded from macros.tex;
  2. $\\pm$ becomes the Unicode character with thin spacing;
  3. \\cmidrule rules are removed (they are visual sugar);
  4. \\ref/\\autoref are replaced with the static numbers the compiled
     PDF assigns, so the Word text reads identically to the PDF.

The result is converted with pandoc and then verified by rendering.
"""

import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))

SRC = os.path.join(HERE, "paper_build.tex")
FRIENDLY = os.path.join(HERE, "paper_docx.tex")
OUT = os.path.join(HERE, "paper.docx")

# Numbers as assigned by the compiled IEEEtran PDF.
REFS = {
    "tab:flagship": "Table~I",
    "tab:shield": "Table~II",
    "fig:flagship": "Fig.~1",
    "fig:shield": "Fig.~2",
    "fig:noise": "Fig.~3",
    "fig:architecture": "Fig.~4",
    "fig:demand": "Fig.~5",
    "fig:deletion": "Fig.~6",
    "sec:bug": "Section~IV",
    "sec:results": "Section~V",
    "sec:shield": "Section~V-B",
    "sec:noise": "Section~V-C",
    "sec:ablation": "Section~V-D",
    "sec:arch": "Section~V-E",
    "sec:demand": "Section~V-G",
    "sec:measured": "Section~V-H",
}


def load_macros():
    macros = {}
    with open(os.path.join(HERE, "macros.tex")) as f:
        for line in f:
            m = re.match(r"\\newcommand\{\\(RW\w+)\}\{(.*)\}\s*$", line)
            if m:
                macros[m.group(1)] = m.group(2)
    return macros


def main():
    src = open(SRC).read()
    macros = load_macros()

    # Longest names first so \RWablN does not eat \RWablNfoo.
    for name in sorted(macros, key=len, reverse=True):
        src = src.replace(f"\\{name}{{}}", macros[name])
        src = src.replace(f"\\{name}", macros[name])
    src = src.replace("\\input{macros}", "")

    # References -> static numbers; then strip the now-unused labels.
    for key, text in REFS.items():
        src = src.replace(f"Table~\\ref{{{key}}}", text)
        src = src.replace(f"Fig.~\\ref{{{key}}}", text)
        src = src.replace(f"Section~\\ref{{{key}}}", text)
        src = src.replace(f"\\ref{{{key}}}", text.split("~")[-1])
    src = re.sub(r"\\label\{[^}]*\}", "", src)

    # Typography pandoc mangles.
    src = src.replace("$\\pm$", "\u2009\u00b1\u2009")
    src = re.sub(r"\\cmidrule\([lr]+\)\{[-0-9]+\}", "", src)
    src = src.replace("\\IEEEoverridecommandlockouts", "")

    # Math -> plain Unicode text. pandoc converts $...$ to OMML, which
    # LibreOffice's PDF export (and some plagiarism-checker text
    # extractors) silently drop, so entire values like "d=1.48" vanish
    # from the rendered document. Every equation in this paper is simple
    # enough to write as text, which survives every renderer.
    GREEK = {
        "\\eta": "\u03b7",
        "\\rho": "\u03c1",
        "\\tau": "\u03c4",
        "\\delta": "\u03b4",
        "\\ell": "\u2113",
        "\\Delta": "\u0394",
        "\\sigma": "\u03c3",
        "\\gamma": "\u03b3",
        "\\pi": "\u03c0",
    }

    def demath(m):
        t = m.group(1)
        t = t.replace("p_{\\text{Holm}}", "p_Holm")
        t = t.replace("Q\\in\\mathbb{R}^{4320\\times 6}", "Q \u2208 \u211d^(4320\u00d76)")
        for k, v in GREEK.items():
            t = t.replace(k, v)
        t = (
            t.replace("\\geq", "\u2265")
            .replace("\\leq", "\u2264")
            .replace("\\times", "\u00d7")
            .replace("\\to", "\u2192")
            .replace("\\max", "max")
            .replace("|{", "|")
            .replace("}|", "|")
            .replace("{", "")
            .replace("}", "")
        )
        return t

    src = re.sub(r"\$\^\{\\ast\}\$", "*", src)
    src = re.sub(r"\$\^\{\\dagger\}\$", "\u2020", src)
    src = re.sub(r"\$([^$]+)\$", demath, src)

    # The one display-equation block: render as plain centred lines.
    eq_text = (
        "\\begin{center}\n"
        "\u2113 = \u03c4 + q/\u03c1,~~~~~~(1)\\\\\n"
        "\u03b4 = max(0, \u2113 \u2212 \u03b7).~~~~~~(2)\n"
        "\\end{center}"
    )
    src = re.sub(r"\\begin\{align\}.*?\\end\{align\}", lambda _m: eq_text, src, flags=re.S)

    # pandoc drops the IEEEauthorblock author field entirely; inject a
    # plain author paragraph right after \maketitle instead.
    src = src.replace(
        "\\maketitle",
        "\\maketitle\n\n\\begin{center}\n"
        "Bhoomika M Bidari, Rajeshwari H, Varsha R, Amit Kumar, Vishnu S\\\\\n"
        "Department of Artificial Intelligence and Machine Learning, "
        "MVJ College of Engineering, Bengaluru, India\n"
        "\\end{center}\n",
    )
    src = re.sub(r"\\author\{.*?\n\}\n", "", src, flags=re.S)

    # Keywords: pandoc has no IEEEkeywords notion.
    src = re.sub(
        r"\\begin\{IEEEkeywords\}\s*(.*?)\s*\\end\{IEEEkeywords\}",
        lambda m: "\\textbf{Index Terms---}" + " ".join(m.group(1).split()),
        src,
        flags=re.S,
    )

    # Bibliography: \bibitem is invisible to pandoc's docx writer, which
    # collapses the whole list into one run-on paragraph. Convert to an
    # explicit numbered list with [n] labels matching the PDF.
    def bib(m):
        body = m.group(1)
        items = re.split(r"\\bibitem\{[^}]*\}", body)[1:]
        out = ["\\section*{References}", "\\begin{itemize}"]
        for i, it in enumerate(items, 1):
            out.append(f"\\item[{{[{i}]}}] " + " ".join(it.split()))
        out.append("\\end{itemize}")
        return "\n".join(out)

    src = re.sub(
        r"\\begin\{thebibliography\}\{[^}]*\}(.*?)\\end\{thebibliography\}", bib, src, flags=re.S
    )

    open(FRIENDLY, "w").write(src)

    subprocess.run(
        [
            "pandoc",
            FRIENDLY,
            "--resource-path",
            f"{HERE}:{HERE}/figs",
            "--from",
            "latex",
            "--to",
            "docx",
            "-o",
            OUT,
        ],
        check=True,
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
