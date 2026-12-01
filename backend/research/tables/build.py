"""
Assemble paper.tex into a self-contained document.

\input inside a tabular environment is fragile: the file's terminating
newline is read as a cell token, so \bottomrule lands mid-row and TeX
reports a misplaced \noalign. Substituting the row bodies textually
before compilation avoids the problem entirely and has the side benefit
that the compiled source is a single auditable file.
"""

import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))


def expand(match):
    name = match.group(1)
    path = os.path.join(HERE, name + ".tex")
    if not os.path.exists(path):
        return f"\\multicolumn{{2}}{{l}}{{\\emph{{[{name}: not yet generated]}}}} \\\\"
    body = open(path).read().strip()
    return body.rstrip("%").rstrip()


src = open(os.path.join(HERE, "paper.tex")).read()
src = re.sub(r"\\input\{(?!macros)([a-z_]+)\}", expand, src)
out = os.path.join(HERE, "paper_build.tex")
open(out, "w").write(src)

for _ in range(2):
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "paper_build.tex"],
        cwd=HERE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
log = open(os.path.join(HERE, "paper_build.log")).read()
errors = [l for l in log.splitlines() if l.startswith("!")]
print(f"LaTeX errors: {len(errors)}")
for e in errors[:5]:
    print("  ", e)
