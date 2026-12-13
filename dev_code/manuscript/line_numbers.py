"""Page and line numbers, in the marked (latexdiff) copy, of the passages the response cites.

Puts invisible line labels at the start and end of each cited paragraph in a scratch copy of
marked/master_diff.tex, compiles it and reads the numbers from the .aux file. Labels do not
change the layout, so the numbers hold for marked/master_diff.pdf.
\\linelabel reports the line after the labelled one in most places, and the aux page can be off
around floats: check every number against the PDF before using it.

Usage: python dev_code/manuscript/line_numbers.py --work <scratch folder>
"""

from __future__ import annotations

import argparse
import os
import re
import shutil

import make_submission as M

# key: (first words, last words) of the cited paragraph in the revised text
ANCHORS = {
    "intro_gap": (
        "An important methodological consideration",
        "yield gain with confidence intervals",
    ),
    "intro_aim": ("The main aim of this study", "used to evaluate the HRB"),
    "soil": ("Soil variables were extracted", "all five were used"),
    "data_summary": ("summarizes the dataset after", "in the neural networks"),
    "splits": (
        "After data preparation, the dataset",
        "not represented in the conclusions",
    ),
    "hrb": (
        "represents a traditional recommendation",
        "information available for their region",
    ),
    "search": ("The recommendation model was searched", "once on the testing trials"),
    "study": ("Each combination of family", "Computing at Purdue University"),
    "protocol": (
        "For each timing, the AI system",
        "testing trials are the unbiased comparison",
    ),
    "metrics": ("Secondary evaluation", "ranking genotypes in a given trial"),
    "statistics": (
        "yields were averaged with equal weight",
        "for multiple comparisons was made",
    ),
    "importance_method": ("The importance of a feature", "the sum over its features"),
    "selection": (
        "no model family clearly dominated after",
        "chosen on the same trials",
    ),
    "accuracy": ("Prediction accuracy was a poor guide", "depending on the target"),
    "comparison": (
        "HRB achieved an average yield",
        "interval criterion described above",
    ),
    "fold2025": ("fold is the only true forward", "from one scenario"),
    "inseason": ("To quantify the agronomic value", "in other crops or models"),
    "importance": ("reports the importance of", "therefore drive the recommendations"),
    "disc_objective": ("The choice of the objective also", "than absolute yield"),
    "disc_inseason": (
        "between the selected in-season",
        "provided negligible improvement",
    ),
    "limitations": ("Several limitations should be", "a gap in the literature"),
    "network": ("all results come from a single", "networks, companies and crops"),
    "deployment": (
        "Our findings have important implications",
        "and the models refitted",
    ),
    "seen": ("This reflects how the seed industry", "once it has been tested"),
}
# what does not count as revised text: comments, deleted groups, latexdiff markers
SKIP = re.compile(
    r"(?<!\\)%[^\n]*|\\DIF(?:add|del)(?:begin|end)(?:FL)?|\\DIFadd(?:FL)?|[{}]"
)
DELETED = re.compile(r"\\DIFdel(?:FL)?\{")
MARKED = re.compile(r"\\DIF(?:add|del)(?:FL)?\{")


def revised_text(body):
    """The text of the revised manuscript and, per character, its position in `body`."""
    hidden = bytearray(len(body))
    for m in DELETED.finditer(body):
        end = M.closing(body, m.end()) + 1
        hidden[m.start() : end] = b"\1" * (end - m.start())
    for m in SKIP.finditer(body):
        hidden[m.start() : m.end()] = b"\1" * (m.end() - m.start())
    text, where = [], []
    for i, c in enumerate(body):
        if hidden[i]:
            continue
        if c.isspace() or c == "~":
            if text and text[-1] == " ":
                continue
            c = " "
        text.append(c)
        where.append(i)
    return "".join(text), where


def outside(body, pos, after):
    """A label inside \\DIFadd{} fails: move it just before or after the group."""
    for m in MARKED.finditer(body):
        end = M.closing(body, m.end()) + 1
        if m.start() < pos < end:
            return end if after else m.start()
    return pos


def label(tex):
    head, body = tex.split("\\begin{document}", 1)
    text, where = revised_text(body)
    spots = []
    for key, (first, last) in ANCHORS.items():
        i = text.find(first)
        j = text.find(last, i)
        if i < 0 or j < 0:
            print("NOT FOUND", key, i, j)
            continue
        start = where[text.index(" ", i)] + 1
        stop = where[text.rindex(" ", i, j + len(last))]
        spots.append((outside(body, start, False), f"\\linelabel{{S:{key}}}"))
        spots.append((outside(body, stop, True), f"\\linelabel{{E:{key}}}"))
    for pos, mark in sorted(spots, reverse=True):
        body = body[:pos] + mark + body[pos:]
    return head + "\\begin{document}" + body


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="submission")
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    shutil.copytree(os.path.join(M.NEW, args.tag, "marked"), args.work)
    path = os.path.join(args.work, "master_diff.tex")
    M.write(path, label(M.read(path)))
    M.compile_tex(args.work, "master_diff.tex")

    aux = M.read_log(os.path.join(args.work, "master_diff.aux"))
    found = dict(
        (m.group(1), (m.group(2), m.group(3)))
        for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^{}]*)\}\{(\d+)\}", aux)
    )
    for key in ANCHORS:
        s, e = found.get("S:" + key), found.get("E:" + key)
        if s and e:
            print(f"{key:18s} page {s[1]}-{e[1]} lines {s[0]}-{e[0]}")
    for name, (number, page) in found.items():
        if name.split(":")[0] in ("tab", "fig", "sec", "appendix"):
            print(f"{name:40s} {number:6s} page {page}")


if __name__ == "__main__":
    main()
