"""Render the research brief from evidence/summary.json using ReportLab."""

import argparse
import json
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import simpleSplit

W, H = A4
INK = "#162932"
MUT = "#435B64"
TEAL = "#006C73"
RUST = "#B15B32"
LINE = "#C8D5D4"
PAPER = "#F8FAF8"
L = 45
R = W - 45


class Brief:
    def __init__(self, path):
        self.c = Canvas(str(path), pagesize=A4, pageCompression=1)
        self.c.setTitle("KV Crosswalk | Cross-tokenizer cache transfer")
        self.c.setAuthor("Dun Li Chan")

    def text(self, x, y, t, font="Helvetica", size=10, color=INK):
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(x, H - y, t)

    def rule(self, y):
        self.c.setStrokeColor(HexColor(LINE))
        self.c.setLineWidth(0.6)
        self.c.line(L, H - y, R, H - y)

    def para(self, y, txt, width=None, x=L, size=10.5, lead=15, color=INK):
        lines = simpleSplit(txt, "Helvetica", size, width or R - L)
        for line in lines:
            self.text(x, y, line, size=size, color=color)
            y += lead
        return y

    def start(self, n, kicker, title):
        self.c.setFillColor(HexColor(PAPER))
        self.c.rect(0, 0, W, H, stroke=0, fill=1)
        self.text(L, 38, "KV CROSSWALK", "Helvetica-Bold", 10, TEAL)
        self.text(R - 113, 38, "DUN LI CHAN  /  RESEARCH", "Helvetica", 8, MUT)
        self.rule(49)
        self.text(L, 79, kicker, "Helvetica-Bold", 9, RUST)
        self.text(L, 121, title, "Times-Bold", 30)
        self.rule(H - 43)
        self.text(
            L,
            H - 25,
            "Ministral 3 8B and Qwen3 14B  |  Frozen language models",
            "Helvetica",
            8,
            MUT,
        )
        self.text(R - 22, H - 25, f"{n} / 3", "Helvetica", 8, MUT)

    def sub(self, y, t):
        self.text(L, y, t, "Helvetica-Bold", 14, TEAL)

    def finish(self):
        self.c.showPage()

    def tbl(self, y, cols, headers, body, rowh=24):
        for x, h in zip(cols, headers):
            self.text(x, y, h, "Helvetica-Bold", 8.6, MUT)
        self.rule(y + 7)
        for i, row in enumerate(body):
            y += rowh
            for j, (x, t) in enumerate(zip(cols, row)):
                self.text(x, y, str(t), "Helvetica-Bold" if j == 0 else "Helvetica", 10)
        self.rule(y + 9)
        return y + 9

    def link(self, x, y, label, url):
        self.text(x, y, label, "Helvetica", 9, TEAL)
        self.c.linkURL(
            url, (x, H - y - 2, x + stringWidth(label, "Helvetica", 9), H - y + 9), relative=0
        )


def render(root, path):
    s = json.loads((root / "summary.json").read_text())
    b = Brief(path)
    rep = s["replication"]
    b.start(1, "DIAGNOSTIC  /  EXACT RECALL", "Which cache rows carry an ID?")
    b.para(
        156,
        "A small change to a dispatch manifest exchanges two identifiers that differ by one letter. Can a second model copy the correct one after another model has read the document?",
    )
    b.para(
        207,
        f"I built a translator that uses source keys and values plus tokenizer offsets. On a fresh 64-case replication, correcting the keys moved exact copying from {rep['forward']['learned']['exact']} to {rep['forward']['keys']['exact']} for Ministral to Qwen and from {rep['reverse']['learned']['exact']} to {rep['reverse']['keys']['exact']} in reverse. The native-cache interventions below guided that correction.",
    )
    b.sub(286, "Repairing the two ID spans recovered most answers")
    b.para(
        312,
        "This follow-up uses 16 fresh documents in each direction. Each repair borrows selected entries from the native receiver cache. Bars show exact free-response matches out of 16.",
        size=10,
    )
    b.text(L + 153, 364, "Ministral to Qwen", "Helvetica-Bold", 10, TEAL)
    b.text(L + 319, 364, "Qwen to Ministral", "Helvetica-Bold", 10, RUST)
    methods = [
        ("Mapped cache", "mapped"),
        ("Restore all keys", "native_keys"),
        ("Restore all values", "native_values"),
        ("Restore both ID spans", "two_ids"),
        ("Restore unrelated rows", "control_positions"),
        ("Native document rows", "native"),
    ]
    for i, (name, key) in enumerate(methods):
        y = 400 + 37 * i
        b.text(L, y + 4, name, "Helvetica-Bold" if key == "two_ids" else "Helvetica", 10)
        for j, (d, color) in enumerate((("forward", TEAL), ("reverse", RUST))):
            v = s["repairs"][d][key]["exact"]
            x = L + 153 + j * 166
            b.c.setFillColor(HexColor("#E3EAE7"))
            b.c.rect(x, H - y - 4, 114, 7, fill=1, stroke=0)
            b.c.setFillColor(HexColor(color))
            b.c.rect(x, H - y - 4, 114 * v / 16, 7, fill=1, stroke=0)
            b.text(x + 122, y + 4, str(v), "Helvetica-Bold", 10, color)
    b.rule(612)
    b.sub(648, "What the intervention tells us")
    b.para(
        675,
        "Restoring both the requested ID and the decoy keeps the swap symmetric. The control restores the same number of non-ID rows. Native keys helped more than native values in this cohort. The ID repair shows where native information can rescue copying, even though it requires a full target prefill.",
    )
    b.para(
        756,
        "Each direction uses the same 16 records. Four distinct layouts limit how far these results generalize.",
        size=9,
        color=MUT,
    )
    b.finish()
    b.start(2, "METHOD  /  HELD-OUT EVALUATION", "Learning the token alignment")
    b.para(
        153,
        "Both tokenizers read the same 14 bytes in the word reconciliation. The drawing uses the actual offsets of the two pinned checkpoints.",
    )
    x0 = L + 98
    scale = 23
    for lab, y, spans in (
        ("Ministral", 212, [(0, 2, "re"), (2, 6, "conc"), (6, 14, "iliation")]),
        ("Qwen", 246, [(0, 2, "re"), (2, 14, "conciliation")]),
    ):
        b.text(L, y + 2, lab, "Helvetica-Bold", 10)
        for a, z, t in spans:
            x = x0 + a * scale
            b.c.setFillColor(HexColor("#DCEBE8" if lab == "Ministral" else "#F1E5D9"))
            b.c.rect(x, H - y - 6, (z - a) * scale - 2, 22, fill=1, stroke=0)
            b.text(x + 8, y, t, "Courier", 10)
    b.para(
        289,
        "For Qwen's second row, byte pooling gives conc a weight of 4/12 and iliation a weight of 8/12. The learned gate can choose among the three most recent completed source rows using byte geometry and source K/V features. Each model pair gets its own ridge projection.",
    )
    b.sub(365, "Free answers and forced preference")
    b.para(
        389,
        "Both directions used 32 fresh one-letter swaps and 20 extractive SQuAD questions. In the table, ID is exact copying, pref. counts wins against the one-letter decoy, and F1 is mean QA token overlap on a 0-100 scale.",
        size=10,
    )
    b.text(L + 151, 451, "Ministral to Qwen", "Helvetica-Bold", 10, TEAL)
    b.text(L + 332, 451, "Qwen to Ministral", "Helvetica-Bold", 10, RUST)
    labels = [
        ("Native prefill", "native"),
        ("Header only", "header"),
        ("Last completed", "last"),
        ("Byte pooling", "pool"),
        ("Fixed window", "window"),
        ("Learned window", "learned"),
    ]
    body = []
    for label, key in labels:
        row = [label]
        for d in ("forward", "reverse"):
            a = s[d]["arms"][key]
            row.extend([a["id_exact"], a["prefers_correct"], f"{a['qa_f1_pct']:.1f}"])
        body.append(row)
    b.tbl(
        479,
        [L, L + 152, L + 205, L + 262, L + 333, L + 389, L + 446],
        ["Method", "ID", "Pref.", "F1", "ID", "Pref.", "F1"],
        body,
        22,
    )
    b.sub(656, "What learning changed")
    b.para(
        682,
        "The learned and fixed windows gave the same exact-copy score in both directions. On SQuAD, the learned gate changed mean F1 by +0.5 points forward and -0.9 reverse. A forced win over one decoy frequently coexisted with a third, incorrect string during free generation.",
    )
    b.para(
        759,
        "Each fit used 64 synthetic manifests and 64 SQuAD training passages. Questions and reference answers from the training passages were excluded.",
        size=9,
        color=MUT,
    )
    b.finish()
    b.start(3, "DEPLOYMENT  /  REPRODUCIBILITY", "Testing a deployable correction")
    b.para(
        155,
        "The repair experiment suggested a key-side limitation. I fitted a per-head covariance correction on the same 128 calibration documents, folded it into the projection, and tested a fresh 32-case seed in each direction. The values-only version controls for applying the same procedure elsewhere.",
    )
    rows = []
    for title, arm in (
        ("Native prefill", "native"),
        ("Original learned gate", "learned"),
        ("Correct keys", "keys"),
        ("Correct values", "values"),
    ):
        row = [title]
        for d in ("forward", "reverse"):
            row.extend(
                [
                    f"{s['recolor'][d][arm]['exact']} / 32",
                    f"{rep[d][arm]['exact']} / 64" if arm in rep[d] else "-",
                ]
            )
        rows.append(row)
    b.text(L + 153, 241, "Ministral to Qwen", "Helvetica-Bold", 10, TEAL)
    b.text(L + 334, 241, "Qwen to Ministral", "Helvetica-Bold", 10, RUST)
    b.tbl(
        264,
        [L, L + 153, L + 240, L + 334, L + 421],
        ["Exact ID copied", "First seed", "Replication", "First seed", "Replication"],
        rows,
        19,
    )
    b.para(
        376,
        f"The replication used 16 new layouts and frozen weights. On the same 20 QA questions, the corrected map scored {rep['forward']['keys']['qa_f1_pct']:.1f} F1 forward and {rep['reverse']['keys']['qa_f1_pct']:.1f} reverse. The corresponding original scores were {rep['forward']['learned']['qa_f1_pct']:.1f} and {rep['reverse']['learned']['qa_f1_pct']:.1f}.",
        size=10,
    )
    b.sub(452, "A receiver that sees only a cache and a question")
    b.para(
        480,
        "A separate sender process loaded the source model and constructed a safetensors packet with one KV tensor. A fresh receiver loaded the target model, read the question suffix, and decoded. In both directions the packet matched the research implementation bit for bit and reproduced its generated text.",
    )
    b.para(
        574,
        "The forward corrected example copied MBF-CCT-63. The receiver imported 101 prefix positions, processed 39 question tokens, then decoded one token at a time. The uncorrected packet also reproduced its research output, including its copying error.",
        size=10,
    )
    b.sub(646, "Replication and prior work")
    b.para(
        671,
        "The source archive includes the protocol, per-case evidence, two-direction results and a CPU-only report. Start with README.md. The GPU reproduction and the standalone sender/receiver commands are in REPRODUCE.md.",
        size=10,
    )
    b.link(
        L,
        743,
        "OneTriangle cross-family note",
        "https://onetriangle.ai/blog/cross-family-cache-memory",
    )
    b.link(L + 151, 743, "HeteroFold", "https://arxiv.org/abs/2609.32259")
    b.link(L + 226, 743, "KV Ridge", "https://arxiv.org/abs/2608.03893")
    b.link(
        L + 302,
        743,
        "Speculative Encoding",
        "https://labs.ramp.com/research/speculative-encoding-many-to-many-cache-translation/",
    )
    b.para(
        768,
        "One unordered model pair, short contexts and a small extractive-QA sample. Serving latency and transfer to unseen checkpoints remain open.",
        size=9,
        color=MUT,
    )
    b.finish()
    b.c.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    render(a.evidence, a.out)
