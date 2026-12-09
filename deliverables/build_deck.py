"""Build the presentation (.pptx) from the same result files as the report.

    .venv/Scripts/python.exe deliverables/build_deck.py

Output: deliverables/slides/LABR_BiLSTM_Presentation.pptx (16:9). Speaker notes on every slide.
"""

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "deliverables"
FIG, FINAL, OUT = D / "figures", D / "final_runs", D / "slides"
NAME = "LABR_BiLSTM_Presentation"

NAVY, ACCENT, GRAY, LIGHT = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0xC8, 0x55, 0x3D), RGBColor(0x5B, 0x66, 0x72), RGBColor(0xEE, 0xF1, 0xF5)
WHITE, INK = RGBColor(255, 255, 255), RGBColor(0x1D, 0x23, 0x2B)
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def slide(self, title: str | None, notes: str, dark: bool = False):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        if dark:
            self.rect(s, 0, 0, W, H, NAVY)
        if title:
            self.text(s, title, 0.6, 0.35, W - 1.2, 0.9, 32, bold=True, font=HEAD, color=WHITE if dark else NAVY)
        if self.n > 1:
            self.text(s, str(self.n), W - 0.9, H - 0.5, 0.5, 0.3, 11, color=GRAY, align=PP_ALIGN.RIGHT)
        s.notes_slide.notes_text_frame.text = notes
        return s

    def rect(self, s, x, y, w, h, fill, rounded=False, line=None):
        shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                 Inches(x), Inches(y), Inches(w), Inches(h))
        shp.fill.solid(); shp.fill.fore_color.rgb = fill
        if line:
            shp.line.color.rgb = line; shp.line.width = Pt(1.25)
        else:
            shp.line.fill.background()
        shp.shadow.inherit = False
        if rounded:
            shp.adjustments[0] = 0.08
        return shp

    def text(self, s, txt, x, y, w, h, size, bold=False, color=INK, font=BODY, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, italic=False):
        """txt: a string, or a list of paragraphs; a paragraph is a string or a list of (text, bold, color) runs."""
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        paras = txt if isinstance(txt, list) else [txt]
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(size * 0.45) if i < len(paras) - 1 else Pt(0)
            runs = para if isinstance(para, list) else [(para, bold, color)]
            for t, b, c in runs:
                r = p.add_run(); r.text = t
                r.font.size, r.font.bold, r.font.italic, r.font.name = Pt(size), b, italic, font
                r.font.color.rgb = c
        return tb

    def bullets(self, s, items, x, y, w, h, size=17, color=INK):
        tb = self.text(s, [[(it, False, color)] if isinstance(it, str) else it for it in items], x, y, w, h, size, color=color)
        for p in tb.text_frame.paragraphs:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(0.28)))); pPr.set("indent", str(-int(Inches(0.28))))
            from pptx.oxml.ns import qn
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
            pPr.append(bu)
            p.space_after = Pt(9)
        return tb

    def image(self, s, path, x, y, w=None, h=None):
        return s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)

    def card(self, s, x, y, w, h, head, body, head_color=NAVY, size=15):
        self.rect(s, x, y, w, h, LIGHT, rounded=True)
        self.text(s, head, x + 0.25, y + 0.2, w - 0.5, 0.5, 18, bold=True, color=head_color, font=HEAD)
        self.text(s, body, x + 0.25, y + 0.78, w - 0.5, h - 0.95, size)

    def stat(self, s, x, y, w, value, label, color=NAVY):
        self.text(s, value, x, y, w, 0.95, 46, bold=True, color=color, font=HEAD)
        self.text(s, label, x, y + 0.95, w, 0.7, 14, color=GRAY)

    def table(self, s, head, rows, x, y, w, col_w, size=13, highlight=None):
        shp = s.shapes.add_table(len(rows) + 1, len(head), Inches(x), Inches(y), Inches(w), Inches(0.4 * (len(rows) + 1)))
        t = shp.table
        for j, cw in enumerate(col_w):
            t.columns[j].width = Inches(cw)
        for i, row in enumerate([head] + rows):
            for j, val in enumerate(row):
                c = t.cell(i, j)
                c.text = str(val)
                c.margin_left = c.margin_right = Inches(0.08)
                c.margin_top = c.margin_bottom = Inches(0.04)
                p = c.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                r = p.runs[0]
                r.font.size, r.font.name = Pt(size), BODY
                c.fill.solid()
                if i == 0:
                    c.fill.fore_color.rgb = NAVY; r.font.color.rgb = WHITE; r.font.bold = True
                elif highlight is not None and i - 1 == highlight:
                    c.fill.fore_color.rgb = RGBColor(0xFB, 0xE9, 0xE4); r.font.bold = True; r.font.color.rgb = INK
                else:
                    c.fill.fore_color.rgb = WHITE if i % 2 else LIGHT; r.font.color.rgb = INK
        return shp


def build(n) -> Path:
    mean, base, best = n["mean"], n["base"], n["best"]
    e3, r0, b = mean.loc["E3_paper_fixed"], mean.loc["R0_paper"], mean.loc[best]
    tf = base.loc["tfidf_logistic_regression"]
    best_short = "S4 (sub-words + mean/max)" if best.startswith("S4") else "C2 (stemming + mean/max)"
    d = Deck()

    # 1 title
    s = d.slide(None, "Introduce the team and the project in one sentence: we re-implemented a BiLSTM sentiment model from "
                      "a 2026 paper and applied it to Arabic book reviews.")
    bg = FIG / "title_background.png"
    if bg.exists():
        d.image(s, bg, 0, 0, W, H)
    d.text(s, "Arabic Book-Review Sentiment Analysis with a BiLSTM", 0.8, 2.0, 8.2, 1.9, 40, bold=True, font=HEAD, color=NAVY)
    d.text(s, "Re-implementing a BiLSTM from an Indonesian e-commerce paper on the LABR dataset", 0.8, 3.95, 8.0, 0.9, 20, color=GRAY)
    from team import TEAM_NO

    d.text(s, [f"Neural Networks and Deep Learning (AI 335) · Team No. {TEAM_NO or '____'}",
               "Capital University · Faculty of Computers and Artificial Intelligence"], 0.8, 5.3, 8.5, 0.9, 15, color=INK)

    # 2 the paper
    s = d.slide("The paper we re-implemented", "The paper compares PyCaret models with a small BiLSTM on 15k Indonesian "
                "product reviews. Its BiLSTM wins with 98.87% test accuracy. Our job: same model, different dataset, compare.")
    d.text(s, "Marpaung et al., “Benchmarking LightGBM and BiLSTM for Sentiment Analysis on Indonesian E-Commerce Reviews”, "
              "arXiv:2605.01322, May 2026", 0.6, 1.25, 12, 0.6, 15, italic=True, color=GRAY)
    d.card(s, 0.6, 2.1, 3.9, 3.0, "Task", "3-class sentiment: Negative, Neutral, Positive")
    d.card(s, 4.72, 2.1, 3.9, 3.0, "Data", "15,000 Indonesian e-commerce reviews (Hugging Face), balanced classes")
    d.card(s, 8.84, 2.1, 3.9, 3.0, "Model", "Embedding 128 → Spatial Dropout 0.3 → BiLSTM 64 → Dense → Softmax · ≈1.5 M params · "
                                           "Adam 1e-3, batch 32, 20 epochs")
    d.stat(s, 0.6, 5.45, 4.0, "98.87 %", "BiLSTM test accuracy (F1 98.87 %)")
    d.stat(s, 4.72, 5.45, 4.0, "98.23 %", "best classical model (LightGBM, TF-IDF)", color=GRAY)

    # 3 our dataset
    s = d.slide("Our dataset: LABR (Arabic book reviews)", "LABR comes from Goodreads. Stars become 3 classes. Point at the "
                "chart: two thirds are Positive, so a model that always says Positive already gets 67.5% accuracy. That is "
                "why we use macro-F1.")
    d.image(s, FIG / "dataset_distribution.png", 0.5, 1.4, w=7.6)
    d.bullets(s, ["60,085 reviews after removing duplicates and leakage",
                  "1–2 stars → Negative · 3 → Neutral · 4–5 → Positive",
                  "Imbalanced: 67.5 % Positive, 13 % Negative",
                  [("Main metric: ", True, NAVY), ("macro-F1", True, ACCENT), (" (every class counts equally)", False, INK)],
                  "Kaggle: ahmedashrafahmed/labr-dataset"], 8.5, 1.6, 4.3, 4.8, 17)

    # 4 pipeline + preprocessing
    s = d.slide("Pipeline and preprocessing", "Walk the pipeline left to right. Stress the negation example: the first "
                "implementation removed negation words as stopwords and flipped the meaning of reviews.")
    d.image(s, FIG / "pipeline.png", 0.4, 1.35, w=12.5)
    d.card(s, 0.6, 4.05, 6.0, 2.75, "Cleaning", "Diacritics, emojis, punctuation and symbols removed · NLTK Arabic stopwords "
                                                "removed · vocabulary of the 10,000 most frequent training words · 100 tokens")
    d.rect(s, 6.85, 4.05, 5.9, 2.75, RGBColor(0xFB, 0xE9, 0xE4), rounded=True)
    d.text(s, "Negation words must stay", 7.1, 4.25, 5.4, 0.5, 18, bold=True, color=ACCENT, font=HEAD)
    d.text(s, [[("لا أنصح بالكتاب", True, INK), ("  “I do not recommend the book”", False, GRAY)],
               [("أنصح بالكتاب", True, INK), ("  “I recommend the book”", False, GRAY)],
               "The stopword list contains لا، لم، ليس، لكن … — we keep them."], 7.1, 4.85, 5.4, 1.9, 16)

    # 5 model
    s = d.slide("The model", "Left: the paper's model as we implemented it, with layer sizes. Right: our improved version; "
                "the changed blocks are outlined. Same embedding size, same LSTM size, same optimizer.")
    d.image(s, FIG / "model_block_diagram.png", 2.45, 1.25, h=5.85)

    # 6 three problems
    s = d.slide("What was wrong with our first implementation", "Before improving anything we checked the code. Three "
                "problems explained most of the weak first result. All three are fixed in the corrected paper model (E3).")
    d.card(s, 0.6, 1.5, 3.9, 3.6, "1 · Negations deleted", "Stopword removal dropped لا / لم / ليس, so negative reviews "
                                                           "looked positive.", ACCENT, 16)
    d.card(s, 4.72, 1.5, 3.9, 3.6, "2 · LSTM read the padding", "Short reviews were padded to 100 tokens and the LSTM kept "
                                                                "reading zeros. Fix: packed sequences, so it stops at the real "
                                                                "last word. A unit test proves the output no longer depends on "
                                                                "padding.", ACCENT, 16)
    d.card(s, 8.84, 1.5, 3.9, 3.6, "3 · Wrong epoch evaluated", "The last epoch was reported, after validation loss had "
                                                                "risen from 0.92 to 2.11 (overfitting). Fix: keep the epoch "
                                                                "with the best validation macro-F1.", ACCENT, 16)
    d.text(s, "Also fixed: duplicate reviews shared between train, validation and test (leakage).", 0.6, 5.5, 12, 0.5, 16, color=GRAY)

    # 7 validation progression
    s = d.slide("One change at a time, chosen on validation", "Each bar changes one thing from the one above it. Selection "
                "used only the validation set. Seed noise is about ±0.005, so small differences are not meaningful.")
    d.image(s, FIG / "validation_progression.png", 0.5, 1.35, h=5.1)
    d.bullets(s, ["Biggest validation gains: packing, mean/max pooling, stemming or sub-words",
                  "Class weights and a 16k sub-word vocabulary did not help",
                  "TF-IDF + Logistic Regression stays a strong baseline"], 9.6, 1.7, 3.2, 5.0, 16)

    # 8 results table
    rows = [["Paper (its own dataset)", "98.87", "0.989*", "0.99"]]
    order = ["R0_paper", "E3_paper_fixed", "S4_norm_spm8k_meanmax", "C2_custom_meanmax_len200"]
    labels = {"R0_paper": "Paper model, first impl. (R0)", "E3_paper_fixed": "Paper model, corrected (E3)",
              "S4_norm_spm8k_meanmax": "S4 sub-words + mean/max (selected on val)",
              "C2_custom_meanmax_len200": "C2 stemming + mean/max (not selected)"}
    for k in order:
        r = mean.loc[k]
        rows.append([labels[k], f"{r['test_accuracy'] * 100:.1f}", f"{r['test_macro_f1']:.3f}", f"{r['test_f1_Neutral']:.3f}"])
    for k, lab in [("tfidf_logistic_regression", "Baseline: TF-IDF + LR"), ("mlp", "Baseline: MLP"), ("majority", "Baseline: always Positive")]:
        r = base.loc[k]
        rows.append([lab, f"{r['accuracy'] * 100:.1f}", f"{r['macro_f1']:.3f}", f"{r['f1_neu']:.3f}"])
    s = d.slide("Test results (used once, mean of 3 seeds)", "Read the table top to bottom: the paper on its own data, our "
                "four BiLSTMs, then the baselines. Our numbers are the mean of three seeds on the LABR test set. S4 was chosen on "
                "validation before we looked at the test set.")
    d.table(s, ["Model", "Accuracy %", "Macro-F1", "Neutral F1"], rows, 0.6, 1.4, 12.1, [6.1, 2.0, 2.0, 2.0], 14, highlight=3)
    d.text(s, "* the paper reports F1 = 98.87 % (one run, balanced Indonesian data).", 0.6, 6.55, 12, 0.4, 12, color=GRAY)

    # 9 chart + stats
    c2 = mean.loc["C2_custom_meanmax_len200"]
    s = d.slide("Did the improvement hold on test?", "Honest answer: the model we selected on validation (S4) did not beat "
                "the corrected paper model on test; the gap is inside its seed spread. C2 did improve, but picking it now "
                "would be choosing on the test set, so we only report it. Lesson: a 0.002 validation gap is below seed noise.")
    d.image(s, FIG / "test_macro_f1.png", 0.5, 1.4, w=8.3)
    d.stat(s, 9.3, 1.5, 3.6, f"{e3['test_macro_f1']:.3f}", "paper model, corrected (E3)")
    d.stat(s, 9.3, 3.1, 3.6, f"{b['test_macro_f1']:.3f}", f"S4, selected on validation ({b['test_macro_f1'] - e3['test_macro_f1']:+.3f})", color=ACCENT)
    d.stat(s, 9.3, 4.7, 3.6, f"{c2['test_macro_f1']:.3f}", f"C2, not selected ({c2['test_macro_f1'] - e3['test_macro_f1']:+.3f})", color=GRAY)

    # 10 confusion matrices + curves
    s = d.slide("Where the errors are", "Most mistakes are Neutral reviews predicted as Positive. The curves show the "
                "validation loss rising after a few epochs (report, Figures 5–6), which is why we keep the best validation epoch.")
    d.image(s, FIG / "E3_paper_fixed_s42_confusion_matrix.png", 0.5, 1.3, h=4.6)
    d.image(s, FIG / f"{best}_s42_confusion_matrix.png", 5.9, 1.3, h=4.6)
    d.text(s, "paper model (E3), seed 42", 0.5, 6.0, 5.3, 0.4, 13, color=GRAY, align=PP_ALIGN.CENTER)
    d.text(s, f"selected model ({best[:2]}), seed 42", 5.9, 6.0, 5.3, 0.4, 13, color=GRAY, align=PP_ALIGN.CENTER)
    neu = n["cm_best"][1]
    d.text(s, [[("Neutral → Positive", True, ACCENT)], [(f"{neu[2]} of {sum(neu)}", True, INK)],
               [("Neutral test reviews are predicted Positive", False, GRAY)]], 11.3, 2.2, 1.7, 3.0, 17)

    # 11 why different
    s = d.slide("Why our results are far from 98.87 %", "The gap is mostly the data, not the model. The paper's own LightGBM "
                "also reaches 98%, so its task is almost separable by words; on LABR the TF-IDF baseline is as strong as "
                "the BiLSTM.")
    d.card(s, 0.6, 1.4, 5.95, 2.45, "Imbalanced classes", "Paper: balanced thirds. LABR: 67.5 % Positive, 13 % Negative.", size=16)
    d.card(s, 6.78, 1.4, 5.95, 2.45, "Noisy Neutral labels", "3 stars ≠ neutral text. In 21 of 30 Neutral errors we read, the "
                                                             "text was clearly positive or negative.", size=16)
    d.card(s, 0.6, 4.1, 5.95, 2.45, "Arabic morphology", "Clitics and dialects: 28.7 % of words unknown with a 10k vocabulary.", size=16)
    d.card(s, 6.78, 4.1, 5.95, 2.45, "Longer, mixed reviews", f"Book reviews mix opinions. TF-IDF + LR reaches "
                                                              f"{tf['macro_f1']:.3f} macro-F1 on the same test set.", size=16)

    # 12 label noise evidence
    s = d.slide("The labels limit the score", "We read 30 Neutral reviews the model got wrong. In 21 the label disagrees with "
                "the text. A model cannot score high on labels like these.", dark=True)
    d.text(s, "21 / 30", 0.8, 1.7, 5.8, 2.2, 96, bold=True, color=WHITE, font=HEAD)
    d.text(s, "Neutral reviews the model “got wrong” whose text is clearly positive or negative — as the model said",
           0.8, 4.0, 5.6, 1.4, 20, color=RGBColor(0xCF, 0xD8, 0xE3))
    d.text(s, "What we would try next", 7.2, 1.9, 5.4, 0.6, 22, bold=True, color=WHITE, font=HEAD)
    d.bullets(s, ["Find noisy training labels automatically (confident learning) and clean the training set only",
                  "Label smoothing", "Pre-trained Arabic word embeddings", "Fine-tune AraBERT as a separate comparison"],
              7.2, 2.65, 5.4, 3.8, 17, color=WHITE)

    # 13 conclusion
    s = d.slide("Conclusion", "Summarise: same model, harder data. Fixing the implementation gave a clear gain; the extra "
                "changes are within seed noise on test, and the label noise in Neutral sets the ceiling.")
    d.bullets(s, [f"We re-implemented the paper's BiLSTM (≈1.4 M parameters) and trained it on LABR",
                  f"Corrected paper model: {e3['test_accuracy'] * 100:.1f} % accuracy, {e3['test_macro_f1']:.3f} macro-F1 (test, 3 seeds)",
                  f"Fixing the first implementation: {r0['test_macro_f1']:.3f} → {e3['test_macro_f1']:.3f} macro-F1; "
                  f"the model selected on validation (S4) reached {b['test_macro_f1']:.3f}",
                  "The paper's 98.87 % does not transfer: imbalanced, noisy, morphologically rich data",
                  "Everything is reproducible from the command line: fixed seeds, validation-only selection, test used once",
                  "Bonus: 3-seed comparison of modified models and a Gradio demo"], 0.6, 1.5, 12.0, 5.3, 20)

    # 14 team
    s = d.slide("Team", "Each member presents the part they worked on.")
    from team import MEMBERS as members, ROLES

    for i, (nm, sid) in enumerate(members):
        col, row = i % 4, i // 4
        x, y = 0.6 + col * 3.07, 1.6 + row * 2.55
        d.rect(s, x, y, 2.85, 2.2, LIGHT, rounded=True)
        d.text(s, nm, x + 0.15, y + 0.2, 2.55, 0.9, 18, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        d.text(s, sid, x + 0.15, y + 1.1, 2.55, 0.4, 14, color=GRAY, align=PP_ALIGN.CENTER)
        d.text(s, ROLES[sid], x + 0.15, y + 1.5, 2.55, 0.55, 13, color=NAVY, align=PP_ALIGN.CENTER)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{NAME}.pptx"
    d.prs.save(path)
    return path


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(D))
    from build_report import load_numbers

    print("written", build(load_numbers()))
