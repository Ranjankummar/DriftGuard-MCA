"""
Render the eight-section analysis report (report_service.build_report) as a PDF with ReportLab.

The PDF contains exactly what the JSON report contains: no number is computed here except for
display formatting and chart scaling. Design notes:
  * Font: Bitstream Vera, shipped inside the reportlab package, so the PDF looks the same on every
    machine. The three characters the reports use that Vera lacks are replaced (-> chi delta).
  * Chart colours for a white page: reference #2a78d1 (blue), new #c4520c (orange), checked for
    colour-blind separation (CVD delta-E 26) and >= 3:1 contrast. Series are also named in a legend.
  * Status colours are only ever shown next to the status text, never alone.
  * No internal file paths are written into the PDF.
"""
from __future__ import annotations

import math
import os
from io import BytesIO
from typing import Any, Iterable
from xml.sax.saxutils import escape

import reportlab
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (CondPageBreak, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

# ---------------------------------------------------------------- fonts, colours, styles
_FONT_DIR = os.path.join(os.path.dirname(reportlab.__file__), "fonts")
_FONTS_READY = False


def _register_fonts() -> None:
    global _FONTS_READY
    if _FONTS_READY:
        return
    for name, file in (("Vera", "Vera.ttf"), ("Vera-Bold", "VeraBd.ttf"), ("Vera-Italic", "VeraIt.ttf"),
                       ("Vera-BoldItalic", "VeraBI.ttf")):
        pdfmetrics.registerFont(TTFont(name, os.path.join(_FONT_DIR, file)))
    pdfmetrics.registerFontFamily("Vera", normal="Vera", bold="Vera-Bold", italic="Vera-Italic",
                                  boldItalic="Vera-BoldItalic")
    _FONTS_READY = True


INK = colors.HexColor("#1a2233")
MUTED = colors.HexColor("#5b6578")
LINE = colors.HexColor("#d5dae3")
HEAD_FILL = colors.HexColor("#eef1f6")
ZEBRA = colors.HexColor("#f7f8fb")
REFERENCE = colors.HexColor("#2a78d1")
NEW = colors.HexColor("#c4520c")

GOOD, WARNING, CRITICAL, NEUTRAL = "#0aac23", "#fbb315", "#dc3c3d", "#6b7894"
STATUS_COLOUR = {
    # input / prediction drift
    "Drift Detected": CRITICAL, "Dataset Drift": CRITICAL, "Inconclusive": WARNING,
    "Partial Drift": WARNING, "No Significant Drift": GOOD, "Insufficient Data": NEUTRAL,
    # performance
    "Degradation Confirmed": CRITICAL, "Possible Degradation": WARNING, "Minor Degradation": WARNING,
    "No Significant Degradation": GOOD, "Improved": GOOD, "Not Evaluated": NEUTRAL,
    "Insufficient Labels": NEUTRAL, "Baseline Unavailable": NEUTRAL,
    # recommendation
    "Retraining Recommended": CRITICAL, "Investigate": WARNING, "Monitor": GOOD,
    # analysis / validation
    "completed": GOOD, "valid": GOOD, "valid_with_warnings": WARNING, "invalid": CRITICAL, "failed": CRITICAL,
}

PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
CONTENT_W = PAGE_W - 2 * MARGIN


def _styles() -> dict[str, ParagraphStyle]:
    base = ParagraphStyle("body", fontName="Vera", fontSize=9, leading=12.5, textColor=INK)
    return {
        "body": base,
        "small": ParagraphStyle("small", parent=base, fontSize=7.5, leading=10, textColor=MUTED),
        "cell": ParagraphStyle("cell", parent=base, fontSize=8, leading=10.5),
        "cellb": ParagraphStyle("cellb", parent=base, fontName="Vera-Bold", fontSize=8, leading=10.5),
        "head": ParagraphStyle("head", parent=base, fontName="Vera-Bold", fontSize=7.5, leading=10, textColor=MUTED),
        "title": ParagraphStyle("title", parent=base, fontName="Vera-Bold", fontSize=19, leading=23),
        "subtitle": ParagraphStyle("subtitle", parent=base, fontSize=10, leading=14, textColor=MUTED),
        "h2": ParagraphStyle("h2", parent=base, fontName="Vera-Bold", fontSize=12.5, leading=16,
                             spaceBefore=10, spaceAfter=5, keepWithNext=1),
        "h3": ParagraphStyle("h3", parent=base, fontName="Vera-Bold", fontSize=9.5, leading=13,
                             spaceBefore=7, spaceAfter=3, keepWithNext=1),
        "headline": ParagraphStyle("headline", parent=base, fontName="Vera-Bold", fontSize=10.5, leading=15,
                                   spaceAfter=2, keepWithNext=1),
        "bullet": ParagraphStyle("bullet", parent=base, leftIndent=10, bulletIndent=0, spaceAfter=2),
    }


# ---------------------------------------------------------------- text helpers
_REPLACE = str.maketrans({"→": "->", "χ": "chi", "Δ": "delta "})


def clean(value: Any) -> str:
    """Text safe for a ReportLab Paragraph: missing glyphs replaced, markup characters escaped."""
    return escape(str(value).translate(_REPLACE))


def fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return "—"
        if v == 0:
            return "0"
        if abs(v) >= 1000:
            return f"{v:,.1f}"
        if abs(v) < 0.001:
            return f"{v:.2e}"
        return f"{v:.{digits}g}"
    if isinstance(v, (list, tuple)):
        return ", ".join(fmt(x, digits) for x in v) or "—"
    return str(v)


def fmt_p(p: Any) -> str:
    if p is None:
        return "—"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def signed(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    return ("+" if v >= 0 else "") + fmt(float(v), digits)


def pct(v: Any) -> str:
    return "—" if v is None else f"{v * 100:+.1f}%"


def status_text(status: Any, style: ParagraphStyle) -> Paragraph:
    """Coloured bullet + the status in words (colour is never the only cue)."""
    if status is None:
        return Paragraph("—", style)
    c = STATUS_COLOUR.get(str(status), NEUTRAL)
    return Paragraph(f'<font color="{c}" size="{style.fontSize + 4}">•</font> {clean(status)}', style)


# ---------------------------------------------------------------- layout helpers
def _table(rows: list[list[Any]], widths: list[float], header: bool = True, zebra: bool = True,
           align_right: Iterable[int] = ()) -> Table:
    st = _styles()
    body: list[list[Any]] = []
    for r_i, row in enumerate(rows):
        out = []
        for c_i, cell in enumerate(row):
            if isinstance(cell, (Paragraph, Drawing, Table)):
                out.append(cell)
            else:
                style = st["head"] if header and r_i == 0 else st["cell"]
                if c_i in align_right and not (header and r_i == 0):
                    style = ParagraphStyle("r", parent=style, alignment=2, fontName="Courier", fontSize=8)
                elif c_i in align_right:
                    style = ParagraphStyle("rh", parent=style, alignment=2)
                out.append(Paragraph(clean(cell), style))
        body.append(out)
    t = Table(body, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    cmds = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE)]
    if header:
        cmds += [("BACKGROUND", (0, 0), (-1, 0), HEAD_FILL), ("LINEBELOW", (0, 0), (-1, 0), 0.8, LINE)]
    if zebra:
        for i in range(1 if header else 0, len(body)):
            if i % 2 == 0:
                cmds.append(("BACKGROUND", (0, i), (-1, i), ZEBRA))
    t.setStyle(TableStyle(cmds))
    return t


def _kv(pairs: list[tuple[str, Any]], key_w: float = 48 * mm) -> Table:
    st = _styles()
    rows = [[Paragraph(clean(k), st["head"]), v if isinstance(v, (Paragraph, Table)) else Paragraph(clean(fmt(v)), st["cell"])]
            for k, v in pairs]
    return _table(rows, [key_w, CONTENT_W - key_w], header=False, zebra=True)


def _bullets(items: Iterable[str], style: ParagraphStyle | None = None) -> list[Paragraph]:
    style = style or _styles()["bullet"]
    return [Paragraph(clean(i), style, bulletText="•") for i in items]


def _note(text: str) -> Paragraph:
    return Paragraph(clean(text), _styles()["small"])


# ---------------------------------------------------------------- charts
def _legend(d: Drawing, x: float, y: float, items: list[tuple[str, Any]]) -> None:
    for label, colour in items:
        d.add(Rect(x, y, 7, 7, fillColor=colour, strokeColor=None))
        d.add(String(x + 10, y + 0.5, label, fontName="Vera", fontSize=7, fillColor=INK))
        x += 14 + pdfmetrics.stringWidth(label, "Vera", 7) + 8


def psi_chart(features: list[dict], psi_moderate: float, psi_major: float, max_rows: int = 20) -> Drawing:
    """Horizontal bars of PSI per feature with the two PSI band thresholds marked."""
    rows = sorted(features, key=lambda f: -(f.get("psi") or 0))[:max_rows]
    label_w, value_w, bar_h, gap = 34 * mm, 14 * mm, 9, 4
    top_pad, bottom_pad = 18, 18
    height = top_pad + len(rows) * (bar_h + gap) + bottom_pad
    d = Drawing(CONTENT_W, height)
    plot_x, plot_w = label_w, CONTENT_W - label_w - value_w
    vmax = max([f.get("psi") or 0 for f in rows] + [psi_major * 1.3])
    scale = plot_w / vmax
    y0 = bottom_pad
    for i, f in enumerate(reversed(rows)):
        y = y0 + i * (bar_h + gap)
        name = str(f["feature"])
        while pdfmetrics.stringWidth(name, "Vera", 7.5) > label_w - 6 and len(name) > 4:
            name = name[:-2] + "…"
        d.add(String(label_w - 4, y + 2, name, fontName="Vera", fontSize=7.5, fillColor=INK, textAnchor="end"))
        psi = f.get("psi")
        if psi is not None:
            d.add(Rect(plot_x, y, max(psi * scale, 0.5), bar_h, fillColor=REFERENCE, strokeColor=None))
            d.add(String(plot_x + psi * scale + 3, y + 2, fmt(psi, 3), fontName="Vera", fontSize=7, fillColor=INK))
        else:
            d.add(String(plot_x + 3, y + 2, "not computed", fontName="Vera-Italic", fontSize=7, fillColor=MUTED))
    axis_top = y0 + len(rows) * (bar_h + gap) - gap + 2
    d.add(Line(plot_x, y0 - 3, plot_x, axis_top, strokeColor=MUTED, strokeWidth=0.6))
    # moderate label to the left of its line, major to the right of its line: they can never overlap
    for value, label, anchor, dx in ((psi_moderate, f"moderate {psi_moderate:g}", "end", -2),
                                     (psi_major, f"major {psi_major:g}", "start", 2)):
        x = plot_x + value * scale
        d.add(Line(x, y0 - 3, x, axis_top + 6, strokeColor=MUTED, strokeWidth=0.6, strokeDashArray=[2, 2]))
        d.add(String(x + dx, axis_top + 3, label, fontName="Vera", fontSize=6.5, fillColor=MUTED, textAnchor=anchor))
    d.add(String(plot_x, 3, "Population Stability Index (PSI) — higher means a larger distribution shift",
                 fontName="Vera", fontSize=6.5, fillColor=MUTED))
    return d


def distribution_chart(chart: dict, title: str, width: float, height: float = 58 * mm) -> Drawing | None:
    """Grouped bars (reference vs new share) for a histogram or a categorical bar chart."""
    if not chart:
        return None
    if chart.get("type") == "histogram":
        groups = [(b.get("label", ""), b.get("reference") or 0, b.get("new") or 0) for b in chart.get("bins", [])]
    elif chart.get("type") == "bar":
        groups = [(str(c.get("category", "")), c.get("reference") or 0, c.get("new") or 0)
                  for c in chart.get("categories", [])]
    else:
        return None
    if not groups:
        return None
    d = Drawing(width, height)
    left, right, bottom, top = 26, 4, 22, 24
    pw, ph = width - left - right, height - bottom - top
    vmax = max(max(r, n) for _, r, n in groups) or 1
    nice, n_ticks = _nice_ticks(vmax)
    d.add(String(0, height - 9, title, fontName="Vera-Bold", fontSize=7.8, fillColor=INK))
    _legend(d, 0, height - 20, [("Reference", REFERENCE), ("New", NEW)])
    for k in range(n_ticks + 1):
        v = nice * k / n_ticks
        y = bottom + ph * k / n_ticks
        d.add(Line(left, y, left + pw, y, strokeColor=LINE, strokeWidth=0.4))
        d.add(String(left - 3, y - 2.5, f"{v * 100:g}%", fontName="Vera", fontSize=6, fillColor=MUTED,
                     textAnchor="end"))
    slot = pw / len(groups)
    bar_w = max(min(slot * 0.38, 14), 0.8)
    step = max(1, math.ceil(len(groups) / 8))
    for i, (label, r, n) in enumerate(groups):
        cx = left + slot * (i + 0.5)
        for value, colour, dx in ((r, REFERENCE, -bar_w - 0.4), (n, NEW, 0.4)):
            h = ph * value / nice
            if h > 0:
                d.add(Rect(cx + dx, bottom, bar_w, h, fillColor=colour, strokeColor=None))
        if i % step == 0:
            text = label if len(label) <= 10 else label[:9] + "…"
            d.add(String(cx, bottom - 9, text, fontName="Vera", fontSize=6, fillColor=MUTED, textAnchor="middle"))
    d.add(Line(left, bottom, left + pw, bottom, strokeColor=MUTED, strokeWidth=0.6))
    d.add(String(left, 2, "share of rows per bin" if chart.get("type") == "histogram" else "share of rows per category",
                 fontName="Vera", fontSize=6, fillColor=MUTED))
    return d


def _nice_ticks(v: float) -> tuple[float, int]:
    """(top, number of intervals) with round tick values, for shares in 0..1."""
    for step in (0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25):
        n = math.ceil(v / step - 1e-9)
        if n <= 5:
            return max(n, 1) * step, max(n, 1)
    return 1.0, 4


def interval_chart(low: float, high: float, point: float, threshold: float | None, label: str,
                   threshold_label: str) -> Drawing:
    """A 95 % interval drawn against zero (and the practical tolerance, when given)."""
    width, height = CONTENT_W, 40
    d = Drawing(width, height)
    values = [low, high, point, 0.0] + ([threshold] if threshold is not None else [])
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.12 or 1.0
    lo, hi = lo - pad, hi + pad
    x0, pw = 10, width - 20

    def X(v: float) -> float:
        return x0 + (v - lo) / (hi - lo) * pw

    y = 18
    d.add(Line(x0, y, x0 + pw, y, strokeColor=LINE, strokeWidth=0.6))
    d.add(Line(X(0), y - 9, X(0), y + 9, strokeColor=MUTED, strokeWidth=0.8))
    d.add(String(X(0), y + 11, "0 (no change)", fontName="Vera", fontSize=6.5, fillColor=MUTED, textAnchor="middle"))
    if threshold is not None:
        d.add(Line(X(threshold), y - 9, X(threshold), y + 9, strokeColor=MUTED, strokeWidth=0.8,
                   strokeDashArray=[2, 2]))
        d.add(String(X(threshold), y - 17, threshold_label, fontName="Vera", fontSize=6.5, fillColor=MUTED,
                     textAnchor="middle"))
    d.add(Line(X(low), y, X(high), y, strokeColor=INK, strokeWidth=2))
    for v in (low, high):
        d.add(Line(X(v), y - 4, X(v), y + 4, strokeColor=INK, strokeWidth=1))
    d.add(Rect(X(point) - 2.5, y - 2.5, 5, 5, fillColor=INK, strokeColor=None))
    d.add(String(X(point), y + 11 if abs(X(point) - X(0)) > 60 else y - 17 if threshold is None else y + 11,
                 f"{label} {signed(point)}", fontName="Vera-Bold", fontSize=6.5, fillColor=INK, textAnchor="middle"))
    return d


# ---------------------------------------------------------------- page decoration
class _NumberedCanvas(rl_canvas.Canvas):
    """Adds 'Page n of m' and a footer to every page (two-pass, so m is known)."""

    footer_text = ""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pages: list[dict] = []

    def showPage(self):  # noqa: N802 (ReportLab API)
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._pages)
        for state in self._pages:
            self.__dict__.update(state)
            self.setFont("Vera", 7)
            self.setFillColor(MUTED)
            self.setStrokeColor(LINE)
            self.line(MARGIN, 12 * mm, PAGE_W - MARGIN, 12 * mm)
            self.drawString(MARGIN, 8.5 * mm, self.footer_text)
            self.drawRightString(PAGE_W - MARGIN, 8.5 * mm, f"Page {self._pageNumber} of {total}")
            super().showPage()
        super().save()


# ---------------------------------------------------------------- the report
def _section(title: str) -> list:
    st = _styles()
    return [CondPageBreak(40 * mm), Paragraph(clean(title), st["h2"]),
            Table([[""]], colWidths=[CONTENT_W], rowHeights=[0.8],
                  style=TableStyle([("LINEABOVE", (0, 0), (-1, -1), 0.8, INK)])), Spacer(1, 4)]


def _not_available(report: dict, what: str) -> Paragraph:
    status = report.get("analysis_status")
    reason = (f"the analysis did not complete (status: {status})" if status != "completed"
              else "this information was not produced for this analysis")
    return Paragraph(clean(f"{what} is not available: {reason}."), _styles()["body"])


def render_pdf(report: dict[str, Any]) -> bytes:
    """Build the PDF for one report dict (the output of report_service.build_report)."""
    _register_fonts()
    st = _styles()
    buf = BytesIO()
    short = str(report.get("analysis_id", ""))[:8]
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN,
                            bottomMargin=18 * mm, title=f"DriftGuard analysis report {short}",
                            author="DriftGuard", subject="ML model drift analysis report",
                            creator="DriftGuard (ReportLab)")
    story: list = []
    m = report.get("section_1_model") or {}
    ds = report.get("section_2_datasets") or {}
    drift = report.get("section_3_data_drift")
    pred = report.get("section_4_predictions")
    perf = report.get("section_5_performance")
    rec = report.get("section_6_recommendation")
    retr = report.get("section_7_retraining") or {}

    # ---- title block + summary
    story += [Paragraph("DriftGuard Analysis Report", st["title"]),
              Paragraph(clean(f"Model drift detection and retraining assessment · analysis {short} · "
                              f"generated {_when(report.get('generated_at'))}"),
                        st["subtitle"]), Spacer(1, 8)]
    if rec:
        box = Table([[status_text(rec["status"], st["headline"])],
                     [Paragraph(clean(rec.get("headline", "")), st["body"])],
                     [Paragraph(clean(f"Priority: {rec.get('priority', '—')}. This is an automated recommendation; "
                                      "replacing the model always requires explicit human approval."), st["small"])]],
                    colWidths=[CONTENT_W])
        box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, LINE), ("BACKGROUND", (0, 0), (-1, -1), ZEBRA),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, 0), 7),
                                 ("BOTTOMPADDING", (0, -1), (-1, -1), 7)]))
        story += [box, Spacer(1, 8)]
    summary_rows = [["Area", "Result", "In one sentence"],
                    ["Analysis", status_text(report.get("analysis_status"), st["cell"]),
                     f"Model '{m.get('name', '—')}' v{m.get('version_number', '—')} ({m.get('task_type', '—')})"],
                    ["Input data drift", status_text(drift and drift.get("overall_status"), st["cell"]),
                     (drift or {}).get("explanation", "Not available.")],
                    ["Prediction behaviour", status_text(pred and pred.get("status"), st["cell"]),
                     (pred or {}).get("explanation", "Not available.")],
                    ["Performance (labels)", status_text(perf and perf.get("status"), st["cell"]),
                     (perf or {}).get("explanation", "Not available.")],
                    ["Retraining", Paragraph(clean(retr.get("decision") or ("Not performed" if not retr.get("performed")
                                                                             else retr.get("status") or "—")), st["cell"]),
                     _retraining_sentence(retr)]]
    story.append(_table(summary_rows, [32 * mm, 42 * mm, CONTENT_W - 74 * mm]))

    # ---- 1 model
    story += _section("1. Model information")
    det = m.get("details") or {}
    pairs = [("Model name", m.get("name")), ("Task type", m.get("task_type")),
             ("Version", f"{fmt(m.get('version_number'))} ({m.get('version_status') or '—'})"),
             ("Upload date", str(m.get("uploaded_at") or "—").replace("T", " ")[:19]),
             ("Estimator", m.get("estimator")), ("Model class", det.get("model_class")),
             ("Pipeline steps", det.get("pipeline_steps")), ("Built-in preprocessing", det.get("has_builtin_preprocessing")),
             ("Number of features", det.get("n_features")), ("Feature names", det.get("feature_names")),
             ("Classes", det.get("classes")), ("Probability outputs", det.get("supports_predict_proba")),
             ("scikit-learn (trained / runtime)", f"{det.get('sklearn_version_trained') or 'not recorded'} / "
                                                  f"{det.get('sklearn_version_runtime') or '—'}")]
    story.append(_kv([(k, v) for k, v in pairs if v is not None]))
    params = det.get("params") or {}
    if params:
        story += [Paragraph("Estimator parameters", st["h3"]),
                  _note("  ·  ".join(f"{k} = {fmt(v)}" for k, v in params.items()))]

    # ---- 2 datasets
    story += _section("2. Dataset information")
    ref, new = ds.get("reference") or {}, ds.get("new") or {}
    val = ds.get("validation") or {}
    rows = [["", "Reference dataset", "New dataset"],
            ["Name", ref.get("name"), new.get("name")],
            ["Rows", fmt(ref.get("rows")), fmt(new.get("rows"))],
            ["Columns", fmt(ref.get("columns")), fmt(new.get("columns"))],
            ["Validation at upload", status_text(ref.get("upload_validation_status"), st["cell"]),
             status_text(new.get("upload_validation_status"), st["cell"])],
            ["Validation for this analysis", status_text(ref.get("analysis_validation_status"), st["cell"]),
             status_text(new.get("analysis_validation_status"), st["cell"])],
            ["Uploaded", str(ref.get("uploaded_at") or "—")[:19].replace("T", " "),
             str(new.get("uploaded_at") or "—")[:19].replace("T", " ")]]
    story.append(_table(rows, [48 * mm, (CONTENT_W - 48 * mm) / 2, (CONTENT_W - 48 * mm) / 2]))
    ftypes = val.get("feature_types") or {}
    story += [Spacer(1, 4), _kv([
        ("Target column", ds.get("target_column") or "none — prediction-only analysis (no labels used)"),
        ("Features found (model features present)", f"{len(ftypes)} ({sum(t == 'numeric' for t in ftypes.values())} numeric, "
                              f"{sum(t == 'categorical' for t in ftypes.values())} categorical)" if ftypes else None),
        ("Validation result", f"{fmt(val.get('error_count'))} error(s), {fmt(val.get('warning_count'))} warning(s)"
         if val else "not available")])]
    issues = [(sec.get("subject", name), i) for name, sec in (val.get("sections") or {}).items() for i in sec.get("issues", [])]
    if issues:
        story.append(Paragraph("Validation issues", st["h3"]))
        story.append(_table([["Checked", "Severity", "Issue"]] +
                            [[s, i.get("severity", "—"), i.get("message", "")] for s, i in issues[:30]],
                            [38 * mm, 20 * mm, CONTENT_W - 58 * mm]))
        if len(issues) > 30:
            story.append(_note(f"{len(issues) - 30} more issue(s) are listed in the JSON report."))

    # ---- 3 drift
    story += _section("3. Data drift report")
    if not drift:
        story.append(_not_available(report, "Drift analysis"))
    else:
        cfg = drift.get("configuration") or {}
        story += [status_text(drift["overall_status"], st["headline"]), Spacer(1, 2),
                  Paragraph(clean(drift.get("explanation", "")), st["body"]), Spacer(1, 4),
                  _note(f"{drift.get('features_tested')} feature(s) tested; drifted: "
                        f"{', '.join(drift.get('features_drifted') or []) or 'none'}. Numeric features: "
                        f"Kolmogorov-Smirnov test; categorical: chi-square test; p-values adjusted with the "
                        f"{cfg.get('correction', 'holm')} method at alpha = {cfg.get('alpha', '—')}. "
                        f"PSI bands: < {cfg.get('psi_moderate', 0.1)} small, {cfg.get('psi_moderate', 0.1)}–"
                        f"{cfg.get('psi_major', 0.25)} moderate, > {cfg.get('psi_major', 0.25)} major."),
                  Paragraph("Feature-level statistical results", st["h3"])]
        rows = [["Feature", "Type", "Test", "Statistic", "Adj. p", "Effect", "PSI", "Status"]]
        for f in drift.get("feature_results", []):
            rows.append([f["feature"], f.get("feature_type"), _short_test(f.get("test")), fmt(f.get("statistic"), 3),
                         fmt_p(f.get("adjusted_p_value")), fmt(f.get("effect_size"), 3),
                         f"{fmt(f.get('psi'), 3)} ({f.get('psi_band') or '—'})", status_text(f.get("status"), st["cell"])])
        story.append(_table(rows, [28 * mm, 21 * mm, 11 * mm, 17 * mm, 16 * mm, 15 * mm, 25 * mm, CONTENT_W - 133 * mm],
                            align_right=(3, 4, 5)))
        story.append(_note("KS = Kolmogorov-Smirnov, chi² = chi-square. Effect = KS statistic or Cramér's V. "
                           "A small p-value alone (common with many rows) is not called drift unless the PSI shows "
                           "a practically relevant shift."))
        vis = drift.get("visualizations") or {}
        scores = (vis.get("feature_scores") or {}).get("features") or []
        if scores:
            th = (vis.get("feature_scores") or {}).get("thresholds") or {}
            story += [Paragraph("Distribution shift per feature (PSI)", st["h3"]),
                      psi_chart(scores, th.get("psi_moderate", 0.1), th.get("psi_major", 0.25))]
        dists = vis.get("distributions") or {}
        order = [f["feature"] for f in sorted(drift.get("feature_results", []),
                                              key=lambda f: (f.get("status") != "Drift Detected", -(f.get("psi") or 0)))]
        shown = [name for name in order if name in dists][:6]
        if shown:
            story.append(Paragraph("Distribution comparisons (most shifted features first)", st["h3"]))
            by_name = {f["feature"]: f for f in drift.get("feature_results", [])}
            cells = [distribution_chart(dists[n], f"{n}  —  {by_name[n].get('status')}, PSI {fmt(by_name[n].get('psi'), 3)}",
                                        CONTENT_W / 2 - 4) for n in shown]
            cells = [c for c in cells if c is not None]
            grid = [cells[i:i + 2] + ([""] if len(cells[i:i + 2]) == 1 else []) for i in range(0, len(cells), 2)]
            story.append(Table(grid, colWidths=[CONTENT_W / 2] * 2, hAlign="LEFT",
                               style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                                                 ("LEFTPADDING", (0, 0), (-1, -1), 0)])))
            if len(order) > len(shown):
                story.append(_note("Charts for the remaining features are included in the JSON report."))
        mv = drift.get("multivariate_check") or {}
        if mv.get("performed"):
            story += [Paragraph("Multivariate check (domain classifier)", st["h3"]),
                      Paragraph(clean(mv.get("explanation", "")), st["body"]),
                      _note(f"AUC {fmt(mv.get('auc'), 3)} ± {fmt(mv.get('auc_std'), 2)}; most informative features: "
                            + ", ".join(f"{t['feature']} ({fmt(t['importance'], 2)})" for t in mv.get("top_features", [])[:5]))]

    # ---- 4 predictions
    story += _section("4. Prediction report")
    if not pred:
        story.append(_not_available(report, "Prediction analysis"))
    else:
        story += [status_text(pred["status"], st["headline"]), Spacer(1, 2),
                  Paragraph(clean(pred.get("explanation", "")), st["body"]), Spacer(1, 4)]
        story += _prediction_summary(pred.get("summary") or {})
        if pred.get("tests"):
            story += [Paragraph("Changes observed (same tests as input drift)", st["h3"]),
                      _table([["Output", "Test", "Statistic", "Adj. p", "PSI", "Status"]] +
                             [[t["feature"], _short_test(t.get("test")), fmt(t.get("statistic"), 3),
                               fmt_p(t.get("adjusted_p_value")), fmt(t.get("psi"), 3), status_text(t.get("status"), st["cell"])]
                              for t in pred["tests"]],
                             [38 * mm, 18 * mm, 22 * mm, 20 * mm, 20 * mm, CONTENT_W - 118 * mm], align_right=(2, 3, 4))]
        if pred.get("anomalies"):
            story += [Paragraph("Anomaly signals", st["h3"])] + _bullets(a["message"] for a in pred["anomalies"])
        charts = [(k, c) for k, c in (pred.get("visualizations") or {}).items() if isinstance(c, dict)]
        cells = [distribution_chart(c, k.replace("_", " "), CONTENT_W / 2 - 4) for k, c in charts[:2]]
        cells = [c for c in cells if c is not None]
        if cells:
            story.append(Paragraph("Prediction distribution", st["h3"]))
            story.append(Table([cells + ([""] if len(cells) == 1 else [])], colWidths=[CONTENT_W / 2] * 2,
                               hAlign="LEFT", style=TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0)])))
        story.append(_note("Prediction changes describe the model's behaviour, not its accuracy. Labels are not used here."))

    # ---- 5 performance
    story += _section("5. Performance report")
    if not perf:
        story.append(_not_available(report, "Performance evaluation"))
    else:
        story += [_kv([("Labels available", perf.get("labels_available")),
                       ("Primary metric", str(perf.get("primary_metric") or "—").upper())]), Spacer(1, 4),
                  status_text(perf.get("status"), st["headline"]), Spacer(1, 2),
                  Paragraph(clean(perf.get("explanation", "")), st["body"])]
        changes = perf.get("changes") or []
        if changes:
            rows = [["Metric", "Reference", "New", "Change", "Relative", "Direction"]]
            for c in changes:
                rows.append([str(c["metric"]).upper() + (" (primary)" if c.get("primary") else ""), fmt(c.get("reference")),
                             fmt(c.get("new")), signed(c.get("change")),
                             pct(c.get("relative_change")) if c.get("direction") != "n/a" else "—",
                             str(c.get("direction")) + (" — flagged" if c.get("flagged") else "")])
            story += [Paragraph("Reference vs new performance", st["h3"]),
                      _table(rows, [36 * mm, 24 * mm, 24 * mm, 24 * mm, 20 * mm, CONTENT_W - 128 * mm],
                             align_right=(1, 2, 3, 4))]
        dt = perf.get("degradation_test") or {}
        if dt.get("ci_low") is not None:
            ref_val = (perf.get("reference_metrics") or {}).get(dt.get("metric"))
            lower_better = dt.get("metric") in ("rmse", "mae")
            threshold = None
            if ref_val is not None and dt.get("tolerance") is not None:
                threshold = abs(ref_val) * dt["tolerance"] * (1 if lower_better else -1)
            story += [Paragraph(f"Degradation test: {int(dt.get('level', 0.95) * 100)}% bootstrap interval of the "
                                f"{str(dt.get('metric')).upper()} change ({fmt(dt.get('iterations'))} resamples)", st["h3"]),
                      KeepTogether([interval_chart(dt["ci_low"], dt["ci_high"], dt["observed_change"], threshold,
                                                   "observed", f"tolerance ({dt.get('tolerance', 0) * 100:.0f}% worse)"),
                                    _note(f"Interval [{signed(dt['ci_low'])}, {signed(dt['ci_high'])}]. "
                                          f"{'Higher' if lower_better else 'Lower'} values mean worse performance. "
                                          "Degradation is confirmed only when the whole interval is on the worse side "
                                          "of zero and the change exceeds the tolerance.")])]
        if perf.get("indicators"):
            story += [Paragraph("Other indicators", st["h3"])] + _bullets(perf["indicators"])

    # ---- 6 recommendation
    story += _section("6. Recommendation report")
    if not rec:
        story.append(_not_available(report, "A recommendation"))
    else:
        story += [status_text(rec["status"], st["headline"]),
                  Paragraph(clean(f"Priority: {rec.get('priority')}. {rec.get('headline', '')}"), st["body"]),
                  Paragraph("Explanation", st["h3"])] + _bullets(rec.get("reasons") or [])
        ev = rec.get("evidence") or []
        if ev:
            story += [Paragraph("Supporting evidence", st["h3"]),
                      _table([["Source", "Signal", "Value", "Interpretation", "Severity"]] +
                             [[e.get("source"), e.get("signal"), fmt(e.get("value"), 3), e.get("interpretation"),
                               e.get("severity")] for e in ev],
                             [22 * mm, 30 * mm, 26 * mm, CONTENT_W - 96 * mm, 18 * mm])]
        if rec.get("next_actions"):
            story += [Paragraph("Recommended actions", st["h3"])] + _bullets(rec["next_actions"])
        if rec.get("rules"):
            story += [Paragraph("Decision rules checked", st["h3"]),
                      _table([["Rule", "Question", "Result", "Detail"]] +
                             [[r.get("id"), r.get("question"), "Yes" if r.get("result") else "No", r.get("detail")]
                              for r in rec["rules"]],
                             [12 * mm, 62 * mm, 13 * mm, CONTENT_W - 87 * mm])]

    # ---- 7 retraining
    story += _section("7. Retraining report")
    story += _retraining(retr)

    # ---- 8 limitations
    story += _section("8. Limitations")
    story += _bullets(report.get("section_8_limitations") or ["None recorded."])
    story += [Spacer(1, 10), _note(f"Report format version {report.get('report_version')}. The JSON version of this "
                                   "report contains the same information plus all chart data.")]

    _NumberedCanvas.footer_text = f"DriftGuard · analysis {short} · {str(report.get('generated_at', ''))[:10]}"
    doc.build(story, canvasmaker=_NumberedCanvas)
    return buf.getvalue()


# ---------------------------------------------------------------- section helpers
def _when(iso: Any) -> str:
    """'2026-12-03T13:04:14+00:00' -> '2026-12-03 13:04 UTC'."""
    text = str(iso or "")
    return f"{text[:10]} {text[11:16]} UTC" if len(text) >= 16 else text or "—"


def _short_test(test: Any) -> str:
    return {"Kolmogorov-Smirnov": "KS", "Chi-square": "chi²"}.get(str(test), str(test or "—"))


def _retraining_sentence(r: dict) -> str:
    if not r.get("performed"):
        return "No candidate model has been trained from this analysis."
    if r.get("status") != "completed":
        return f"Retraining did not complete: {r.get('error') or r.get('status')}."
    cmp_ = r.get("comparison") or {}
    reasons = cmp_.get("reasons") or []
    state = r.get("candidate_status")
    tail = f" Candidate status: {state}." if state else ""
    return (reasons[0] if reasons else f"Candidate trained with {r.get('chosen_algorithm')}.") + tail


def _prediction_summary(summary: dict) -> list:
    st = _styles()
    out: list = []
    for name, s in summary.items():
        if isinstance(s, dict) and "reference" in s and isinstance(s["reference"], dict) and "mean" in s["reference"]:
            rows = [["Statistic", "Reference", "New"]] + [[k, fmt(s["reference"].get(k)), fmt(s["new"].get(k))]
                                                          for k in ("mean", "median", "std", "min", "max")]
            out += [Paragraph(f"Prediction summary ({clean(name.replace('_', ' '))})", st["h3"]),
                    _table(rows, [40 * mm, 40 * mm, 40 * mm], align_right=(1, 2))]
            if s.get("extreme_share_new") is not None:
                out.append(_note(f"{s['extreme_share_new'] * 100:.1f}% of new predictions lie outside the reference "
                                 f"1–99% range (about {s.get('extreme_share_expected', 0.02) * 100:.0f}% expected)."))
    shares = summary.get("class_share")
    if shares:
        out += [Paragraph("Predicted class shares", st["h3"]),
                _table([["Class", "Reference", "New"]] + [[k, f"{v['reference'] * 100:.1f}%", f"{v['new'] * 100:.1f}%"]
                                                          for k, v in shares.items()],
                       [40 * mm, 40 * mm, 40 * mm], align_right=(1, 2))]
    conf = summary.get("confidence")
    if conf:
        out += [Paragraph("Confidence analysis", st["h3"]),
                _kv([("Mean confidence (reference -> new)", f"{fmt(conf.get('mean_reference'), 3)} -> {fmt(conf.get('mean_new'), 3)}"),
                     (f"Share below {conf.get('low_confidence_threshold')}",
                      f"{(conf.get('low_confidence_share_reference') or 0) * 100:.1f}% -> "
                      f"{(conf.get('low_confidence_share_new') or 0) * 100:.1f}%")], key_w=62 * mm)]
    return out


def _retraining(r: dict) -> list:
    st = _styles()
    if not r.get("performed"):
        return [Paragraph("No retraining has been performed for this analysis. If retraining is recommended, a "
                          "candidate can be trained in the Retraining Center; it is compared with the current model "
                          "and never replaces it without approval.", st["body"])]
    out: list = [_kv([("Retraining status", status_text(r.get("status"), st["cell"])),
                      ("Candidate model", r.get("chosen_algorithm")),
                      ("Training data strategy", r.get("data_strategy")),
                      ("Training time", f"{fmt(r.get('training_seconds'))} s" if r.get("training_seconds") is not None else None),
                      ("Candidate version status", r.get("candidate_status"))])]
    if r.get("status") != "completed":
        out.append(Paragraph(clean(f"Retraining failed: {r.get('error') or 'unknown error'}"), st["body"]))
        return out
    data = r.get("training_data") or {}
    rows = data.get("rows") or {}
    if rows:
        out += [Paragraph("Training data", st["h3"]),
                _note(f"Split: {data.get('split_method')}. The test rows were separated first and never used for "
                      "training or model selection."),
                _table([["Part", "Rows"]] + [[k.replace("_", " "), fmt(v)] for k, v in rows.items()],
                       [60 * mm, 30 * mm], align_right=(1,))]
    c = r.get("comparison") or {}
    if c:
        rows = [["Metric", "Existing model", "Candidate", "Improvement", "Relative"]]
        for mc in c.get("metric_changes", []):
            rows.append([str(mc["metric"]).upper() + (" (primary)" if mc.get("primary") else ""), fmt(mc.get("existing")),
                         fmt(mc.get("candidate")), signed(mc.get("improvement")), pct(mc.get("relative_improvement"))])
        out += [Paragraph(f"Evaluation on {fmt(c.get('n_test'))} independent test rows", st["h3"]),
                _table(rows, [38 * mm, 30 * mm, 30 * mm, 30 * mm, CONTENT_W - 128 * mm], align_right=(1, 2, 3, 4))]
        pb = c.get("paired_bootstrap") or {}
        if pb.get("ci_low") is not None:
            out += [Paragraph("Paired bootstrap interval of the improvement", st["h3"]),
                    interval_chart(pb["ci_low"], pb["ci_high"], pb["observed_improvement"], None, "improvement", ""),
                    _note(f"{int(pb.get('level', 0.95) * 100)}% interval [{signed(pb['ci_low'])}, {signed(pb['ci_high'])}] "
                          f"from {fmt(pb.get('iterations'))} resamples; positive = candidate better; candidate better in "
                          f"{(pb.get('share_of_resamples_candidate_better') or 0) * 100:.0f}% of resamples.")]
        bc = c.get("backward_compatibility")
        if bc:
            out.append(_note(f"Backward compatibility ({bc.get('note')}): {str(bc.get('metric')).upper()} existing "
                             f"{fmt(bc.get('existing'))}, candidate {fmt(bc.get('candidate'))} "
                             f"({pct(bc.get('relative_improvement'))} improvement, n = {fmt(bc.get('n'))})."))
        if c.get("criteria"):
            out += [Paragraph("Acceptance criteria", st["h3"]),
                    _table([["", "Criterion", "Result", "Detail"]] +
                           [[k.get("id"), k.get("criterion"), "Passed" if k.get("passed") else "Not passed", k.get("detail")]
                            for k in c["criteria"]],
                           [10 * mm, 80 * mm, 20 * mm, CONTENT_W - 110 * mm])]
        out += [Paragraph("Replacement recommendation", st["h3"]), Paragraph(clean(c.get("decision") or r.get("decision") or "—"),
                                                                              st["headline"])]
        out += _bullets(c.get("reasons") or [])
        if c.get("warnings"):
            out += [Paragraph("Warnings", st["h3"])] + _bullets(c["warnings"])
    out.append(_note(r.get("note") or "Replacement of the active model always requires explicit approval."))
    return out
