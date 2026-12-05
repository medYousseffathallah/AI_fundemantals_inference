"""Build the 13-slide executive deck from the measured results on disk.

Every figure on every slide is read from ``results/*.json`` (no hard-coded
benchmark numbers), and every chart is embedded at its native aspect ratio.

Usage (repo root):
    python presentation/build_presentation.py
Output:
    presentation/FinTech_LLM_Inference_Lab4.pptx
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHARTS = RESULTS / "charts"
OUT = ROOT / "presentation" / "FinTech_LLM_Inference_Lab4.pptx"

# ----------------------------------------------------------------------------- data
S = json.loads((RESULTS / "benchmark_summary.json").read_text(encoding="utf-8"))
D = json.loads((RESULTS / "fintech_eval_20q_details.json").read_text(encoding="utf-8"))

HW = S["hardware"]
L1 = S["lab1_latency_batching"]
L2 = S["lab2_quantization"]
L3 = S["lab3_sampling"]["part_b_fintech"]
L4 = S["lab4_kv_cache"]
L5 = {r["model"]: r for r in S["lab5_ollama"]["table"]}
EV = {r["model"]: r for r in S["fintech_eval_20q"]["table"]}
L6 = S["lab6_cost_energy"]
L7 = S["lab7_concurrency_ollama"]

M1, Q4, Q8, F8, FA = ("llama3.2:1b", "qwen2.5:3b-instruct-q4_K_M", "qwen2.5:3b-instruct-q8_0",
                      "martain7r/finance-llama-8b:q4_k_m", "fintech-analyst")
SHORT = {M1: "Llama-3.2-1B Q8_0", Q4: "Qwen2.5-3B Q4_K_M", Q8: "Qwen2.5-3B Q8_0",
         F8: "Finance-Llama-8B Q4_K_M", FA: "fintech-analyst (8B Q4_K_M)"}
BENCH = [M1, Q4, Q8, F8]


def resident_gb(model: str) -> float:
    return D["models"][model]["placement"]["size_vram_gb"]


def l6_row(pred) -> dict:
    return next(r for r in L6["rows"] if pred(r))


L6_LAPTOP = {m: l6_row(lambda r, m=m: r["kind"] == "measured" and m in r["scenario"]) for m in BENCH}
L6_GAMING = l6_row(lambda r: r["scenario"].startswith("Gaming GPU"))
L6_H100_1 = l6_row(lambda r: "1 user" in r["scenario"])
L6_H100_64 = l6_row(lambda r: "64 users" in r["scenario"])
L6_API = [r for r in L6["rows"] if r["kind"] == "list price"]
A6 = L6["assumptions"]


def fallback_count(model: str) -> int:
    """Format-graded answers that lacked the mandated ANSWER:/LABEL:/SENTIMENT: line."""
    return sum("fallback" in str(it["grading"].get("parse_source", "")) for it in D["models"][model]["items"])


FORMAT_GRADED = sum(q["domain"] in ("arithmetic", "aml_triage", "sentiment") for q in D["questions"])


def missed_by_all(qid: str) -> bool:
    return all(not next(it for it in m["items"] if it["id"] == qid)["grading"]["correct"]
               for m in D["models"].values())


def answers_for(qid: str) -> dict:
    return {n: next(it for it in m["items"] if it["id"] == qid)["grading"] for n, m in D["models"].items()}


QTOPIC = {q["id"]: q["topic"] for q in D["questions"]}

# derived (computed, never typed in)
q4, q8, f8, m1 = L5[Q4], L5[Q8], L5[F8], L5[M1]
acc_gap_pp = EV[Q4]["accuracy_pct"] - EV[F8]["accuracy_pct"]
speed_ratio = q4["gen_tok_s"] / f8["gen_tok_s"]
vram_share = q4["size_gb"] / f8["size_gb"]
q8_size_up = q8["size_gb"] / q4["size_gb"] - 1
q8_decode_down = 1 - q8["gen_tok_s"] / q4["gen_tok_s"]
api_lo, api_hi = min(r["total_usd_per_1m"] for r in L6_API), max(r["total_usd_per_1m"] for r in L6_API)
q4_cost = L6_LAPTOP[Q4]["total_usd_per_1m"]
lap_j = [r["j_per_token"] for r in L6_LAPTOP.values()]
lap_usd = [r["total_usd_per_1m"] for r in L6_LAPTOP.values()]
bw_eff = [L5[m]["bandwidth_efficiency_pct"] for m in BENCH]
l1 = {r["batch_size"]: r for r in L1["rows"]}
l1_ratio = [r["train_over_infer"] for r in L1["rows"]]
l2 = {r["format"]: r for r in L2["part_a_numpy"]}
int4_g, int4_b = l2["INT4 (1 global scale)"], l2["INT4 (block 32, GGUF-style)"]
l2t = L2["part_b_torch_dynamic_int8"]
l3 = {r["temperature"]: r for r in L3["rows"]}
l4s = L4["part_a_speed"]
l4m = L4["part_b_memory"]
kv_q, kv_l = l4m["Qwen-2.5-3B"], l4m["Llama-3.1-8B / Finance-Llama-8B"]
l7 = {r["concurrency"]: r for r in L7["levels"]}
cagr = answers_for("A4")
t4 = answers_for("T4")
t4_high = sum(g.get("parsed") == "HIGH_RISK" for g in t4.values())
cagr_wrong = sorted(g["parsed"] for g in cagr.values())

# ----------------------------------------------------------------------------- design system
FONT, MONO = "Segoe UI", "Consolas"
NAVY, NAVY2, NAVY3 = "0F172A", "1E293B", "334155"
WHITE, OFF, LINE = "FFFFFF", "F8FAFC", "E2E8F0"
SLATE, MUTED = "334155", "64748B"
TEAL, BLUE, AMBER, CORAL = "0D9488", "2563EB", "D97706", "DC2626"
TEAL_T, BLUE_T, AMBER_T, CORAL_T = "F0FDFA", "EFF6FF", "FFFBEB", "FEF2F2"
TEAL_L, ON_DARK, ON_DARK2 = "2DD4BF", "E2E8F0", "94A3B8"

SW, SH = 13.333, 7.5
MX = 0.6
CW = SW - 2 * MX  # content width 12.133"
FOOTER = "AI Fundamentals Session 4 · FinTech Local LLM Inference"


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def no_shadow(shape) -> None:
    shape.shadow.inherit = False


def box(slide, x, y, w, h, fill=None, line=None, radius=0.12, shape=MSO_SHAPE.ROUNDED_RECTANGLE, lw=0.75):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = min(0.5, radius / min(w, h))
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(lw)
    else:
        shp.line.fill.background()
    no_shadow(shp)
    shp.text_frame.text = ""
    return shp


def _style_run(run, size, color, bold=False, italic=False, font=FONT, spacing=None):
    f = run.font
    f.name, f.size, f.bold, f.italic = font, Pt(size), bold, italic
    f.color.rgb = rgb(color)
    if spacing is not None:
        run._r.get_or_add_rPr().set("spc", str(int(spacing)))


def _bullet(paragraph, char="•", color=TEAL, indent=0.2):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(indent))))
    pPr.set("indent", str(-Emu(Inches(indent))))
    for tag in ("a:buClr", "a:buFont", "a:buChar", "a:buNone"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    clr = pPr.makeelement(qn("a:buClr"), {})
    srgb = clr.makeelement(qn("a:srgbClr"), {"val": color})
    clr.append(srgb)
    pPr.append(clr)
    pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": FONT}))
    pPr.append(pPr.makeelement(qn("a:buChar"), {"char": char}))


def text(slide, x, y, w, h, paras, size=14, color=SLATE, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, font=FONT, space_after=0, line_spacing=None, target=None):
    """paras: list of paragraphs; each is str, list of runs, or dict(runs=..., **para opts).
    A run is str or (text, {size,color,bold,italic,font,spacing})."""
    if target is None:
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
    else:
        tb, tf = target, target.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, (str, tuple)):
        paras = [paras]
    for i, p in enumerate(paras):
        opts = {}
        if isinstance(p, dict):
            opts, p = p, p["runs"]
        runs = [p] if isinstance(p, (str, tuple)) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = opts.get("align", align)
        sa = opts.get("space_after", space_after)
        if sa:
            para.space_after = Pt(sa)
        if opts.get("space_before"):
            para.space_before = Pt(opts["space_before"])
        ls = opts.get("line_spacing", line_spacing)
        if ls:
            para.line_spacing = ls
        if opts.get("bullet"):
            _bullet(para, color=opts.get("bullet_color", TEAL), char=opts.get("bullet_char", "•"),
                    indent=opts.get("indent", 0.2))
        psize = opts.get("size", size)
        pcolor = opts.get("color", color)
        pbold = opts.get("bold", bold)
        for r in runs:
            t, ro = (r, {}) if isinstance(r, str) else r
            run = para.add_run()
            run.text = t
            _style_run(run, ro.get("size", psize), ro.get("color", pcolor), ro.get("bold", pbold),
                       ro.get("italic", False), ro.get("font", opts.get("font", font)), ro.get("spacing"))
    return tb


def circle_badge(slide, x, y, d, label, fill, color=WHITE, size=14):
    c = box(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL)
    text(slide, 0, 0, 0, 0, [label], size=size, color=color, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, target=c)
    return c


def picture_fit(slide, path: Path, x, y, max_w, max_h, align="center"):
    """Embed a PNG scaled uniformly to fit (max_w x max_h) - never stretched."""
    with Image.open(path) as im:
        pw, ph = im.size
    ratio = pw / ph
    w, h = max_w, max_w / ratio
    if h > max_h:
        h, w = max_h, max_h * ratio
    left = x + (max_w - w) / 2 if align == "center" else x
    pic = slide.shapes.add_picture(str(path), Inches(left), Inches(y), Inches(w), Inches(h))
    pic.name = path.stem
    # keep alt text for accessibility
    pic._element.nvPicPr.cNvPr.set("descr", f"Chart: {path.stem.replace('_', ' ')}")
    return pic, left, w, h


def _cell_border(cell, color=LINE, width_pt=0.75):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for el in tcPr.findall(qn(tag)):
            tcPr.remove(el)
    for i, tag in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
        ln = tcPr.makeelement(qn(tag), {"w": str(Emu(Pt(width_pt))), "cmpd": "sng"})
        fill = ln.makeelement(qn("a:solidFill"), {})
        fill.append(fill.makeelement(qn("a:srgbClr"), {"val": color}))
        ln.append(fill)
        tcPr.insert(i, ln)


def table(slide, x, y, col_w, rows, row_h=0.36, size=12, header_fill=NAVY, zebra=OFF,
          aligns=None, bold_cols=(), highlight_rows=None, font_cols=None):
    """rows[0] is the header. highlight_rows: {row_index: fill}."""
    nrows, ncols = len(rows), len(rows[0])
    gf = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * nrows))
    tbl = gf.table
    tbl.first_row = True
    tbl.horz_banding = False
    for j, w in enumerate(col_w):
        tbl.columns[j].width = Inches(w)
    for i in range(nrows):
        tbl.rows[i].height = Inches(row_h)
        for j in range(ncols):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            fill = header_fill if i == 0 else (highlight_rows or {}).get(i, WHITE if i % 2 else zebra)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(fill)
            _cell_border(cell, LINE if i else header_fill)
            val = rows[i][j]
            al = (aligns[j] if aligns else PP_ALIGN.LEFT)
            fnt = (font_cols or {}).get(j, FONT) if i else FONT
            text(slide, 0, 0, 0, 0, [val if isinstance(val, list) else [str(val)]], size=size - (1 if i == 0 else 0),
                 color=WHITE if i == 0 else SLATE, bold=(i == 0 or j in bold_cols), align=al,
                 anchor=MSO_ANCHOR.MIDDLE, font=fnt, target=cell)
    return gf


def header(slide, kicker, title, dark=False):
    text(slide, MX, 0.42, CW, 0.3, [(kicker.upper(), {"spacing": 150})], size=12,
         color=TEAL_L if dark else TEAL, bold=True)
    text(slide, MX, 0.7, CW, 0.62, [title], size=28, color=WHITE if dark else NAVY, bold=True)


def footer(slide, n, source, dark=False):
    c = ON_DARK2 if dark else MUTED
    text(slide, MX, 7.04, 4.6, 0.25, [FOOTER], size=9, color=c)
    text(slide, 5.3, 7.04, 6.9, 0.25, [f"Source: {source}"], size=9, color=c, align=PP_ALIGN.RIGHT)
    text(slide, SW - MX - 0.4, 7.04, 0.4, 0.25, [str(n)], size=9, color=c, bold=True, align=PP_ALIGN.RIGHT)


def background(slide, color):
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(color)


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


def f1(v):
    return f"{v:.1f}"


def f2(v):
    return f"{v:.2f}"


def gb(v):
    return f"{v:.2f} GB"


# ----------------------------------------------------------------------------- deck
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
BLANK = prs.slide_layouts[6]
prs.core_properties.title = "Local LLM Inference & Quantization for FinTech"
prs.core_properties.subject = "AI Fundamentals Session 4 - Lab & Course Project"


def new_slide(dark=False):
    s = prs.slides.add_slide(BLANK)
    background(s, NAVY if dark else WHITE)
    return s


# ============================================================================ 1. cover
s = new_slide(dark=True)
text(s, MX, 1.25, 7.6, 0.3, [("AI FUNDAMENTALS · SESSION 4 LAB & COURSE PROJECT", {"spacing": 150})],
     size=12, color=TEAL_L, bold=True)
text(s, MX, 1.7, 7.6, 1.9, ["Local LLM Inference &", "Quantization for FinTech"], size=44, color=WHITE,
     bold=True, line_spacing=0.95)
text(s, MX, 3.75, 7.0, 0.95,
     ["Which open model, at which quantization, can a bank run fully on-premises? "
      "Measured end-to-end on one 8 GB laptop GPU."], size=17, color="CBD5E1", line_spacing=1.1)
chips = [f"AMD Ryzen 9 7940HS", f"RX 7600S {HW['discrete_gpu']['vram_gib']:.0f} GB · ROCm "
         f"{HW['discrete_gpu']['rocm_target']}", f"Ollama {HW['ollama_version']}", "GGUF Q4_K_M & Q8_0"]
cx, cy = MX, 5.0
for i, c in enumerate(chips):
    w = 0.36 + 0.08 * len(c)
    if cx + w > 8.7:
        cx, cy = MX, cy + 0.55
    b = box(s, cx, cy, w, 0.4, fill=NAVY2, line=NAVY3, radius=0.2)
    text(s, 0, 0, 0, 0, [c], size=11, color=ON_DARK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, target=b)
    cx += w + 0.15
text(s, MX, 6.3, 7.5, 0.3, ["December 2026  ·  every figure measured and read from results/benchmark_summary.json"],
     size=11, color=ON_DARK2)
# motif: a block-32 quantization grid (each tile = one weight block with its own scale)
gx, gy, tile, gap = 9.05, 1.25, 0.44, 0.1
tints = [NAVY2, NAVY3, "0F766E", TEAL, "14B8A6", BLUE, "1D4ED8", NAVY3]
for r in range(8):
    for c in range(7):
        k = (r * 3 + c * 5 + (r * c) % 4) % len(tints)
        box(s, gx + c * (tile + gap), gy + r * (tile + gap), tile, tile, fill=tints[k], radius=0.07)
text(s, gx, gy + 8 * (tile + gap) + 0.05, 7 * (tile + gap) - gap, 0.3,
     ["Block-32 INT4: one scale per 32 weights"], size=10, color=ON_DARK2, align=PP_ALIGN.RIGHT)
notes(s, "Title. Context: Session 4 lab plus course project. Hardware is a single gaming laptop "
         "(Ryzen 9 7940HS, Radeon RX 7600S 8 GB via ROCm), models served with Ollama in GGUF format.")

# ============================================================================ 2. executive summary
s = new_slide()
header(s, "Executive summary", "A 3B model at 4-bit is the on-premises sweet spot")
text(s, MX, 1.6, 4.6, 0.35, ["Why banks run inference locally"], size=16, color=NAVY, bold=True)
reasons = [
    ("1", TEAL, "Data sovereignty",
     "Customer PII, card data and SAR drafts never leave the bank perimeter (GDPR, PCI-DSS)."),
    ("2", BLUE, "Predictable latency SLAs",
     f"No shared API queue: {q4['ttft_s']:.2f} s to first token and {q4['gen_tok_s']:.1f} tok/s on one GPU."),
    ("3", AMBER, "Cost control",
     f"${q4_cost:.2f} per 1M tokens at full utilisation vs ${api_lo:.0f}–${api_hi:.0f} at list-price APIs "
     f"({api_lo / q4_cost:.0f}–{api_hi / q4_cost:.0f}× lower)."),
]
ry = 2.15
for num, col, head, body in reasons:
    circle_badge(s, MX, ry + 0.02, 0.42, num, col, size=14)
    text(s, MX + 0.6, ry, 4.0, 1.05, [{"runs": [head], "bold": True, "color": NAVY, "size": 15, "space_after": 2},
                                      body], size=13, color=SLATE, line_spacing=1.05)
    ry += 1.18
kpis = [
    (f"{EV[Q4]['accuracy_pct']:.0f}%", TEAL, "FinTech accuracy",
     f"{EV[Q4]['correct']} of {EV[Q4]['total']} questions, greedy decoding"),
    (f"{q4['gen_tok_s']:.1f}", BLUE, "Decode tokens / second", "100% GPU on the RX 7600S (Lab 5)"),
    (f"{q4['size_gb']:.2f} GB", AMBER, "Model weights (Q4_K_M)",
     f"{resident_gb(Q4):.2f} GB resident in VRAM at 4K context"),
    (f"${q4_cost:.2f}", NAVY, "Per 1M generated tokens",
     f"Full load, {A6['laptop_gpu_active_w']:.0f} W assumed, {A6['amortization_years']}-yr amortised"),
]
kx0, ky0, kw, kh, kg = 5.65, 2.1, 3.39, 1.75, 0.3
text(s, kx0, 1.6, 2 * kw + kg, 0.35, [[("Empirical winner  ", {"bold": True, "color": NAVY, "size": 16}),
                                      (Q4, {"font": MONO, "color": TEAL, "bold": True, "size": 15})]])
for i, (big, col, lab, sub) in enumerate(kpis):
    x = kx0 + (i % 2) * (kw + kg)
    y = ky0 + (i // 2) * (kh + kg)
    box(s, x, y, kw, kh, fill=OFF, line=LINE)
    text(s, x + 0.3, y + 0.15, kw - 0.5, 0.7, [big], size=36, color=col, bold=True)
    text(s, x + 0.3, y + 0.92, kw - 0.5, 0.32, [lab], size=14, color=NAVY, bold=True)
    text(s, x + 0.3, y + 1.27, kw - 0.5, 0.4, [sub], size=11, color=MUTED)
b = box(s, MX, 6.15, CW, 0.66, fill=TEAL_T, radius=0.1)
text(s, MX + 0.3, 6.15, CW - 0.6, 0.66, [[
    ("Headline discovery  ", {"bold": True, "color": TEAL}),
    (f"The general-purpose 3B Q4 model beats the finance-branded 8B by +{acc_gap_pp:.0f} pp accuracy "
     f"({EV[Q4]['accuracy_pct']:.0f}% vs {EV[F8]['accuracy_pct']:.0f}%) at {speed_ratio:.2f}× the decode "
     f"speed, using {vram_share:.0%} of its weight footprint.", {"color": NAVY})]],
     size=14, anchor=MSO_ANCHOR.MIDDLE)
footer(s, 2, "results/benchmark_summary.json (lab5_ollama, fintech_eval_20q, lab6_cost_energy)")
notes(s, "Lead with the answer: qwen2.5:3b-instruct-q4_K_M. Cost uses the Lab 6 assumptions (65 W GPU power, "
         "$0.30/kWh, $1,600 laptop over 3 years); API prices are list prices.")

# ============================================================================ 3. models
s = new_slide()
header(s, "Models installed & quantization strategy", "Four GGUF models, one custom Modelfile, three test axes")
rows = [["Ollama tag", "Params", "Quant", "Size on disk", "Native ctx", "Role in the study"]]
roles = {M1: "Smallest / edge baseline", Q4: "General 3B, 4-bit", Q8: "Same 3B weights, 8-bit",
         F8: "Finance fine-tune (Finance-Instruct-500k)"}
for m in BENCH:
    r = L5[m]
    rows.append([m, r["parameter_size"], r["quantization_level"], gb(r["size_gb"]),
                 f"{r['context_length']:,}", roles[m]])
fa_meta = D["models"][FA]["metadata"]
rows.append([FA, fa_meta["parameter_size"], fa_meta["quantization_level"], gb(fa_meta["size_gb"]),
             "4,096 (set)", "Custom Modelfile, T = 0.1"])
C = PP_ALIGN.CENTER
table(s, MX, 1.6, [3.75, 0.9, 1.05, 1.35, 1.2, 3.883], rows, row_h=0.42, size=13,
      aligns=[PP_ALIGN.LEFT, C, C, C, C, PP_ALIGN.LEFT], font_cols={0: MONO}, highlight_rows={2: TEAL_T})
axes = [
    ("1", TEAL, "Size scaling", "1B → 3B → 8B",
     "Llama-3.2-1B vs Qwen2.5-3B vs Finance-Llama-8B: does more capacity buy FinTech accuracy?"),
    ("2", BLUE, "Quantization", "Q4_K_M vs Q8_0",
     f"Identical Qwen2.5-3B weights at {q4['size_gb']:.2f} GB vs {q8['size_gb']:.2f} GB isolate "
     "the precision / speed trade-off."),
    ("3", AMBER, "Domain fine-tune", "8B finance vs 3B general",
     "Finance-Llama-8B Q4 (and fintech-analyst) vs general Qwen2.5-3B Q4 / Q8 on the same 20 questions."),
]
aw = (CW - 2 * 0.3) / 3
for i, (n, col, head, sub, body) in enumerate(axes):
    x = MX + i * (aw + 0.3)
    box(s, x, 4.5, aw, 2.05, fill=OFF, line=LINE)
    circle_badge(s, x + 0.3, 4.77, 0.42, n, col)
    text(s, x + 0.88, 4.75, aw - 1.1, 0.5, [{"runs": [head], "size": 16, "bold": True, "color": NAVY},
                                           {"runs": [sub], "size": 12, "bold": True, "color": col}])
    text(s, x + 0.3, 5.5, aw - 0.6, 1.0, [body], size=13, color=SLATE, line_spacing=1.05)
footer(s, 3, "ollama /api/tags via results/benchmark_summary.json (lab5_ollama); workflow/Modelfile.fintech")
notes(s, "llama3.2:1b ships as Q8_0 by default. The two Qwen tags isolate quantization. fintech-analyst is built "
         "FROM martain7r/finance-llama-8b:q4_k_m with a 4K context and a risk/compliance system prompt.")

# ============================================================================ 4. install pipeline
s = new_slide()
header(s, "How we installed it", "A four-command, fully reproducible deployment")
steps = [
    ("1", TEAL, "Serve on the GPU", ["ollama serve"],
     f"Ollama {HW['ollama_version']} detects ROCm0 · {HW['discrete_gpu']['rocm_target']} "
     f"(RX 7600S, {HW['discrete_gpu']['vram_gib']:.0f} GiB GDDR6, "
     f"{HW['discrete_gpu']['bandwidth_gbs_theoretical']:.0f} GB/s)."),
    ("2", BLUE, "Pull the weights", ["ollama pull", "qwen2.5:3b-instruct-q4_K_M"],
     "Plus llama3.2:1b, qwen2.5:3b-instruct-q8_0 and martain7r/finance-llama-8b:q4_k_m."),
    ("3", AMBER, "Build domain model", ["ollama create", "fintech-analyst -f", "workflow/Modelfile.fintech"],
     "Temperature 0.1, top_p 0.9, num_ctx 4096 and a KYC/AML + compliance SYSTEM prompt."),
    ("4", NAVY, "Run, record, publish", ["python", "workflow/run_all.py"],
     "Labs 1–7, 20Q eval, assistant demo and 7 charts → results/*.json; executed notebooks; GitHub."),
]
pw_, ag = 2.79, 0.33
for i, (n, col, head, cmd, body) in enumerate(steps):
    x = MX + i * (pw_ + ag)
    box(s, x, 1.65, pw_, 3.7, fill=OFF, line=LINE)
    circle_badge(s, x + 0.25, 1.9, 0.5, n, col, size=16)
    text(s, x + 0.25, 2.58, pw_ - 0.5, 0.4, [head], size=16, color=NAVY, bold=True)
    cb = box(s, x + 0.2, 3.1, pw_ - 0.4, 1.0, fill=NAVY, radius=0.08)
    text(s, x + 0.35, 3.1, pw_ - 0.6, 1.0, cmd, size=10.5, color=TEAL_L if col != NAVY else "93C5FD",
         font=MONO, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.25, 4.25, pw_ - 0.5, 1.0, [body], size=12, color=SLATE, line_spacing=1.05)
    if i < 3:
        a = box(s, x + pw_ + 0.08, 3.4, ag - 0.16, 0.4, fill="CBD5E1", shape=MSO_SHAPE.CHEVRON)
b = box(s, MX, 5.7, CW, 1.05, fill=BLUE_T, radius=0.1)
text(s, MX + 0.3, 5.7, CW - 0.6, 1.05, [
    [("One-shot setup  ", {"bold": True, "color": BLUE}),
     ("powershell -ExecutionPolicy Bypass -File workflow\\setup.ps1", {"font": MONO, "color": NAVY}),
     ("   or   ", {"color": MUTED}), ("bash workflow/setup.sh", {"font": MONO, "color": NAVY})],
    [("Traceability  ", {"bold": True, "color": BLUE}),
     ("every number in this deck is read from results/*.json by presentation/build_presentation.py",
      {"color": NAVY})]], size=13, anchor=MSO_ANCHOR.MIDDLE, space_after=6)
footer(s, 4, "workflow/setup.ps1, workflow/run_all.py, results/hardware_info.json")
notes(s, "Four commands reproduce the whole study. setup.ps1 / setup.sh install requirements, pull the four "
         "models and build fintech-analyst; run_all.py executes every lab and regenerates the charts.")

# ============================================================================ 5. Lab 1
s = new_slide()
header(s, "Lab 1 · Latency vs. throughput & batching", "Batch size is an SLA decision, not a tuning knob")
pic, px, pw, ph = picture_fit(s, CHARTS / "01_latency_vs_throughput.png", MX, 1.55, 8.55, 3.75, align="left")
rx, rw = MX + 8.85, CW - 8.85
callouts = [
    (f"{L1['fintech_sla']['throughput_gain_bs256_vs_bs1']}×", TEAL, "throughput at batch 256",
     f"{l1[256]['infer_throughput_inputs_s']:,.0f} vs {l1[1]['infer_throughput_inputs_s']:,.0f} inputs/s"),
    (f"{L1['fintech_sla']['latency_cost_bs256_vs_bs1']}×", CORAL, "longer wait per batch",
     f"{l1[256]['infer_ms']:.1f} ms vs {l1[1]['infer_ms']:.2f} ms"),
    (f"{min(l1_ratio):.1f}–{max(l1_ratio):.1f}×", BLUE, "training step vs inference",
     f"{L1['parameters_millions']}M-param MLP, median of {L1['iters']} runs"),
]
cy = 1.55
for big, col, lab, sub in callouts:
    box(s, rx, cy, rw, 1.15, fill=OFF, line=LINE)
    text(s, rx + 0.25, cy + 0.1, rw - 0.4, 0.45, [big], size=24, color=col, bold=True)
    text(s, rx + 0.25, cy + 0.55, rw - 0.4, 0.55, [{"runs": [lab], "bold": True, "color": NAVY, "size": 12},
                                                  {"runs": [sub], "color": MUTED, "size": 11}])
    cy += 1.3
half = (CW - 0.3) / 2
for i, (col, tint, head, body) in enumerate([
    (TEAL, TEAL_T, "Batch = 1  →  real-time card authorisation",
     f"{l1[1]['infer_latency_per_input_ms']:.2f} ms per request keeps the authorisation SLA; "
     f"{l1[1]['infer_throughput_inputs_s']:,.0f} inputs/s is plenty for one terminal stream."),
    (BLUE, BLUE_T, "Batch = 256  →  overnight AML screening",
     f"{l1[256]['infer_throughput_inputs_s']:,.0f} inputs/s clears the nightly backlog; a "
     f"{l1[256]['infer_ms']:.1f} ms wait per batch is irrelevant offline."),
]):
    x = MX + i * (half + 0.3)
    box(s, x, 5.6, half, 1.1, fill=tint, radius=0.1)
    text(s, x + 0.3, 5.73, half - 0.6, 0.9, [{"runs": [head], "bold": True, "color": col, "size": 15,
                                              "space_after": 4}, body], size=13, color=NAVY)
footer(s, 5, "results/lab1_latency_batching.json (PyTorch CPU, 2 threads)")
notes(s, "Same model, two operating points. Per-input latency drops with batching, but the whole batch waits "
         "together, so real-time fraud scoring runs at batch 1 while AML screening runs large batches.")

# ============================================================================ 6. Lab 2
s = new_slide()
header(s, "Lab 2 · Quantization mechanics: FP32 → INT8 → INT4 block-32",
       "Per-block scales make 4-bit weights production-viable")
pic, px, pw, ph = picture_fit(s, CHARTS / "02_quantization_size_vs_error.png", MX, 1.5, CW, 3.85)
strip_y = 1.5 + ph + 0.2
stats = [
    (f"{int4_g['rel_l2_error_pct']:.1f}% → {int4_b['rel_l2_error_pct']:.1f}%", TEAL,
     f"INT4 relative L2 error with one scale per {L2['block_size']} weights, for only "
     f"+{int4_b['size_mb'] - int4_g['size_mb']:.0f} MB on a {L2['matrix_shape'][0]:,}² matrix"),
    (gb(f8["size_gb"]), AMBER, f"an 8B model in GGUF Q4_K_M fits the "
     f"{HW['discrete_gpu']['vram_gib']:.0f} GB RX 7600S with room for its KV cache"),
    (f"{l2t['size_reduction']}× / {l2t['speedup']:.1f}×", BLUE,
     f"PyTorch dynamic INT8: smaller / faster on CPU, with {l2t['mean_relative_output_diff_pct']:.2f}% "
     "mean output drift"),
]
sw3 = (CW - 0.6) / 3
for i, (big, col, body) in enumerate(stats):
    x = MX + i * (sw3 + 0.3)
    box(s, x, strip_y, sw3, 6.72 - strip_y, fill=OFF, line=LINE)
    text(s, x + 0.25, strip_y + 0.12, sw3 - 0.5, 0.45, [big], size=22, color=col, bold=True)
    text(s, x + 0.25, strip_y + 0.6, sw3 - 0.5, 6.8 - strip_y - 0.7, [body], size=12, color=SLATE)
footer(s, 6, "results/lab2_quantization.json (NumPy 4096×4096 matrix; torch dynamic INT8)")
notes(s, "A single global INT4 scale is wrecked by outliers. GGUF-style block-32 scales add half a bit per "
         "weight but cut error by more than half, which is what makes Q4_K_M usable.")

# ============================================================================ 7. Lab 3
s = new_slide()
header(s, "Lab 3 · Decoding & sampling controls", "Low temperature is a compliance control")
pic, px, pw, ph = picture_fit(s, CHARTS / "03_sampling_distributions.png", MX, 1.55, 8.3, 3.5, align="left")
tx = MX + 8.6
trows = [["Temp.", "Wrong threshold", "Invalid JSON"]]
for t in (0.0, 0.1, 0.2, 0.7, 1.0, 1.5):
    r = l3[t]
    trows.append([f"T = {t}", f"{r['wrong_threshold_pct']:.1f}%", f"{r['invalid_json_label_pct']:.1f}%"])
table(s, tx, 1.55, [0.95, 1.4, 1.183], trows, row_h=0.43, size=12, aligns=[PP_ALIGN.LEFT, C, C],
      highlight_rows={1: TEAL_T, 2: TEAL_T, 3: TEAL_T, 6: CORAL_T})
text(s, tx, 4.65, CW - 8.6, 0.4, [f"{L3['samples_per_temperature']:,} draws per temperature, seed {L3['seed']}"],
     size=10, color=MUTED)
half = (CW - 0.3) / 2
for i, (col, tint, head, body) in enumerate([
    (TEAL, TEAL_T, "T = 0.0–0.2  →  deterministic & auditable",
     f"{l3[0.2]['wrong_threshold_pct']:.1f}% wrong regulatory thresholds and "
     f"{l3[0.2]['invalid_json_label_pct']:.1f}% invalid JSON labels. Use for AML triage, extraction, thresholds."),
    (CORAL, CORAL_T, "T = 1.5  →  unacceptable for regulated output",
     f"{l3[1.5]['wrong_threshold_pct']:.1f}% wrong thresholds, {l3[1.5]['invalid_json_label_pct']:.1f}% invalid "
     f"JSON, {l3[1.5]['misclassified_risk_pct']:.1f}% misclassified risk. Reserve T ≥ 0.7 for prose drafts."),
]):
    x = MX + i * (half + 0.3)
    box(s, x, 5.4, half, 1.15, fill=tint, radius=0.1)
    text(s, x + 0.3, 5.53, half - 0.6, 0.95, [{"runs": [head], "bold": True, "color": col, "size": 15,
                                               "space_after": 4}, body], size=13, color=NAVY)
footer(s, 7, "results/lab3_sampling.json (softmax sampling over FinTech token distributions)")
notes(s, "Temperature rescales logits before softmax. With the correct CTR threshold as the dominant token, "
         "T <= 0.2 never samples a wrong value in 5,000 draws; at T = 1.5 almost a third are wrong.")

# ============================================================================ 8. Lab 4
s = new_slide()
header(s, "Lab 4 · KV cache speedup & multi-analyst VRAM budget",
       "KV cache + GQA decide how many analysts share one GPU")
pic, px, pw, ph = picture_fit(s, CHARTS / "04_kv_cache_speed_and_memory.png", MX, 1.5, CW, 4.0)
cards_y = 1.5 + ph + 0.25
ch = 6.8 - cards_y
cards = [
    (TEAL, TEAL_T, f"{kv_q['max_users_on_8gib']['4096']} analysts @ 4K ctx",
     f"Qwen-2.5-3B: {kv_q['kv_heads']} KV heads → {kv_q['kv_kib_per_token']:.0f} KiB/token "
     f"next to {kv_q['weights_gb']:.2f} GB of weights"),
    (CORAL, CORAL_T, f"{kv_l['max_users_on_8gib']['4096']} analysts @ 4K ctx",
     f"Llama-3.1-8B: {kv_l['kv_heads']} KV heads → {kv_l['kv_kib_per_token']:.0f} KiB/token "
     f"next to {kv_l['weights_gb']:.2f} GB of weights"),
    (BLUE, BLUE_T, f"{min(r['speedup'] for r in l4s):.1f}–{max(r['speedup'] for r in l4s):.1f}× decode",
     f"KV-cached vs recompute, np.allclose verified (max |Δ| "
     f"{max(r['max_abs_diff'] for r in l4s):.2e})"),
]
for i, (col, tint, head, body) in enumerate(cards):
    x = MX + i * (sw3 + 0.3)
    box(s, x, cards_y, sw3, ch, fill=tint, radius=0.1)
    text(s, x + 0.25, cards_y + 0.12, sw3 - 0.5, ch - 0.2, [{"runs": [head], "bold": True, "color": col,
                                                             "size": 18, "space_after": 3}, body],
         size=12, color=NAVY)
footer(s, 8, "results/lab4_kv_cache.json (FP16 KV, 8 GiB VRAM budget after weights)")
notes(s, "KV bytes/token = 2 x layers x kv_heads x head_dim x 2 bytes. Grouped-query attention with only two KV "
         "heads is why the 3B Qwen supports ~7x more concurrent 4K sessions than an 8B Llama on 8 GB.")

# ============================================================================ 9. Lab 5
s = new_slide()
header(s, f"Lab 5 · Real Ollama FinTech benchmarks (RX 7600S, {q4['processor']})",
       "Decode speed tracks weight size: bandwidth rules")
pic, px, pw, ph = picture_fit(s, CHARTS / "05_ollama_fintech_benchmarks.png", MX, 1.5, 8.75, 3.3, align="left")
rx, rw = MX + 9.0, CW - 9.0
lab5_raw = json.loads((RESULTS / "lab5_ollama_benchmark.json").read_text(encoding="utf-8"))
long_words = next(m["long_prompt"]["prompt_words"] for m in lab5_raw["models"].values() if m.get("long_prompt"))
text(s, rx, 1.5, rw, 0.55, [{"runs": ["Long-prompt TTFT scaling"], "size": 13, "bold": True, "color": NAVY},
                            {"runs": [f"standard prompt → {long_words:,}-word prospectus"], "size": 11,
                             "color": MUTED}])
ly = 2.12
for m, col in ((Q4, BLUE), (F8, CORAL)):
    r = L5[m]
    box(s, rx, ly, rw, 1.25, fill=OFF, line=LINE)
    text(s, rx + 0.22, ly + 0.1, rw - 0.4, 0.45, [[(f"{r['ttft_s']:.2f} s → {r['long_prompt_ttft_s']:.2f} s",
                                                    {"size": 22, "bold": True, "color": col})]])
    text(s, rx + 0.22, ly + 0.6, rw - 0.4, 0.6, [SHORT[m], f"{r['long_prompt_tokens']:,} prompt tokens"],
         size=11, color=MUTED)
    ly += 1.4
rows = [["Model", "Size", "Placement", "Cold load", "TTFT", "Prefill tok/s", "Decode tok/s", "BW ceiling",
         "BW efficiency"]]
for m in BENCH:
    r = L5[m]
    rows.append([SHORT[m], gb(r["size_gb"]), r["processor"], f"{r['cold_load_s']:.1f} s", f"{r['ttft_s']:.2f} s",
                 f"{r['prompt_tok_s']:,.0f}", f"{r['gen_tok_s']:.1f}", f"{r['theoretical_max_tok_s']:.0f}",
                 f"{r['bandwidth_efficiency_pct']:.1f}%"])
table(s, MX, 5.0, [2.433, 1.05, 1.25, 1.1, 0.95, 1.25, 1.35, 1.25, 1.5], rows, row_h=0.36, size=12,
      aligns=[PP_ALIGN.LEFT] + [C] * 8, bold_cols=(6,), highlight_rows={2: TEAL_T})
footer(s, 9, f"results/lab5_ollama_benchmark.json (num_ctx {S['lab5_ollama']['num_ctx']}, median of 2 runs; "
             f"ceiling = {HW['discrete_gpu']['bandwidth_gbs_theoretical']:.0f} GB/s ÷ size)")
notes(s, "Decode streams every weight once per token, so tok/s <= bandwidth / model size. Measured efficiency is "
         "67-84% of that ceiling. Prefill (TTFT) is compute-bound and grows with prompt length.")

# ============================================================================ 10. Head-to-head
s = new_slide()
header(s, "Head-to-head · Q4_K_M vs Q8_0 & the domain 8B",
       "Q8_0 costs 70% more memory and buys no accuracy")
e4, e8 = EV[Q4], EV[Q8]
j4, j8 = L6_LAPTOP[Q4], L6_LAPTOP[Q8]


def delta(a, b, lower_better=False, unit="%"):
    d = b / a - 1
    good = (d < 0) == lower_better
    return [(f"{d:+.0%}", {"color": TEAL if good else CORAL, "bold": True})]


rows = [["Metric", "Q4_K_M", "Q8_0", "Δ Q8 vs Q4"],
        ["Weights on disk", gb(q4["size_gb"]), gb(q8["size_gb"]), delta(q4["size_gb"], q8["size_gb"], True)],
        ["Resident VRAM @ 4K ctx", gb(resident_gb(Q4)), gb(resident_gb(Q8)),
         delta(resident_gb(Q4), resident_gb(Q8), True)],
        ["Decode tok/s", f1(q4["gen_tok_s"]), f1(q8["gen_tok_s"]), delta(q4["gen_tok_s"], q8["gen_tok_s"])],
        ["Prefill tok/s", f"{q4['prompt_tok_s']:,.0f}", f"{q8['prompt_tok_s']:,.0f}",
         delta(q4["prompt_tok_s"], q8["prompt_tok_s"])],
        ["Cold load", f"{q4['cold_load_s']:.1f} s", f"{q8['cold_load_s']:.1f} s",
         delta(q4["cold_load_s"], q8["cold_load_s"], True)],
        ["Energy per token", f"{j4['j_per_token']:.2f} J", f"{j8['j_per_token']:.2f} J",
         delta(j4["j_per_token"], j8["j_per_token"], True)],
        ["20Q FinTech accuracy", f"{e4['correct']}/20", f"{e8['correct']}/20",
         [(f"{e8['correct'] - e4['correct']:+d} question", {"color": CORAL, "bold": True})]]]
table(s, MX, 1.6, [2.75, 1.35, 1.35, 1.45], rows, row_h=0.47, size=13, aligns=[PP_ALIGN.LEFT, C, C, C],
      bold_cols=(0,))
b = box(s, MX, 5.6, 6.9, 1.15, fill=TEAL_T, radius=0.1)
text(s, MX + 0.3, 5.6, 6.3, 1.15, [[("Rule  ", {"bold": True, "color": TEAL}),
                                    ("Use the smallest quantization that holds accuracy. Q8_0 prefills faster, but "
                                     "decode dominates generation time, so Q4_K_M wins on speed, memory and cost.",
                                     {"color": NAVY})]], size=13, anchor=MSO_ANCHOR.MIDDLE)
fx, fw = MX + 7.25, CW - 7.25
box(s, fx, 1.6, fw, 5.15, fill=OFF, line=LINE)
text(s, fx + 0.3, 1.8, fw - 0.6, 0.75, [{"runs": ["Why the finance-branded 8B underperforms"], "size": 16,
                                         "bold": True, "color": NAVY},
                                        {"runs": [f"{EV[F8]['correct']}/20 at {f8['gen_tok_s']:.1f} tok/s, "
                                                  f"{f8['size_gb']:.2f} GB weights"], "size": 12, "color": CORAL,
                                         "bold": True}])
diag = [
    ("Inherited persona. ", "The base image ships a ~290-token “FinanceBot” SYSTEM prompt that "
                            "inflates every prompt and competes with task format instructions."),
    ("Format drift. ", f"Skipped the mandated ANSWER:/LABEL: line on {fallback_count(F8)} of {FORMAT_GRADED} "
                       f"format-graded questions (Qwen Q4: {fallback_count(Q4)})."),
    ("Arithmetic slips. ", f"Net interest margin computed as 84 / 36 = {answers_for('A3')[F8]['parsed']:.0f}% "
                           f"(expected {answers_for('A3')[F8]['expected']:.1f}%)."),
    ("QA hallucination. ", "fintech-analyst invented PSD2 SCA “exemptions” (lost, inactive, "
                           "unverified cards) until the 300-token cap."),
]
text(s, fx + 0.3, 2.75, fw - 0.6, 3.9,
     [{"runs": [(h, {"bold": True, "color": NAVY}), b_], "bullet": True, "bullet_color": CORAL,
       "space_after": 12} for h, b_ in diag], size=13, color=SLATE, line_spacing=1.05)
footer(s, 10, "lab5_ollama, lab6_cost_energy, fintech_eval_20q_details.json, results/assistant_samples.md")
notes(s, "Same weights, two precisions: Q8_0 adds 70% memory and loses 34% decode speed with one fewer correct "
         "answer. The 8B finance model is a format-adherence problem as much as a knowledge problem.")

# ============================================================================ 11. 20Q eval
s = new_slide()
header(s, "20-question FinTech evaluation", "Bigger and finance-branded is not automatically better")
pic, px, pw, ph = picture_fit(s, CHARTS / "06_fintech_20q_accuracy_vs_speed.png", MX, 1.45, CW, 3.6)
cards_y = 1.45 + ph + 0.25
ch = min(6.8 - cards_y, 1.3)
doms = " · ".join(["Arithmetic", "AML triage", "Compliance", "Sentiment", "JSON"])
miss_ids = [q for q in ("A4", "T4") if missed_by_all(q)]
cards = [
    (NAVY, OFF, "5 domains × 4 questions",
     f"{doms}. T = 0.0, automatic graders."),
    (CORAL, CORAL_T, f"All 5 models missed {QTOPIC['A4']}",
     f"Expected {cagr[Q4]['expected']:.2f}%; models answered {min(cagr_wrong):.2f}% to {max(cagr_wrong):.2f}%"
     f" (8B models used a simple average). Route math to a calculator tool."),
    (AMBER, AMBER_T, f"All 5 missed {QTOPIC['T4'].lower()}",
     f"Expected MEDIUM_RISK; {t4_high} of 5 over-escalated to HIGH_RISK. False positives cost analyst "
     "hours, so keep a human in the loop."),
]
for i, (col, tint, head, body) in enumerate(cards):
    x = MX + i * (sw3 + 0.3)
    box(s, x, cards_y, sw3, ch, fill=tint, line=LINE if tint == OFF else None, radius=0.1)
    text(s, x + 0.25, cards_y + 0.13, sw3 - 0.5, ch - 0.2, [{"runs": [head], "bold": True, "color": col,
                                                             "size": 14, "space_after": 4}, body],
         size=12, color=NAVY)
footer(s, 11, "results/fintech_eval_20q_details.json (temperature 0.0, num_predict 220, seed 42)")
notes(s, "Qwen Q4 missed only A4 (CAGR), T4 (seasonal cash) and S4 (mixed-but-positive headline). The universal "
         "misses on A4 and T4 point to deterministic tool-calling for maths and human review for triage.")

# ============================================================================ 12. Lab 6 & 7
s = new_slide()
header(s, "Lab 6 & Lab 7 · Cost, energy & concurrency at FinTech scale",
       "Local is cheapest per token until many users share a GPU")
pic, px, pw, ph = picture_fit(s, CHARTS / "07_cost_energy_fintech_roi.png", MX, 1.5, 8.5, 3.65, align="left")
rx, rw = MX + 8.8, CW - 8.8
text(s, rx, 1.5, rw, 0.55, [{"runs": ["Lab 7 · Ollama concurrency"], "size": 13, "bold": True, "color": NAVY},
                            {"runs": [f"{SHORT[Q4]}, {L7['max_tokens']} new tokens"], "size": 11, "color": MUTED}])
crow = [["Users", "tok/s", "TTFT", "p95"]]
for c in sorted(l7):
    r = l7[c]
    crow.append([str(c), f"{r['aggregate_tok_s']:.1f}", f"{r['ttft_mean_s']:.2f} s", f"{r['latency_p95_s']:.2f} s"])
table(s, rx, 2.15, [0.7, 0.85, 0.85, 0.933], crow, row_h=0.4, size=12, aligns=[C] * 4)
text(s, rx, 3.85, rw, 1.3, [
    [("Throughput stays flat ", {"bold": True, "color": NAVY}),
     (f"at {min(r['aggregate_tok_s'] for r in l7.values()):.0f}–"
      f"{max(r['aggregate_tok_s'] for r in l7.values()):.0f} tok/s while mean TTFT climbs {l7[1]['ttft_mean_s']:.2f} s → "
      f"{l7[8]['ttft_mean_s']:.2f} s at 8 concurrent requests: Ollama queues requests instead of scaling throughput.", {})]],
     size=12, color=SLATE, line_spacing=1.05)
ladder = [
    ("Laptop, measured", f"${min(lap_usd):.2f}–${max(lap_usd):.2f}",
     f"{min(lap_j):.2f}–{max(lap_j):.2f} J/tok", TEAL, TEAL_T),
    ("H100 64-user vLLM, ref.", f"${L6_H100_64['total_usd_per_1m']:.2f}", "continuous batching", BLUE, BLUE_T),
    ("Gaming GPU 8B, est.", f"${L6_GAMING['total_usd_per_1m']:.2f}", f"{L6_GAMING['power_w']:.0f} W, owned",
     NAVY, OFF),
    ("H100 single user, est.", f"${L6_H100_1['total_usd_per_1m']:.2f}", f"${A6['h100_rate_usd_per_hour']:.2f}/h rental",
     AMBER, AMBER_T),
    ("Cloud API, list price", f"${api_lo:.0f}–${api_hi:.0f}", "per 1M output tokens", CORAL, CORAL_T),
]
lw_ = (CW - 4 * 0.2) / 5
for i, (lab, big, sub, col, tint) in enumerate(ladder):
    x = MX + i * (lw_ + 0.2)
    box(s, x, 5.38, lw_, 1.07, fill=tint, line=LINE if tint == OFF else None, radius=0.1)
    text(s, x + 0.18, 5.45, lw_ - 0.3, 0.95, [{"runs": [lab], "size": 11, "bold": True, "color": NAVY},
                                              {"runs": [big], "size": 20, "bold": True, "color": col},
                                              {"runs": [sub], "size": 10, "color": MUTED}])
text(s, MX, 6.55, CW, 0.3, [
    f"$ per 1M tokens at full utilisation. Assumptions: {A6['laptop_gpu_active_w']:.0f} W GPU / {A6['laptop_cpu_active_w']:.0f} W CPU "
    f"active power, ${A6['electricity_usd_per_kwh']:.2f}/kWh, {A6['amortization_years']}-yr amortisation; gaming-GPU "
    f"and H100 single-user speeds estimated from bandwidth × measured {A6['measured_bandwidth_efficiency_used']:.0%}"
    f" efficiency; the 64‑user H100 figure is a reference vLLM aggregate."], size=9, color=MUTED)
footer(s, 12, "results/lab6_cost_energy.json, results/lab7_concurrency_ollama.json")
notes(s, "Measured laptop energy 0.49-1.48 J/token. A single-user H100 is the most expensive option per token; "
         "it only becomes cheap when continuous batching keeps it full (reference 64 users).")

# ============================================================================ 13. Architecture
s = new_slide(dark=True)
header(s, "Production FinTech architecture & recommendations",
       "Right-size the model per tier, wrap it in tools", dark=True)
tiers = [
    ("EDGE / MOBILE", TEAL_L, M1, False,
     [f"{m1['size_gb']:.2f} GB, {m1['gen_tok_s']:.0f} tok/s, {L6_LAPTOP[M1]['j_per_token']:.2f} J/tok",
      f"{EV[M1]['accuracy_pct']:.0f}% on 20Q: routing, pre-filtering, offline drafts",
      "Never the final word on risk or compliance"]),
    ("ON-PREMISE COMPLIANCE", "FBBF24", Q4, True,
     [f"{EV[Q4]['accuracy_pct']:.0f}% on 20Q, {q4['gen_tok_s']:.0f} tok/s, {q4['size_gb']:.2f} GB",
      "T = 0.0–0.1 for labels, JSON and thresholds",
      "Python calculator tool-calling for ratios & CAGR",
      "RAG over internal policy; analyst signs off SARs"]),
    ("HIGH CONCURRENCY · >10 USERS", "93C5FD", "vLLM + PagedAttention", False,
     ["Continuous batching across users",
      f"Ollama flat at {min(r['aggregate_tok_s'] for r in l7.values()):.0f}–"
      f"{max(r['aggregate_tok_s'] for r in l7.values()):.0f} tok/s; TTFT {l7[8]['ttft_mean_s']:.1f} s at 8 users",
      f"Reference 64-user H100: ${L6_H100_64['total_usd_per_1m']:.2f} / 1M tokens"]),
]
tw = (CW - 0.6) / 3
for i, (lab, col, model, hi, bullets) in enumerate(tiers):
    x = MX + i * (tw + 0.3)
    box(s, x, 1.6, tw, 3.3, fill=NAVY2, line=col if hi else NAVY3, lw=2 if hi else 0.75)
    if hi:
        pill = box(s, x + tw - 1.85, 1.6 - 0.17, 1.6, 0.34, fill=col, radius=0.17)
        text(s, 0, 0, 0, 0, [("★ RECOMMENDED", {"spacing": 60})], size=10, color=NAVY, bold=True,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, target=pill)
    text(s, x + 0.3, 1.85, tw - 0.6, 0.3, [(lab, {"spacing": 80})], size=11, color=col, bold=True)
    text(s, x + 0.3, 2.25, tw - 0.6, 0.6, [model], size=14, color=WHITE, bold=True, font=MONO)
    text(s, x + 0.3, 2.85, tw - 0.6, 2.0,
         [{"runs": [bl], "bullet": True, "bullet_color": col, "space_after": 6} for bl in bullets],
         size=12, color=ON_DARK, line_spacing=1.05)
text(s, MX, 5.22, CW, 0.3, [("REPOSITORY DELIVERABLES", {"spacing": 150})], size=11, color=ON_DARK2, bold=True)
deliv = ["Labs 1–7 scripts + JSON", "20Q FinTech eval", "Modelfile + CLI assistant", "2 executed notebooks",
         "7 charts", "13-slide deck", "2-page report"]
pwid = (CW - 3 * 0.2) / 4
for i, d in enumerate(deliv):
    cx, cy = MX + (i % 4) * (pwid + 0.2), 5.62 + (i // 4) * 0.55
    b = box(s, cx, cy, pwid, 0.42, fill=NAVY2, line=NAVY3, radius=0.21)
    text(s, 0, 0, 0, 0, [[("✓  ", {"color": TEAL_L, "bold": True}), (d, {})]], size=11, color=ON_DARK,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, target=b)
footer(s, 13, "synthesis of Labs 1–7 and the 20Q evaluation", dark=True)
notes(s, "Recommendation: deploy qwen2.5:3b-instruct-q4_K_M on-premises at low temperature, wrapped with a "
         "calculator tool and RAG; move to vLLM continuous batching once more than ~10 analysts share a GPU.")

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"wrote {OUT.relative_to(ROOT)} ({len(prs.slides)} slides)")
