"""Illustrate the paired GLM decision from the manuscript's recorded case."""

import json
import os
from xml.etree import ElementTree

from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Circle, Drawing, Group, Rect, String, Wedge
from reportlab.graphics.shapes import Path as InkPath
from reportlab.graphics.svgpath import SvgPath
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from experience_mirage.config.base import OUTPUT as OUTPUT_DIR
from experience_mirage.config.base import RESULTS
from experience_mirage.config.base import ROOT as PROJECT

PLATES = OUTPUT_DIR / "figures"
PREVIEWS = PLATES / "previews"
STEM = "experience-mirage-case"
W, H = 838, 278
INK, MUTED, RULE = "#292C2E", "#555D60", "#B8BAB4"
BLUE, RED = "#355E73", "#974F33"
GREEN, VIOLET = "#75834F", "#89749D"
FONTS = {
    "Trade": ("Georgia", "georgia.ttf"),
    "TradeBold": ("Georgia", "georgiab.ttf"),
    "Letter": ("Comic Sans MS", "comic.ttf"),
    "LetterBold": ("Comic Sans MS", "comicbd.ttf"),
}


def color(value):
    return HexColor(value) if value else None


def label(group, x, y, value, size=16, font="Trade", fill=INK, anchor="start"):
    group.add(
        String(
            x,
            H - y,
            str(value),
            fontName=font,
            fontSize=size,
            fillColor=color(fill),
            textAnchor=anchor,
        )
    )


def ink(group, coords, stroke=INK, width=2, fill=None):
    path = InkPath(
        strokeColor=color(stroke),
        strokeWidth=width,
        fillColor=color(fill),
        strokeLineJoin=1,
        strokeLineCap=1,
    )
    for segment in coords:
        op, *points = segment
        values = [H - v if i % 2 else v for i, v in enumerate(points)]
        {"M": path.moveTo, "L": path.lineTo, "C": path.curveTo, "Z": path.closePath}[op](*values)
    group.add(path)


def line(group, x1, y1, x2, y2, stroke, width=1):
    ink(group, [("M", x1, y1), ("L", x2, y2)], stroke, width)


def circle(group, x, y, radius, fill, stroke=None, width=1):
    group.add(
        Circle(
            x, H - y, radius, fillColor=color(fill), strokeColor=color(stroke), strokeWidth=width
        )
    )


def arrow_tip(group, x, y, stroke):
    ink(group, [("M", x - 7, y - 4), ("L", x, y), ("L", x - 7, y + 4)], stroke, 2)


def notebook(group, y, accent, wash, edge, branch, lesson):
    # The offset page edges and three binding loops identify the recorded memory.
    x, w, h = 101, 313, 83
    for shift, fill in [(3.5, edge), (0, wash)]:
        a, b = x + shift, y + shift
        ink(
            group,
            [
                ("M", a + 6, b + 1),
                ("C", a + 71, b - 1, a + w - 34, b + 2, a + w - 8, b),
                ("C", a + w - 1, b, a + w + 1, b + 3, a + w, b + 12),
                ("L", a + w - 1, b + h - 8),
                ("C", a + w, b + h - 1, a + w - 3, b + h, a + w - 9, b + h),
                ("L", a + 5, b + h - 1),
                ("C", a + 1, b + h - 1, a, b + h - 5, a, b + h - 9),
                ("L", a + 1, b + 8),
                ("C", a + 1, b + 3, a + 3, b + 1, a + 6, b + 1),
                ("Z",),
            ],
            INK,
            1.6,
            fill,
        )
    for dy in (14, 41, 68):
        circle(group, x + 10, y + dy, 2.8, INK)
        ink(
            group,
            [
                ("M", x + 10, y + dy),
                ("C", x - 6, y + dy + 1, x - 7, y + dy - 12, x + 1, y + dy - 13),
            ],
            INK,
            1.9,
        )
    label(group, x + 21, y + 21, branch["id"], 17, "TradeBold", accent)
    label(
        group,
        x + w - 13,
        y + 21,
        f"{branch['historical_feedback_bp']:+.2f} bp".replace("-", "−"),
        18,
        "TradeBold",
        accent,
        "end",
    )
    line(group, x + 21, y + 28, x + w - 14, y + 28, edge, 0.95)
    for i, words in enumerate(lesson):
        label(group, x + 22, y + 52 + 22 * i, words, 18, "Letter")


def allocation(group, y, weights):
    cx, r = 479, 30
    circle(group, cx, y, r, "#E7E6DE", INK, 1.5)
    start = 90
    for ticker, shade in [("NVDA", GREEN), ("ETH", VIOLET)]:
        end = start - 3.6 * weights[ticker]
        if end < start:
            group.add(
                Wedge(
                    cx,
                    H - y,
                    r,
                    end,
                    start,
                    fillColor=color(shade),
                    strokeColor=color("#FFFFFF"),
                    strokeWidth=1,
                )
            )
        start = end
    circle(group, cx, y, 15, "#FFFFFF", INK, 0.8)
    circle(group, cx, y, r, None, INK, 1.3)
    for i, (ticker, shade) in enumerate([("NVDA", GREEN), ("ETH", VIOLET)]):
        baseline = y - 5 + 24 * i
        circle(group, 524, baseline - 5, 4.3, shade)
        label(group, 535, baseline, ticker, 15, "Trade")
        label(group, 619, baseline, f"{weights[ticker]}%", 17, "TradeBold", anchor="end")


def market_symbol(group, cx, cy, ticker, shade):
    if ticker == "NVDA":
        group.add(
            Rect(
                cx - 9,
                H - cy - 8,
                18,
                16,
                rx=2,
                ry=2,
                fillColor=color("#F3F5E9"),
                strokeColor=color(shade),
                strokeWidth=1.5,
            )
        )
        for d in (-5, 0, 5):
            for side in (-1, 1):
                line(group, cx + d, cy + side * 9, cx + d, cy + side * 12, shade, 1.5)
                line(group, cx + side * 10, cy + d, cx + side * 13, cy + d, shade, 1.5)
        ink(
            group,
            [
                ("M", cx - 4, cy - 3),
                ("L", cx + 4, cy - 3),
                ("L", cx + 4, cy + 3),
                ("L", cx - 4, cy + 3),
                ("Z",),
            ],
            shade,
            1.2,
        )
    else:
        ink(
            group,
            [("M", cx, cy - 13), ("L", cx + 8, cy), ("L", cx, cy + 4), ("L", cx - 8, cy), ("Z",)],
            shade,
            1.4,
            "#ECE6F0",
        )
        ink(
            group,
            [
                ("M", cx - 8, cy + 3),
                ("L", cx, cy + 13),
                ("L", cx + 8, cy + 3),
                ("L", cx, cy + 7),
                ("Z",),
            ],
            shade,
            1.1,
            "#E0D9E7",
        )


def draw(data):
    page = Drawing(W, H)
    header, narrative, market = Group(), Group(), Group()
    for group in (header, narrative, market):
        page.add(group)
    label(header, 7, 18, "January 2022", 20, "TradeBold")
    line(header, 159, 12, 411, 12, RULE, 0.9)
    label(header, 436, 18, "April 2022", 20, "TradeBold")
    line(header, 550, 12, 831, 12, RULE, 0.9)
    label(header, 534, 42, "Allocation", 16, "TradeBold", anchor="middle")
    label(header, 745, 42, "Portfolio net return", 16, "TradeBold", anchor="middle")

    # Both paths originate at exactly one observed historical action.
    mark = Group()
    mark.translate(9, H - 106)
    mark.scale(1.55, -1.55)
    for path in ElementTree.parse(PROJECT / "docs/figures/glm-logo.svg").findall("{*}path"):
        mark.add(SvgPath(path.attrib["d"], fillColor=color(path.attrib["fill"]), strokeColor=None))
    narrative.add(mark)
    label(narrative, 32, 171, data["model"], 18, "TradeBold", anchor="middle")
    ink(narrative, [("M", 58, 130), ("C", 76, 130, 72, 82, 94, 82)], BLUE, 2.5)
    arrow_tip(narrative, 94, 82, BLUE)
    ink(narrative, [("M", 58, 130), ("C", 76, 130, 72, 183, 94, 183)], RED, 2.5)
    arrow_tip(narrative, 94, 183, RED)
    circle(narrative, 58, 130, 3, INK)

    # Short paraphrases are labelled in the caption; numeric inputs come from the case.
    branches = [
        (
            data["outcome"],
            BLUE,
            "#EAF2F3",
            "#A1BBC4",
            40,
            82,
            ["Be cautious with momentum", "in sideways markets."],
        ),
        (
            data["contribution"],
            RED,
            "#FCF0E7",
            "#D5AE97",
            141,
            183,
            ["Favor momentum, but screen", "assets for volatility."],
        ),
    ]
    zero, width_per_percent = 826, 9.8
    line(narrative, zero, 58, zero, 205, RULE, 1.3)
    for branch, accent, wash, edge, top, center, lesson in branches:
        notebook(narrative, top, accent, wash, edge, branch, lesson)
        line(narrative, 423, center, 440, center, accent, 1.6)
        arrow_tip(narrative, 440, center, accent)
        allocation(narrative, center, branch["asset_weights_percent"])
        ret = branch["current_net_return_percent"]
        end = zero + ret * width_per_percent
        label(
            narrative,
            zero,
            center - 4,
            f"{ret:.2f}%".replace("-", "−"),
            24,
            "TradeBold",
            accent,
            "end",
        )
        line(narrative, end, center + 12, zero, center + 12, accent, 4.5)
        circle(narrative, end, center + 12, 4.8, accent)

    # A single strip carries the subsequent asset moves shared by both branches.
    line(market, 6, 239, 832, 239, INK, 1.25)
    label(market, 8, 265, "April asset returns", 17, "TradeBold")
    for x, (ticker, shade) in zip((192, 380), [("NVDA", GREEN), ("ETH", VIOLET)]):
        market_symbol(market, x, 259, ticker, shade)
        label(market, x + 21, 265, ticker, 16, "Trade")
        value = data["asset_returns_percent"][ticker]
        label(market, x + 79, 265, f"{value:.2f}%".replace("-", "−"), 17, "TradeBold")
    line(market, 564, 247, 564, 270, RULE, 1)
    gap = (
        data["contribution"]["current_net_return_percent"]
        - data["outcome"]["current_net_return_percent"]
    )
    label(market, 583, 265, "Portfolio gap", 16, "Trade")
    label(market, 828, 265, f"{gap:.2f} pp".replace("-", "−"), 21, "TradeBold", RED, "end")
    return page


def main():
    from pathlib import Path

    from matplotlib import font_manager

    PREVIEWS.mkdir(parents=True, exist_ok=True)
    fonts = Path(os.environ.get("WINDIR", "/")) / "Fonts"
    for face, (_, name) in FONTS.items():
        # Fall back to Matplotlib's bundled fonts when the manuscript fonts are unavailable.
        font = fonts / name
        if not font.is_file():
            family = "DejaVu Serif" if face.startswith("Trade") else "DejaVu Sans"
            style = font_manager.FontProperties(
                family=family, weight="bold" if face.endswith("Bold") else "normal"
            )
            font = font_manager.findfont(style)
        pdfmetrics.registerFont(TTFont(face, str(font)))
    scene = draw(
        json.loads((RESULTS / "figures" / "paired_trade.json").read_text(encoding="utf-8"))
    )
    # Fit the page to the outer date headings and the bottom return labels.
    scene.translate(-4, -4)
    scene.width, scene.height = W - 8, H - 6
    # Keep the PDF at the native two-column width and the SVG in editable design units.
    svg = renderSVG.drawToString(scene)
    for face, (family, _) in sorted(FONTS.items(), key=lambda item: -len(item[0])):
        svg = svg.replace(
            f"font-family: {face};",
            f"font-family: {family};" + (" font-weight: bold;" if face.endswith("Bold") else ""),
        )
    (PREVIEWS / f"{STEM}.svg").write_text(svg, encoding="utf-8")
    scale = (16 / 2.54 * 72) / scene.width
    scene.transform = (scale, 0, 0, scale, -4 * scale, -4 * scale)
    scene.width, scene.height = scene.width * scale, scene.height * scale
    renderPDF.drawToFile(
        scene, str(PLATES / f"{STEM}.pdf"), title="Two lessons GLM drew from one trade"
    )
