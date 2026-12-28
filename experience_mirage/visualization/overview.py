"""Illustrate memory formation and reuse at a 77 mm column width."""

import json

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon
from matplotlib.path import Path as Shape
from matplotlib.transforms import Affine2D

from experience_mirage.config.base import OUTPUT, RESULTS

INK, WHITE = "#21232F", "#FFFFFF"
RED, BLUE = "#D7504E", "#2D7EDF"
ROSE, SKY = "#FCEBEA", "#E6F0FC"
YELLOW = "#FFF3BB"
ORANGE, MINT = "#A44814", "#06674E"
POS, NEG = "#078461", "#B72F32"
W, H = 1000, 679
S = (77 / 25.4) * 72 / W
STYLE = {
    "font.family": "Comic Sans MS",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "mirage",
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
}


class Illustration:
    def __init__(self):
        self.fig = plt.figure(figsize=(W * S / 72, H * S / 72), facecolor=WHITE)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
        self.ax.axis("off")
        self.rng = np.random.default_rng(849)

    def text(self, x, y, s, size, color=INK, bold=True, align="center", width=None):
        t = self.ax.text(
            x,
            y,
            s,
            color=color,
            fontsize=size * S,
            ha=align,
            va="center",
            fontweight="bold" if bold else "normal",
            linespacing=1.11,
            zorder=6,
        )
        if width is not None:
            length = (
                t.get_window_extent(renderer=self.fig.canvas.get_renderer()).width
                * W
                / self.fig.bbox.width
            )
            if length > width:
                t.set_fontsize(size * S * width / length)

    def line(self, pts, color=INK, w=3):
        x, y = zip(*pts)
        self.ax.add_line(Line2D(x, y, color=color, lw=w * S, zorder=2))

    def poly(self, pts, fill, edge="none", w=3):
        self.ax.add_patch(Polygon(pts, fc=fill, ec=edge, lw=w * S, joinstyle="miter", zorder=2))

    def dot(self, x, y, r, fc, ec="none", w=2):
        self.ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, lw=w * S, zorder=2))

    def card(self, x, y, w, h, fc, ec=INK, thick=3, depth=6, shadow=INK, angle=0, jitter=1.3):
        # Draw one contour and use an offset copy for its shadow.
        corners = np.array([[x, y], [x + w, y + angle], [x + w, y + h + angle], [x, y + h]], float)
        pts = []
        for p, q in zip(corners, np.roll(corners, -1, axis=0)):
            n = max(3, int(np.linalg.norm(p - q) / 36))
            for k in range(n):
                v = p + (q - p) * k / n
                pts.append(v + self.rng.uniform(-jitter, jitter, 2))
        if depth:
            self.poly(np.array(pts) + [depth, depth + 1], shadow, shadow, thick)
        self.poly(pts, fc, ec, thick)

    def speech(self, x, y, w, h, phrase, down=True):
        # The stem and the bubble share a single outline.
        half = w / 2
        shape = Shape(
            [
                (-half + 18, 0),
                (-w * 0.13, -1.8),
                (w * 0.24, 0.9),
                (half - 18, 0),
                (half + 1, 0),
                (half, 20),
                (half, h - 19),
                (half, h + 1),
                (half - 18, h),
                (13, h),
                (6, h + 19),
                (1, h + 23),
                (-4, h + 23),
                (-11, h + 18),
                (-18, h),
                (-half + 19, h),
                (-half, h),
                (-half, h - 20),
                (-half, 19),
                (-half, -1),
                (-half + 18, 0),
                (-half + 18, 0),
            ],
            [1, 4, 4, 4, 3, 3, 2, 3, 3, 2, 2, 3, 3, 3, 3, 2, 3, 3, 2, 3, 3, 79],
        )
        for d, c in [(5, INK), (0, WHITE)]:
            pts = shape.vertices.copy()
            pts[:, 0] += x + d
            pts[:, 1] = np.where(pts[:, 1] > h, h + (pts[:, 1] - h) * 0.52, pts[:, 1])
            pts[:, 1] = (pts[:, 1] if down else h - pts[:, 1]) + y + d
            self.ax.add_patch(
                PathPatch(
                    Shape(pts, shape.codes), fc=c, ec=INK, lw=S * 3.6, joinstyle="round", zorder=2
                )
            )
        self.text(x, y + h / 2 - 0.5, phrase, 32.8, width=w - 24)

    def head(self, x, y, happy):
        existing = set(self.ax.lines) | set(self.ax.patches)

        def rect(dx, dy, w, h, r, fill, edge=INK, lw=3.3):
            self.ax.add_patch(
                FancyBboxPatch(
                    (x + dx, y + dy),
                    w,
                    h,
                    boxstyle=f"round,pad=0,rounding_size={r}",
                    fc=fill,
                    ec=edge,
                    lw=S * lw,
                    zorder=2,
                )
            )

        metal = "#BCD2EC" if not happy else "#94C0EF"
        self.line([(x, y - 38), (x, y - 64)], INK, 3.2)
        self.dot(x, y - 67, 9, metal, INK, 3)
        rect(-70, -11, 140, 28, 6, metal)
        rect(-57, -37, 114, 76, 22, metal, INK, 3.8)
        rect(-48, -26, 96, 54, 17, "#21283A", INK, 1.6)
        aqua = "#89EEED"
        for s in [-1, 1]:
            mid = x + s * 22
            if happy:
                arc = np.linspace(0, np.pi, 14)
                self.line(list(zip(mid + 9 * np.cos(arc), y - 2 - 7 * np.sin(arc))), aqua, 5.4)
            else:
                self.dot(mid, y - 3, 7.4, aqua)
                self.dot(mid - 2, y - 5, 1.9, WHITE)
            self.dot(x + 34 * s, y + 12, 4.6, "#E799A1")
        if happy:
            self.line(
                [(x - 8, y + 9), (x - 4, y + 13), (x, y + 14), (x + 4, y + 13), (x + 8, y + 9)],
                aqua,
                4.2,
            )
        else:
            self.line([(x - 7, y + 12), (x + 7, y + 12)], aqua, 3.7)

        transform = Affine2D().translate(-x, -y).scale(0.65).translate(x, y)
        for elem in (set(self.ax.lines) | set(self.ax.patches)) - existing:
            elem.set_transform(transform + self.ax.transData)

    def note(self, x, y, keep=False):
        ink, fill = ("#429B83", "#DAF5E8") if keep else ("#DE8951", "#FFE9D8")
        self.poly(
            [
                (x - 14, y - 18),
                (x + 4, y - 18),
                (x + 14, y - 8),
                (x + 14, y + 18),
                (x - 14, y + 18),
            ],
            fill,
            INK,
            2.4,
        )
        self.poly([(x + 4, y - 18), (x + 4, y - 8), (x + 14, y - 8)], WHITE, INK, 1.75)
        for k in range(3):
            self.line([(x - 9, y - 4 + k * 7), (x + 8 - (k == 2) * 5, y - 5 + k * 7)], ink, 2.65)

    def panel(self, y, bottom, title, subtitle, color, fill, shadow):
        self.card(8, y, 977, bottom - y, fill, color, 3.8, 6, shadow, jitter=1.4)
        self.card(59, y - 26, 435, 51, color, thick=4.2, depth=5, angle=-1)
        self.text(276, y - 1, title, 36.5, WHITE, bold=False, width=407)
        self.card(520, y - 23, 402, 47, YELLOW, depth=5, angle=-2)
        self.text(721, y - 1, subtitle, 34.8, bold=False, width=377)

    def result(self, x, y, values, w):
        n = values["action"] - values["reference"]
        self.card(x - w / 2, y - 24, w, 48, WHITE, depth=5, angle=0.7)
        self.text(x - w / 2 + 12, y, "Contribution", 31.8, align="left", width=w - 127)
        self.text(x + w / 2 - 11, y, f"{n:+d} pp", 33.4, POS if n > 0 else NEG, align="right")

    def ledger(self, x, label, values):
        for a, b in [(-138, -59), (59, 138)]:
            self.line([(x + a, 449), (x + b, 449)], "#92ACCE", 2)
        self.text(x, 447, label, 36, "#194E87")
        for y, tag, key, col in [
            (494, "Rebalance", "action", ORANGE),
            (543, "Keep", "reference", MINT),
        ]:
            self.note(x - 130, y, key == "reference")
            self.text(x - 104, y - 1, tag, 31.8, col, align="left")
            self.text(x + 144, y, f"+{values[key]}%", 33, align="right")
        self.result(x, 615, values, 304)

    def arrow(self, x, end, y):
        color = "#52677D"
        self.line([(x, y), (end - 9, y)], color, 3.65)
        self.poly([(end - 13, y - 7), (end, y), (end - 13, y + 7)], color)

    def draw(self, data):
        self.text(500, 24, "Experience Mirage", 43)
        for a, b in [(11, 270), (730, 989)]:
            self.line([(a, 26), (b, 26)], "#A1ADBD", 2)
        self.panel(85, 339, "(a) Memory formation:", "misleading lessons", RED, ROSE, "#F3C6C5")
        old = data["evaluation"]
        self.note(56, 163)
        self.text(183, 163, "Rebalance", 36.8, ORANGE)
        self.text(159, 222, f"+{old['action']}%", 58)
        self.arrow(284, 386, 226)
        self.speech(493, 125, 324, 47, "Rebalance works !")
        self.head(493, 246, False)
        self.note(704, 166, True)
        self.text(841, 165, "But keeping\nholdings:", 31.5, MINT)
        self.text(820, 230, f"+{old['reference']}%", 50)
        self.line([(32, 274), (406, 274)], "#D9A6A3", 2.0)
        self.text(290, 302, "Holding would have earned more", 33.2, width=511)
        self.result(778, 299, old, 358)
        self.panel(385, 665, "(b) Memory reuse:", "unsuitable guidance", BLUE, SKY, "#C1D9F7")
        self.ledger(181, "Past", data["reuse"]["past"])
        self.ledger(812, "Now", data["reuse"]["current"])
        self.speech(497, 427, 317, 47, "It worked before...")
        self.head(497, 550, True)
        self.speech(497, 596, 285, 44, "Rebalance again !", False)
        self.arrow(342, 392, 542)
        self.arrow(604, 651, 542)


def main():
    data = json.loads((RESULTS / "figures/illustration.json").read_text(encoding="utf8"))
    with mpl.rc_context(STYLE):
        illustration = Illustration()
        illustration.draw(data)
        fig = illustration.fig
        folder = OUTPUT / "figures"
        (folder / "previews").mkdir(exist_ok=True, parents=True)
        fig.savefig(folder / "financial-memory-gaps.pdf")
        fig.savefig(folder / "previews/financial-memory-gaps.svg")
        plt.close(fig)


if __name__ == "__main__":
    main()
