"""Export the same ink bounds to each manuscript figure format."""

from io import BytesIO
from pathlib import Path

from matplotlib.transforms import Bbox
from PIL import Image, ImageChops


def export_plot(fig, directory: Path, stem: str, dpi=250):
    # Include labels outside the axes, then find the actual strokes inside that box.
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.1)
    preview = BytesIO()
    fig.savefig(preview, format="png", bbox_inches=bounds, dpi=dpi, facecolor="white")
    preview.seek(0)
    raster = Image.open(preview).convert("RGB")
    white = Image.new("RGB", raster.size, "white")
    left, top, right, bottom = ImageChops.difference(raster, white).getbbox()
    ink = Bbox.from_extents(
        bounds.x0 + left / dpi,
        bounds.y0 + (raster.height - bottom) / dpi,
        bounds.x0 + right / dpi,
        bounds.y0 + (raster.height - top) / dpi,
    )
    # A one-point guard accommodates differences in glyph metrics between backends.
    box = ink.padded(1 / 72)
    fig.savefig(directory / f"{stem}.pdf", bbox_inches=box)
    for ext in ("svg", "png"):
        fig.savefig(directory / "previews" / f"{stem}.{ext}", bbox_inches=box, dpi=dpi)
