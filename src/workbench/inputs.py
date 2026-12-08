"""Convert uploaded coordinates and clean raster sketches into two airfoil surfaces."""

import base64
import io
import re

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from src.data.reference_registry import parse_lednicer, parse_selig
from src.geometry.naca import designated_section


def coordinate_surfaces(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Supply coordinates for both surfaces.")
    lines = []
    for line in text.lstrip("\ufeff").splitlines():
        line = re.split(r"[#!;]", line, maxsplit=1)[0].strip()
        if line:
            if "," in line and any(not cell.strip() for cell in line.split(",")):
                raise ValueError("The coordinate table has an empty CSV field.")
            lines.append(line.replace(",", " "))
    if not lines:
        raise ValueError("No coordinate rows found.")
    rows = lines
    try:
        first = [float(cell) for cell in rows[0].split()]
    except ValueError:
        rows = rows[1:]  # One optional airfoil name or column header.
        if not rows:
            raise ValueError("The coordinate table contains only a header.") from None
        first = [float(cell) for cell in rows[0].split()]
    if len(first) == 3:
        points = np.asarray([[float(cell) for cell in row.split()] for row in rows])
        if points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
            raise ValueError("Use three finite columns x, y_upper, y_lower at shared x stations.")
        return points[:, [0, 1]], points[:, [0, 2]], "Paired coordinates"
    is_count = len(first) == 2 and all(v >= 3 and v.is_integer() for v in first)
    parser = parse_lednicer if is_count else parse_selig
    upper, lower, _ = parser("\n".join(lines))
    return upper, lower, "Lednicer" if is_count else "Selig"


def image_surfaces(content):
    with Image.open(io.BytesIO(content), formats=("PNG", "JPEG")) as image:
        if image.width * image.height > 24_000_000:
            raise ValueError("Resize the sketch to 24 megapixels or less.")
        image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    gray = np.asarray(Image.alpha_composite(white, rgba).convert("L"))
    if np.ptp(gray) < 40:
        raise ValueError("Use a dark airfoil outline or silhouette on a light background.")
    ink = gray < (float(gray.min()) + float(gray.max())) / 2
    labels, _ = ndimage.label(ink, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    if not len(sizes) or (sizes > 4).sum() != 1:
        raise ValueError("Isolate one connected airfoil. Crop out axes, text, and other shapes.")
    ink = labels == sizes.argmax() + 1
    if ink[0].any() or ink[-1].any() or ink[:, 0].any() or ink[:, -1].any():
        raise ValueError("Leave a light margin around the entire sketch so its edges are visible.")
    ys, xs = np.nonzero(ink)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    filled = ndimage.binary_fill_holes(ink)
    height, width = filled.shape
    top = filled.argmax(axis=0).astype(float)
    bottom = (height - 1 - filled[::-1].argmax(axis=0)).astype(float)
    if width < 64 or max(bottom - top) < 6:
        raise ValueError("Draw a larger profile with a resolved upper and lower surface.")
    if not np.array_equal(filled.sum(axis=0), bottom - top + 1):
        raise ValueError("Close the outline and use one upper and one lower surface from nose to tail.")
    holes, _ = ndimage.label(filled & ~ink)
    cavity_sizes = np.bincount(holes.ravel())[1:]
    if (cavity_sizes > 4).sum() > 1:
        raise ValueError("Remove internal lines or annotations from the airfoil sketch.")
    if len(cavity_sizes):
        # Follow the middle of each ink stroke wherever the two strokes are distinct.
        for x in np.flatnonzero((filled & ~ink).any(axis=0)):
            gap = np.flatnonzero(filled[:, x] & ~ink[:, x])
            top[x] = (top[x] + gap[0] - 1) / 2
            bottom[x] = (bottom[x] + gap[-1] + 1) / 2
    # The raster locates the shared nose to one pixel. Keep the measured tail gap.
    x = np.r_[-.5, np.arange(width)]
    nose = (top[0] + bottom[0]) / 2
    upper = np.column_stack((x, -np.r_[nose, top]))
    lower = np.column_stack((x, -np.r_[nose, bottom]))
    return upper, lower, "Digitized sketch"


def read_section(section):
    kind = section.get("kind")
    if kind == "file_error":
        raise ValueError(str(section.get("message", "The file could not be read.")))
    if kind == "coordinates":
        return coordinate_surfaces(section.get("text"))
    if kind == "image":
        data = section.get("data")
        if not isinstance(data, str):
            raise ValueError("Supply a PNG or JPEG sketch.")
        try:
            return image_surfaces(base64.b64decode(data, validate=True))
        except (OSError, Image.DecompressionBombError) as error:
            raise ValueError("The sketch could not be read. Use a PNG or JPEG image.") from error
    if kind in {"example", "naca"}:
        return designated_section(section.get("code", "0012" if kind == "example" else ""))
    if kind == "drawn":
        return section.get("upper"), section.get("lower"), "Drawn sketch"
    raise ValueError("Choose a DAT, TXT, CSV, PNG or JPEG file, or draw a sketch.")
