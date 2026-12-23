"""K-line screenshot extraction and historical shape matching.

The module intentionally has no web framework dependency.  The HTTP service can
serialize the dictionaries returned by :func:`extract_candles` and :func:`search`.
"""
from __future__ import annotations

import io
import copy
import hashlib
import math
import sqlite3
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageOps


_MIN_CANDLES = 8
_MAX_CANDLES = 1024
_MATCH_CONTEXT = 20
# A few recent searches are commonly repeated while the user adjusts a crop.
# Keep only bounded per-symbol arrays, and invalidate everything when the DB
# file changes (the daily updater replaces rows in-place).
_BAR_CACHE: OrderedDict[tuple[str, int, int, str], tuple[list[str], list[Any], np.ndarray]] = OrderedDict()
_BAR_CACHE_LIMIT = 64


def _error_result(width: int = 0, height: int = 0, message: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {
        "candles": [],
        "width": int(width),
        "height": int(height),
        "warnings": [],
        "quality": "poor",
    }
    if message:
        out["error"] = message
    return out


def _screenshot_image(image_bytes: bytes) -> Image.Image:
    """Decode exactly the pixels visible on the screenshot preview background."""
    with Image.open(io.BytesIO(image_bytes)) as source:
        image = ImageOps.exif_transpose(source)
        if "A" in image.getbands() or "transparency" in image.info:
            image = Image.alpha_composite(
                Image.new("RGBA", image.size, "#08101d"), image.convert("RGBA"))
        return image.convert("RGB")


def _crop_box(crop: Sequence[float] | None, width: int, height: int) -> tuple[int, int, int, int]:
    if crop is None:
        return (0, 0, width, height)
    if not isinstance(crop, (list, tuple)) or len(crop) != 4:
        raise ValueError("crop must be [left, top, right, bottom] in 0..1")
    values = [float(v) for v in crop]
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("crop values must be finite numbers in 0..1")
    left, top, right, bottom = values
    if not (right > left and bottom > top):
        raise ValueError("crop must have positive area")
    # Include the right/bottom edge when possible, while avoiding a zero-sized
    # crop for very small images.
    x0, y0 = int(left * width), int(top * height)
    x1, y1 = int(math.ceil(right * width)), int(math.ceil(bottom * height))
    x0, y0 = max(0, min(x0, width - 1)), max(0, min(y0, height - 1))
    x1, y1 = max(x0 + 1, min(x1, width)), max(y0 + 1, min(y1, height))
    return x0, y0, x1, y1


def _colour_masks(rgb: np.ndarray, candle_colors: dict[str, str] | None = None, antialias: bool = False, *, palette_neighbours: bool = False, palette_metadata: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Learn candle colours from long vertical strokes, excluding coloured MAs.

    A broad red/green threshold also admits the red and green moving averages.
    Only the dominant palette of near-constant five-pixel vertical strokes is
    used; no colour or price is guessed if those strokes are absent.
    """
    values = rgb.astype(np.int16)
    r, g, b = (values[..., i] for i in range(3))
    hues = ((r > g + 24) & (r > b + 24) & (r > 75),
            (g > r + 16) & (g > b + 8) & (g > 65))
    vertical = np.zeros(rgb.shape[:2], dtype=bool)
    vertical[2:-2] = (np.max(abs(values[2:-2] - values[:-4]), axis=2) < 10) & (
        np.max(abs(values[2:-2] - values[4:]), axis=2) < 10)
    sample = values[::max(1, len(values) // 128), ::max(1, values.shape[1] // 128)].reshape(-1, 3)
    bins, counts = np.unique(sample // 16, axis=0, return_counts=True)
    background = np.median(sample[np.all(sample // 16 == bins[counts.argmax()], axis=1)], axis=0)
    palettes = []
    for index, hue in enumerate(hues):
        if candle_colors is not None:
            code = candle_colors.get("up" if index == 0 else "down", "")
            if (not isinstance(code, str) or len(code) != 7 or code[0] != "#"
                    or any(c not in "0123456789abcdefABCDEF" for c in code[1:])):
                raise ValueError("candle_colors must contain up/down #RRGGBB colours")
            requested = np.array([int(code[i:i + 2], 16) for i in (1, 3, 5)])
            samples = values[vertical & (np.linalg.norm(values.astype(float) - requested, axis=2) <= 90)]
            if len(samples) >= 16:
                bins, counts = np.unique(samples // 16, axis=0, return_counts=True)
                distance = np.linalg.norm(bins * 16 + 7 - requested, axis=1)
                selected = np.argmax(counts / (1 + distance / 25) ** 2)
                learned = np.median(samples[np.all(samples // 16 == bins[selected], axis=1)], axis=0)
                # A configured foreground colour must not be replaced by
                # the background merely because dark paint is nearby in RGB.
                if np.linalg.norm(learned - background) >= 40:
                    requested = learned
            palettes.append(requested)
            continue
        samples = values[vertical & hue]
        if len(samples) < 16:
            palettes.append(None)
            continue
        bins, counts = np.unique(samples // 16, axis=0, return_counts=True)
        selected = np.all(samples // 16 == bins[counts.argmax()], axis=1)
        if palette_neighbours:
            # JPEG can split one body colour across adjacent quantization bins.
            # Aggregate actual vertical samples within the unchanged strict radius.
            centres = [np.median(samples[np.all(samples // 16 == cell, axis=1)], axis=0)
                       for cell in bins]
            support = [np.count_nonzero(np.sum((samples - centre) ** 2, axis=1) <= 25 ** 2)
                       for centre in centres]
            selected = np.sum((samples - centres[int(np.argmax(support))]) ** 2, axis=1) <= 25 ** 2
        palettes.append(np.median(samples[selected], axis=0))
    # Thin resampled/JPEG wicks mix foreground with the background. Match that
    # colour segment, rather than requiring a full-opacity body pixel.
    if palette_metadata is not None:
        palette_metadata.update(palette_rgb=[None if colour is None or np.linalg.norm(colour - background) < 40 else colour.tolist() for colour in palettes],
                                background_rgb=background.tolist())
    delta = values.astype(float) - background
    masks = []
    for palette in palettes:
        if palette is None or np.linalg.norm(palette - background) < 40:
            masks.append(np.zeros(rgb.shape[:2], dtype=bool))
            continue
        if not antialias:
            masks.append(np.sum((values.astype(float) - palette) ** 2, axis=2) <= 25 ** 2)
            continue
        direction = palette - background
        alpha = np.sum(delta * direction, axis=2) / np.sum(direction ** 2)
        residual = np.sum((delta - alpha[..., None] * direction) ** 2, axis=2)
        matched = (alpha >= .20) & (alpha <= 1.15) & (residual <= (5 + .12 * alpha * np.linalg.norm(direction)) ** 2)
        # JPEG 4:2:0 blurs chroma independently of luminance. A thin wick can
        # retain its hue but no longer lie on the RGB/background blend line.
        # This permissive mask is only followed next to a verified wick.
        chroma_direction = direction - direction.mean()
        chroma_energy = float(np.sum(chroma_direction ** 2))
        if chroma_energy > 100:
            chroma = delta - delta.mean(axis=2)[..., None]
            strength = np.sum(chroma * chroma_direction, axis=2) / chroma_energy
            difference = np.sum((chroma - strength[..., None] * chroma_direction) ** 2, axis=2)
            matched |= ((strength >= .06) & (strength <= 1.4)
                        & (difference <= (3 + .30 * strength * math.sqrt(chroma_energy)) ** 2)
                        & ((alpha <= 1.15) if palette_neighbours else True)
                        & (np.sum(delta ** 2, axis=2) >= 35 ** 2)
                        & (values.max(axis=2) - values.min(axis=2) >= 14))
        masks.append(matched)
    return tuple(masks)


def _column_runs(active: np.ndarray, gap: int = 2) -> list[tuple[int, int]]:
    indices = np.flatnonzero(active)
    if indices.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = prev = int(indices[0])
    for index in indices[1:]:
        index = int(index)
        # A one-to-three-pixel anti-aliasing gap is normally part of one bar.
        if index - prev > gap + 1:
            runs.append((start, prev + 1))
            start = index
        prev = index
    runs.append((start, prev + 1))
    return runs


def _grid_doji(rgb: np.ndarray, masks: Sequence[np.ndarray], center: float,
               width: float, spacing: float, soft_masks: Sequence[np.ndarray] | None = None) -> tuple | None:
    """Measure a real cross in an internal grid hole; never synthesize a bar."""
    w = rgb.shape[1]
    left, right = max(0, int(math.ceil(center - spacing / 2))), min(w, int(math.ceil(center + spacing / 2)) + 1)
    radius = max(1, int(round(spacing * .2)))
    first, last = max(left, int(center) - radius), min(right, int(center) + radius + 2)
    sample = rgb[:, first:last].reshape(-1, 3).astype(np.int16)
    local = rgb[:, left:right].astype(np.int16)
    background = np.median(local.mean(axis=2))
    neutral = sample[(sample.max(axis=1) - sample.min(axis=1) <= 6)
                     & (abs(sample.mean(axis=1) - background) >= 80)]
    palettes, counts = np.unique(neutral, axis=0, return_counts=True)
    candidates = [(mask[:, left:right], index == 0, False) for index, mask in enumerate(masks)]
    candidates += [(np.max(abs(local - colour), axis=2) <= 2, False, True)
                   for colour in palettes[counts >= max(8, width)]]
    for mask, is_red, is_neutral in candidates:
        for x in range(first - left, last - left):
            for top, bottom in _column_runs(mask[:, x], gap=max(2, int(width / 2))):
                if bottom - top < max(8, width) or mask[top:bottom, x].mean() < .7:
                    continue
                # Adjacent dense columns are the observed wick, not the wider
                # body. A diagonal MA has no sustained vertical stroke here.
                dense = mask[top:bottom].mean(axis=0) >= .7
                wick = next((pair for pair in _column_runs(dense, gap=0) if pair[0] <= x < pair[1]), None)
                if wick is None or wick[1] - wick[0] > max(3, width * .3):
                    continue
                body = []
                for y in range(top, bottom):
                    for a, b in _column_runs(mask[y], gap=0):
                        if (a < wick[1] and b > wick[0] and max(3, width * .3) <= b - a <= width * 1.5
                                and (a <= wick[0] - 2 or b >= wick[1] + 2)
                                and (not is_neutral or (a <= wick[0] - 2 and b >= wick[1] + 2))):
                            body.append((y, a, b))
                if (not body or body[-1][0] - body[0][0] > max(1, int(width / 7))
                        or body[0][0] - top < 3 or bottom - 1 - body[-1][0] < 3):
                    continue
                body_y = (body[0][0] + body[-1][0]) / 2
                return (left + (wick[0] + wick[1] - 1) / 2,
                        left + min(wick[0], min(row[1] for row in body)),
                        left + max(wick[1], max(row[2] for row in body)),
                        top, bottom - 1, body_y, body_y, is_red)
    if soft_masks is None:
        return None
    # A crossing MA can detach a short same-colour body fragment. Require a
    # real vertical wick, a corroborated horizontal fragment and painted (not
    # background) pixels in the intervening occlusion.
    for index, mask in enumerate(masks):
        strict, soft = mask[:, left:right], soft_masks[index][:, left:right]
        for x in range(first - left, last - left):
            for top, bottom in _column_runs(soft[:, x], gap=max(2, int(math.ceil(width * .4)))):
                if (bottom - top < max(8, width) or strict[top:bottom, x].sum() < max(5, width * .4)
                        or soft[top:bottom, x].mean() < .65):
                    continue
                dense = soft[top:bottom].mean(axis=0) >= .65
                wick = next((pair for pair in _column_runs(dense, gap=0) if pair[0] <= x < pair[1]), None)
                if wick is None or wick[1] - wick[0] > max(4, width * .35):
                    continue
                body = []
                for y in range(top + 1, bottom - 1):
                    for a, b in _column_runs(soft[y], gap=0):
                        if not max(3, width * .3) <= b - a <= width * 1.3:
                            continue
                        side = np.flatnonzero(strict[y, a:b]) + a
                        side = side[(side < wick[0]) | (side >= wick[1])]
                        if not len(side):
                            continue
                        gap_left, gap_right = (wick[1], a) if a >= wick[1] else (b, wick[0])
                        if gap_right - gap_left > max(2, width * .3):
                            continue
                        bridge = local[y, gap_left:gap_right]
                        if len(bridge) and np.any(abs(bridge.mean(axis=1) - background) < 25):
                            continue
                        body.append((y, a, b))
                if not body or body[-1][0] - body[0][0] > max(1, int(width / 7)):
                    continue
                body_y = (body[0][0] + body[-1][0]) / 2
                return (left + (wick[0] + wick[1] - 1) / 2,
                        left + min(wick[0], min(row[1] for row in body)),
                        left + max(wick[1], max(row[2] for row in body)),
                        top, bottom - 1, body_y, body_y, index == 0)
    return None



def _main_y_band(mask: np.ndarray, centers: Sequence[float],
                 allow_partial: bool = False) -> tuple[int, int]:
    """Select the primary coloured panel, preserving a full-height crop.

    Unlike a fixed ``0.88 * height`` cutoff this uses gaps and span in the
    detected candle columns, so charts whose main panel reaches the bottom are
    retained while a detached volume panel is ignored.
    """
    h, w = mask.shape
    if not centers:
        return 0, h
    # Include a small neighbourhood around each centre for wick evidence.
    step = np.median(np.diff(centers)) if len(centers) > 1 else max(4.0, w / 20)
    radius = max(1, int(round(float(step) * 0.48)))
    columns = np.zeros(w, dtype=bool)
    for center in centers:
        x = int(round(center))
        columns[max(0, x - radius) : min(w, x + radius + 1)] = True
    row_active = np.any(mask[:, columns], axis=1)
    bands = _column_runs(row_active)
    if not bands:
        return 0, h
    # Volume repeats existing x columns. A gapped price candle can instead
    # occupy a detached y band at a new x column, and must not be discarded.
    top, bottom = max(bands, key=lambda pair: (pair[1] - pair[0], int(row_active[pair[0]:pair[1]].sum())))
    main_columns = (mask[top:bottom].sum(axis=0) >= 8 if allow_partial
                    else mask[top:bottom].any(axis=0))
    for first, last in bands:
        if allow_partial and last - first < 24:
            continue
        band_columns = (mask[first:last].sum(axis=0) >= 8 if allow_partial
                        else mask[first:last].any(axis=0))
        xs = np.flatnonzero(band_columns)
        # A title stretches horizontally; a detached price candle/group has
        # vertical structure. Do not attach coloured titles above narrow bars.
        if (len(xs) and xs[-1] - xs[0] < (last - first) * 3
                and np.count_nonzero(band_columns & main_columns) < np.count_nonzero(band_columns) * 0.25):
            top, bottom = min(top, first), max(bottom, last)
            main_columns |= band_columns
    return top, bottom


def _wick_span(rgb: np.ndarray, mask: np.ndarray, soft_mask: np.ndarray,
               center: float, width: float, top: int, bottom: int,
               allow_achromatic: bool = False, *,
               ambiguity: list[bool] | None = None) -> tuple[int, int]:
    """Return the raw span; optionally record ambiguous painted continuations."""
    left, right = max(0, int(math.floor(center))), min(rgb.shape[1], int(math.ceil(center)) + 1)
    strict = mask[:, left:right].any(axis=1)
    soft = soft_mask[:, left:right].any(axis=1)
    # Keep weak single-pixel remnants; only fragments connected to the seed
    # through actual painted occlusions below may extend the measured wick.
    runs = _column_runs(strict | soft, gap=0)
    background = np.median(rgb[:, max(0, left - int(width)):min(rgb.shape[1], right + int(width))], axis=(0, 1))
    merged: list[tuple[int, int]] = []
    uncertain_connections = []
    for first, last in runs:
        if merged and first - merged[-1][1] <= max(3, width * 2):
            gap = rgb[merged[-1][1]:first, left:right].astype(float)
            # A background gap belongs to separate strokes, even if it is only
            # one row. A crossing MA has actual non-background pixels here.
            if len(gap) and np.all(np.any(np.max(abs(gap - background), axis=2) > 25, axis=1)):
                # A separated transverse stroke beyond the original seed is
                # not a wick merely because a painted line connects it.
                external = None if ambiguity is None else ((first, last, 1) if first > bottom else
                            (*merged[-1], -1) if merged[-1][1] <= top else None)
                uncertain = False
                if external is not None:
                    a, b, direction = external
                    broad, narrow = [], []
                    for y in range(a, b):
                        active = mask[y] | soft_mask[y]
                        xs = np.flatnonzero(active[left:right])
                        if not len(xs):
                            continue
                        l = r = left + int(xs[0])
                        while l > 0 and active[l - 1]:
                            l -= 1
                        while r + 1 < len(active) and active[r + 1]:
                            r += 1
                        if r - l + 1 > max(3, width * .4):
                            broad.append(y)
                        elif strict[y]:
                            narrow.append(y)
                    if broad:
                        edge = max(broad) if direction > 0 else min(broad)
                        uncertain = not any(direction * (y - edge) > 0 for y in narrow)
                if uncertain:
                    uncertain_connections.append((merged[-1][0], last))
                merged[-1] = (merged[-1][0], last)
                continue
        merged.append((first, last))
    connected = [(first, last) for first, last in merged if last > top and first <= bottom]
    # Only a component actually connected to this seed can make its
    # endpoint ambiguous. Other strokes elsewhere in the column are irrelevant.
    if ambiguity is not None and any(first <= a and b <= last for first, last in connected
                                     for a, b in uncertain_connections):
        ambiguity.append(True)
    top = min([top] + [first for first, _ in connected])
    bottom = max([bottom] + [last - 1 for _, last in connected])
    if allow_achromatic:
        # Chroma subsampling can erase a thin wick's hue while leaving a real
        # narrow luminance ridge. Follow only a continuous observed ridge
        # from a verified endpoint; never bridge background or guess its tip.
        radius = max(2, int(round(width * .4)))
        luminance_left = max(0, int(math.floor(center)) - radius - 3)
        luminance_right = min(rgb.shape[1], int(math.ceil(center)) + radius + 4)
        lum = rgb[:, luminance_left:luminance_right] @ np.array([.299, .587, .114])
        sample = rgb[:, left:right][mask[:, left:right]]
        if len(sample):
            colour = np.median(sample, axis=0)
            colour_direction = colour - colour.mean()
            colour_energy = max(1., float(colour_direction @ colour_direction))
            foreground_lum = np.median(sample @ np.array([.299, .587, .114]))
            background_lum = background @ np.array([.299, .587, .114])
            direction = np.sign(foreground_lum - background_lum)
            limit = max(8, int(math.ceil(width * 4)))
            for edge, step in ((top, -1), (bottom, 1)):
                endings = []
                for x in range(max(0, int(math.floor(center)) - 1), min(rgb.shape[1], int(math.ceil(center)) + 2)):
                    sides = [v for v in (x - radius, x - radius - 1, x + radius, x + radius + 1) if 0 <= v < rgb.shape[1]]
                    if len(sides) < 2:
                        continue
                    ridge = direction * (lum[:, x - luminance_left] - np.median(lum[:, np.array(sides) - luminance_left], axis=1)) >= 10
                    # Adjacent compression remnants must remain a narrow,
                    # mostly achromatic stroke rather than a coloured MA.
                    ridge &= rgb[:, x].max(axis=1).astype(float) - rgb[:, x].min(axis=1) <= 45
                    # Even a nearly grey compressed wick must retain a
                    # measured trace of its candle hue. Neutral MAs do not.
                    chroma = rgb[:, x].astype(float) - rgb[:, x].mean(axis=1)[:, None]
                    ridge &= (chroma @ colour_direction) / colour_energy >= .005
                    # A blended wick stays between its body luminance and the
                    # background. A much brighter/darker MA is not a wick tip.
                    ridge &= direction * (lum[:, x - luminance_left] - background_lum) <= abs(foreground_lum - background_lum) + 10
                    length = 0
                    for n in range(1, limit + 1):
                        y = edge + step * n
                        if not 0 <= y < len(rgb) or not ridge[y]:
                            break
                        length = n
                    if 4 <= length < limit:
                        endings.append(edge + step * length)
                if endings:
                    if step < 0:
                        top = min(endings)
                    else:
                        bottom = max(endings)
            if ambiguity is not None and not ambiguity:
                # An adjacent coloured ridge can outlast the selected ray.
                # Its ownership/tip is unproved: preserve raw geometry and
                # let the existing late guard leave this candle unknown.
                for edge, step in ((top, -1), (bottom, 1)):
                    ys = edge + step * np.arange(1, 5)
                    if min(ys) < 0 or max(ys) >= len(rgb):
                        continue
                    for x in (left - 1, right):
                        if not 0 <= x < rgb.shape[1]:
                            continue
                        sides = [v for v in (x - radius, x - radius - 1, x + radius, x + radius + 1) if 0 <= v < rgb.shape[1]]
                        if len(sides) < 2:
                            continue
                        pixels = rgb[ys, x].astype(float)
                        chroma = pixels - pixels.mean(axis=1)[:, None]
                        if not (soft_mask[ys, x].all()
                                and np.all(pixels.max(axis=1) - pixels.min(axis=1) > 45)
                                and np.all((chroma @ colour_direction) / colour_energy >= .005)
                                and np.all(direction * (lum[ys, x - luminance_left]
                                            - np.median(lum[ys[:, None], np.array(sides) - luminance_left], axis=1)) >= 10)):
                            continue
                        for y in ys:
                            active = mask[y] | soft_mask[y]
                            a = b = x
                            while a > 0 and active[a - 1] and b - a + 1 <= max(3, width * .4):
                                a -= 1
                            while b + 1 < len(active) and active[b + 1] and b - a + 1 <= max(3, width * .4):
                                b += 1
                            if b - a + 1 > max(3, width * .4):
                                break
                        else:
                            ambiguity.append(True)
                            break
                    if ambiguity:
                        break
    return top, bottom



def _short_strict_core_ambiguous(row, rgb, masks, soft_masks, band_top, background):
    """Only mark an unsupported short edge inside same-RGB transverse paint."""
    center, left, right, top, bottom, body_top, body_bottom, is_red = row
    width = right - left
    if body_bottom - body_top > max(2, width * .15):
        return False
    a, b = int(math.floor(center)), int(math.ceil(center)) + 1
    if not left < a or not b < right:
        return False
    # A separately supported AA boundary remains authoritative. Failure alone
    # supplies no veto; the whole adjacent row must also match a real cap.
    if _partial_endpoints_supported(row, rgb, masks, soft_masks, band_top,
                                    background, body_only=True):
        return False
    mask = masks[0 if is_red else 1]
    for edge, outward in ((body_top, -1), (body_bottom, 1)):
        y = int(round(edge + band_top))
        outside = y + outward
        if not 0 <= min(y, outside) or max(y, outside) >= len(rgb):
            continue
        sample = rgb[y, left:right][mask[y, left:right]]
        if len(sample) < max(3, width * .5):
            continue
        colour = np.median(sample, axis=0)
        if np.all(np.sum((rgb[outside, left:right].astype(float) - colour) ** 2,
                         axis=1) <= 25 ** 2):
            return True
        # JPEG can vary the cap colour across X. Compare each actual column
        # with its own adjacent pixel, without widening the bbox or RGB radius.
        own = soft_masks[0 if is_red else 1]
        weights = np.array([.299, .587, .114])
        direction = np.sign(float((colour - background) @ weights))
        cap_luma = direction * ((rgb[y, left:right].astype(float) - background) @ weights)
        column_distance_sq = np.sum((rgb[outside, left:right].astype(float)
                                     - rgb[y, left:right].astype(float)) ** 2, axis=1)
        if (own[y, left:right].all() and np.all(cap_luma >= 10)
                and np.all(column_distance_sq <= 25 ** 2)):
            return True
    return False


def _incomplete_hollow_body(row,rgb,masks,band_top,background):
    """Mark an ambiguous short cap; only recovery may prove complete OHLC."""
    center,left,right,top,bottom,body_top,body_bottom,is_red=row
    width=right-left
    if body_bottom-body_top>max(2,width*.15):return False
    top,bottom=int(top+band_top),int(bottom+band_top)
    strict=masks[0 if is_red else 1][top:bottom+1,left:right]
    samples=rgb[top:bottom+1,left:right][strict]
    if not len(samples):return False
    colour=np.median(samples,axis=0);direction=colour-colour.mean();energy=float(direction@direction)
    if energy<100:return False
    radius=max(4,int(math.ceil(width)))
    l=max(0,int(math.floor(center))-radius);r=min(rgb.shape[1],int(math.ceil(center))+radius+1)
    def evidence(ys):
        patch=rgb[ys,l:r].astype(float);chroma=patch-patch.mean(axis=2)[...,None]
        strength=np.sum(chroma*direction,axis=2)/energy
        residual=np.linalg.norm(chroma-strength[...,None]*direction,axis=2)
        lum=patch@np.array([.299,.587,.114]);bg_lum=background@np.array([.299,.587,.114])
        return (strength>.06)&(residual<=6+.3*strength*math.sqrt(energy))&(abs(lum-bg_lum)>30)
    lx=np.arange(l,int(math.floor(center))-max(1,int(math.ceil(width*.25)))+1)-l
    rx=np.arange(int(math.ceil(center))+max(1,int(math.ceil(width*.25))),r)-l
    # Exclude the central wick; require two parallel walls with candle chroma.
    if not len(lx) or not len(rx):return False
    # A completely observed short rectangle can prove that a near-cap-only
    # reading is ambiguous. Unlike long-wall recovery, permit no wall gaps;
    # this evidence can only leave the original row empty, never recover OHLC.
    for near in range(max(0,int(round(body_top+band_top))-1),
                      min(len(rgb),int(round(body_bottom+band_top))+2)):
        for dy in (-1,1):
            for length in range(1,8):
                far=near+dy*length
                if not 0<=far+dy<len(rgb) or not 0<=near-dy<len(rgb):continue
                first,last=sorted((near,far))
                ys=np.arange(first,last+1);walls=evidence(ys)
                ls=lx[walls[:,lx].all(axis=0)];rs=rx[walls[:,rx].all(axis=0)]
                if not len(ls) or not len(rs):continue
                caps=evidence(np.array([near,far]));outside=evidence(np.array([near-dy,far+dy]))
                for a in ls:
                    for b in rs:
                        if caps[:,a:b+1].mean(axis=1).min()<.7 or outside[:,[a,b]].any():continue
                        xc=l+(a+b)/2
                        columns=np.unique([int(math.floor(xc)),int(math.ceil(xc)),
                                           int(math.floor(center)),int(math.ceil(center))])
                        interior=rgb[first+2:last-1,columns].astype(float)
                        # A visible empty cross-section inside a completely
                        # closed rectangle makes the short-cap reading uncertain.
                        # It does not authorize recovery's full interior proof.
                        if (len(interior) and (np.max(abs(interior-background),axis=2)<15).all(axis=1).any()):
                            return True
    has_walls=False
    for edge,direction_y in ((int(round(body_top+band_top)),-1),(int(round(body_bottom+band_top)),1)):
        ys=edge+direction_y*np.arange(1,9)
        if ys.min()<0 or ys.max()>=len(rgb):continue
        walls=evidence(ys)
        ls=lx[walls[:,lx].sum(axis=0)>=7];rs=rx[walls[:,rx].sum(axis=0)>=7]
        if not len(ls) or not len(rs):
            # An MA may cover two near-cap wall pixels. Require twice the
            # observed wall evidence, with every gap painted rather than blank.
            ys=edge+direction_y*np.arange(1,17)
            if ys.min()<0 or ys.max()>=len(rgb):continue
            walls=evidence(ys)
            painted=np.max(abs(rgb[ys,l:r].astype(float)-background),axis=2)>25
            ls=lx[(walls[:,lx].sum(axis=0)>=14)&painted[:,lx].all(axis=0)]
            rs=rx[(walls[:,rx].sum(axis=0)>=14)&painted[:,rx].all(axis=0)]
            # Recovery still needs the actual far cap and empty interior;
            # wall evidence alone can only mark the short reading uncertain.
            if len(ls) and len(rs):
                if _recover_hollow_body(row,rgb,masks,band_top,background,proof_only=True) is True:
                    return True
                caps=evidence(np.arange(max(0,int(round(body_top+band_top))-1),
                                        min(len(rgb),int(round(body_bottom+band_top))+2)))
                # Without a verified far cap, parallel paint meeting the
                # near cap is ambiguous: leave a hole, never infer a body.
                for a in ls:
                    for b in rs:
                        if caps[:,a:b+1].mean(axis=1).max()>=.7:return True
                return False
        if not len(ls) or not len(rs):continue
        has_walls=True
        # The two continuing borders must actually meet a horizontal cap.
        caps=evidence(np.arange(max(0,int(round(body_top+band_top))-1),
                                min(len(rgb),int(round(body_bottom+band_top))+2)))
        for a in ls:
            for b in rs:
                if caps[:,a:b+1].mean(axis=1).max()>=.7:return True
    # When the near cap is painted over, a separately observed far cap plus
    # connected walls and an empty interior can prove this is not a doji.
    if has_walls:
        return _recover_hollow_body(row,rgb,masks,band_top,background,proof_only=True) is True
    # Both wall fragments can be split by the same painted MA. Require
    # observed strokes on both sides of that crossing, never bridge blank.
    for dy in (-1,1):
        for cap in range(max(0,int(round(body_top+band_top))-1),
                         min(len(rgb),int(round(body_bottom+band_top))+2)):
            ys=cap+dy*np.arange(1,17)
            if ys.min()<0 or ys.max()>=len(rgb):continue
            walls=evidence(ys);cap_pixels=evidence(np.array([cap]))[0]
            painted=np.max(abs(rgb[ys,l:r].astype(float)-background),axis=2)>25
            seeds={}
            for x in np.r_[lx,rx]:
                stroke=walls[:,x]
                first=int(np.flatnonzero(~stroke)[0]) if not stroke.all() else len(stroke)
                if first<2 or first==len(stroke):continue
                end=first
                while end<len(stroke) and not stroke[end] and painted[end,x]:end+=1
                if not 1<=end-first<=max(3,width*.3):continue
                resumed=end
                while resumed<len(stroke) and stroke[resumed]:resumed+=1
                if resumed-end>=4:seeds[x]=(first,end,resumed)
            for a in lx:
                if a not in seeds:continue
                for b in rx:
                    if b not in seeds:continue
                    sa,sb=seeds[a],seeds[b]
                    if max(sa[0],sb[0])>=min(sa[1],sb[1]):continue
                    if not cap_pixels[a] or not cap_pixels[b] or cap_pixels[a:b+1].mean()<.7:continue
                    # This is uncertainty evidence only. A central painted
                    # stroke cannot authorize invented long-body OHLC.
                    return True
    # Two observed transverse caps and a real empty cross-section can also
    # make a short reading ambiguous when each wall crosses a painted MA at
    # a different height. This is only a veto; complete recovery still needs
    # its unchanged long-wall and ALL-RGB interior proof.
    for near in range(max(0,int(round(body_top+band_top))-1),
                      min(len(rgb),int(round(body_bottom+band_top))+2)):
        for dy in (-1,1):
            for length in range(1,17):
                far=near+dy*length
                if not 0<=far+dy<len(rgb) or not 0<=near-dy<len(rgb):continue
                first,last=sorted((near,far));ys=np.arange(first,last+1)
                walls=evidence(ys)
                painted=np.max(abs(rgb[ys,l:r].astype(float)-background),axis=2)>25
                caps=evidence(np.array([near,far]))
                outside=evidence(np.array([near-dy,far+dy]))
                for a in lx:
                    for b in rx:
                        if caps[:,a:b+1].mean(axis=1).min()<.7 or outside[:,[a,b]].any():continue
                        supported=True
                        for x in (a,b):
                            stroke=walls[:,x]
                            if (not painted[:,x].all()
                                    or not any(z-u>=4 for u,z in _column_runs(stroke,gap=0))
                                    or any(z-u>max(3,width*.3) for u,z in _column_runs(~stroke,gap=0))):
                                supported=False;break
                        if not supported:continue
                        xc=l+(a+b)/2
                        columns=np.unique([int(math.floor(xc)),int(math.ceil(xc)),
                                           int(math.floor(center)),int(math.ceil(center))])
                        interior=rgb[first+2:last-1,columns].astype(float)
                        if (len(interior) and (np.max(abs(interior-background),axis=2)<15).all(axis=1).any()):
                            return True
    return False


def _recover_hollow_body(row,rgb,masks,band_top,background,proof_only=False, *, ambiguity=None, body_only=False):
    center,left,right,top,bottom,bt,bb,red=row;width=right-left
    if bb-bt>max(2,width*.15):return None
    top,bottom=int(top+band_top),int(bottom+band_top);bt,bb=int(round(bt+band_top)),int(round(bb+band_top))
    samples=rgb[top:bottom+1,left:right][masks[0 if red else 1][top:bottom+1,left:right]]
    if not len(samples):return None
    colour=np.median(samples,axis=0);direction=colour-colour.mean();energy=float(direction@direction)
    if energy<100:return None
    radius=max(4,int(math.ceil(width)));l=max(0,int(math.floor(center))-radius);r=min(rgb.shape[1],int(math.ceil(center))+radius+1)
    patch=rgb[:,l:r].astype(float);chroma=patch-patch.mean(axis=2)[...,None];strength=np.sum(chroma*direction,axis=2)/energy
    residual=np.linalg.norm(chroma-strength[...,None]*direction,axis=2)
    lum=patch@np.array([.299,.587,.114]);bg_lum=background@np.array([.299,.587,.114])
    evidence=(strength>.06)&(residual<=6+.3*strength*math.sqrt(energy))&(abs(lum-bg_lum)>30)
    painted=np.max(abs(patch-background),axis=2)>25
    lx=np.arange(l,int(math.floor(center))-max(1,int(math.ceil(width*.25)))+1)-l
    rx=np.arange(int(math.ceil(center))+max(1,int(math.ceil(width*.25))),r)-l
    candidates=[]
    for edge,dy in ((bt,-1),(bb,1)):
        ys=edge+dy*np.arange(1,9)
        if ys.min()<0 or ys.max()>=len(rgb):continue
        ls=lx[evidence[np.ix_(ys,lx)].sum(axis=0)>=7];rs=rx[evidence[np.ix_(ys,rx)].sum(axis=0)>=7]
        if not len(ls) or not len(rs):
            # Corroborate a longer wall across a painted near-cap MA crossing.
            ys=edge+dy*np.arange(1,17)
            if ys.min()<0 or ys.max()>=len(rgb):continue
            ls=lx[(evidence[np.ix_(ys,lx)].sum(axis=0)>=14)&painted[np.ix_(ys,lx)].all(axis=0)]
            rs=rx[(evidence[np.ix_(ys,rx)].sum(axis=0)>=14)&painted[np.ix_(ys,rx)].all(axis=0)]
        for a in ls:
            for b in rs:
                if not proof_only and evidence[bt:bb+1,a:b+1].mean(axis=1).max()<.7:continue
                # Fixed observed walls may cross painted MAs; a background
                # break ends that wall and never gets interpolated through.
                y=edge;last_colour=edge;occluded=0
                while 0<=y+dy<len(rgb):
                    yy=y+dy
                    if (evidence[yy,a] or evidence[yy,b]) and painted[yy,a] and painted[yy,b]:
                        last_colour=yy;occluded=0
                    elif painted[yy,a] and painted[yy,b] and occluded<max(3,width*.3):
                        occluded+=1
                    else:break
                    y=yy
                end=last_colour
                cap_rows=[yy for yy in range(max(0,end-2),min(len(rgb),end+3))
                          if (yy-edge)*dy>=8 and evidence[yy,a:b+1].mean()>=.7]
                if not cap_rows:continue
                opposite=max(cap_rows) if dy>0 else min(cap_rows)
                # Both borders must terminate at the same observed cap.
                outside=opposite+dy
                if not 0<=outside<len(rgb):continue
                if evidence[outside,a] or evidence[outside,b]:continue
                body_top,body_bottom=(bt,opposite) if dy>0 else (opposite,bb)
                xc=l+(a+b)/2
                columns=np.unique([int(math.floor(xc))-l,int(math.ceil(xc))-l,
                                   int(math.floor(center))-l,int(math.ceil(center))-l])
                # A hollow body has background inside; a genuine doji's long
                # central wick or a solid body must never become that body.
                interior=rgb[body_top+2:body_bottom-1,l+columns].astype(float)
                if not len(interior) or (np.max(abs(interior-background),axis=2)<15).all(axis=1).mean()<.55:continue
                # Proof-only mode never returns unverified OHLC. It only
                # rejects a short cap when the visible far cap proves a body.
                if proof_only:return True
                if body_only:
                    # Body proof is complete; raw wick coordinates locate only
                    # the row. The body caller must leave all H/L fields null.
                    value=(xc,l+a,l+b+1,top-band_top,bottom-band_top,body_top-band_top,body_bottom-band_top,red)
                    score=(abs(xc-center),-(body_bottom-body_top),-(b-a))
                    candidates.append((score,value,False))
                    continue
                local_mask=np.zeros(rgb.shape[:2],bool);local_mask[:,l:r]=evidence
                wick_ambiguity=[] if ambiguity is not None else None
                hi,lo=_wick_span(rgb,local_mask,local_mask,xc,b-a+1,body_top,body_bottom,
                                 ambiguity=wick_ambiguity)
                ca,cb=int(math.floor(xc)),int(math.ceil(xc))+1
                if not local_mask[hi,ca:cb].any() or not local_mask[lo,ca:cb].any():continue
                if hi<=0 or lo+1>=len(rgb):continue
                # Actual outside-tip background and a narrow transverse tip
                # prevent a same-colour MA from supplying a false endpoint.
                if any(np.max(abs(rgb[y,ca:cb].astype(float)-background))>60 for y in (hi-1,lo+1)):continue
                if any(y not in (body_top,body_bottom) and local_mask[y,l:r].sum()>max(3,(b-a+1)*.4) for y in (hi,lo)):continue
                value=(xc,l+a,l+b+1,hi-band_top,lo-band_top,body_top-band_top,body_bottom-band_top,red)
                score=(abs(xc-center),-(body_bottom-body_top),-(b-a))
                candidates.append((score,value,bool(wick_ambiguity)))
    if not candidates:return None
    candidates.sort(key=lambda item:item[:2])
    if ambiguity is not None and candidates[0][2]:ambiguity.append(True)
    return candidates[0][1]


def _recover_band_cut_hollow(row, rgb, masks, band_top, band_bottom, background, *, ambiguity, body_only=False, primary_plot=None):
    """Require API price-panel scope as well as the complete rectangle proof."""
    center, left, right, top, bottom, body_top, body_bottom, is_red = row
    mask = masks[0 if is_red else 1]
    a, b = int(math.floor(center)), int(math.ceil(center)) + 1
    for cut, cap, edge, outward in ((body_top, body_bottom, band_top, -1),
                                   (body_bottom, body_top, band_bottom - 1, 1)):
        y = int(round(cut + band_top))
        outside = y + outward
        if y != edge or not 0 <= outside < len(rgb):
            continue
        # A real full transverse cap already closes this body. A cut instead
        # has two continuing observed walls and background inside the body.
        if mask[y, left:right].sum() >= max(3, (right - left) * .7):
            continue
        if not (mask[y, [left, right - 1]].all() and mask[outside, [left, right - 1]].all()):
            continue
        if np.max(abs(rgb[y, a:b].astype(float) - background)) >= 15:
            continue
        # A painted crossing could also hide two separate panel caps. Pixels
        # alone cannot assign the continued rectangle to the price panel.
        if primary_plot is None:
            return None, True
        seed = (*row[:5], cap, cap, is_red)
        restored = _recover_hollow_body(seed, rgb, masks, band_top, background, ambiguity=ambiguity, body_only=body_only)
        if restored is not None:
            plot_left, plot_top, plot_right, plot_bottom = primary_plot
            ends = restored[5:7] if body_only else restored[3:7]
            if not (plot_left <= restored[0] <= plot_right and
                    plot_left <= restored[1] and restored[2] - 1 <= plot_right and
                    all(plot_top <= value + band_top <= plot_bottom for value in ends)):
                restored = None
        return restored, True
    return None, False


def _soft_filled_body_proposal(row, masks, soft_masks, band_top):
    """Propose observed body edges; callers must prove both real boundaries."""
    center,left,right,top,bottom,body_top,body_bottom,is_red=row
    width=right-left
    # A short cap/cross has different evidence; a broad compressed wick must
    # never expand it into a long filled body.
    if body_bottom-body_top<=max(2,width*.15):return None
    top,bottom,body_top,body_bottom=[int(round(y+band_top)) for y in (top,bottom,body_top,body_bottom)]
    mask,soft=masks[0 if is_red else 1],soft_masks[0 if is_red else 1]
    if any(mask[y,left:right].sum()<max(3,width*.5) for y in (body_top,body_bottom)):return None
    a,b=int(math.floor(center)),int(math.ceil(center))+1
    wide=(soft[:,left:right].sum(axis=1)>=max(3,width*.45))&soft[:,a:b].all(axis=1)
    if not wide[body_top:body_bottom+1].all():return None
    first,last=body_top,body_bottom
    while first>top and wide[first-1]:first-=1
    while last<bottom and wide[last+1]:last+=1
    # The existing endpoint proof searches within two pixels for antialiasing.
    if max(body_top-first,last-body_bottom)<=2:return None
    return (*row[:5],first-band_top,last-band_top,is_red)


def _record_grid_provenance(out, method, grid, origin, step, slots, xs, *, unique=False):
    if out is None:
        return
    first = int(slots[0])
    out.clear()
    out.update(kind="supported_candle_layout_v1", method=method,
               selection_guarantee=("unique_max_supported_signature_in_existing_finite_enumeration" if unique
                                    else "supported_regular_layout_no_uniqueness_proof"),
               origin_px=float(origin + step * first), step_px=float(step), length=len(grid),
               slot_to_anchor_x_px=[None if row is None else float(row[0]) for row in grid],
               fit_anchor_slots=[int(slot - first) for slot in slots],
               fit_anchor_x_px=[float(x) for x in xs],
               fit_first_last_anchor_x_px=[float(xs[0]), float(xs[-1])])


def _partial_candle_grid(measured: Sequence[tuple], typical_width: float,
                         spacing: float | None = None, *, provenance=None) -> list[tuple | None]:
    """Keep measured bars on an evidenced regular grid; holes are empty slots."""
    centers = np.array([row[0] for row in measured])
    spacing = float(np.median(np.diff(centers))) if spacing is None else spacing
    if spacing < typical_width:
        raise ValueError("没有足够可靠的蜡烛间距，无法保留缺失位置")
    # A close pair has no unambiguous slot. Exclude both from grid fitting,
    # rather than counting a coloured MA fragment as an additional candle.
    close = np.flatnonzero(np.diff(centers) < spacing * .65)
    anchors = np.ones(len(centers), dtype=bool)
    anchors[close] = False
    anchors[close + 1] = False
    xs = centers[anchors]
    if len(xs) < _MIN_CANDLES:
        raise ValueError("可核实的规则蜡烛位置不足")
    slots = np.r_[0, np.cumsum(np.rint(np.diff(xs) / spacing).astype(int))]
    for _ in range(3):
        step, origin = np.polyfit(slots, xs, 1)
        tolerance = max(1.5, min(2., step * .12))
        keep = abs(xs - (origin + step * slots)) <= tolerance
        if np.all(keep):
            break
        xs, slots = xs[keep], slots[keep]
        if len(xs) < _MIN_CANDLES:
            raise ValueError("可核实的规则蜡烛位置不足")
    if (step < typical_width or len(xs) < len(measured) * .6
            or np.count_nonzero(np.diff(slots) == 1) < 4):
        raise ValueError("无法从可见蜡烛可靠确定缺失位置")
    # Bound the sequence by observed positions, never extrapolate the edges.
    first, last = int(slots[0]), int(slots[-1])
    if not _MIN_CANDLES <= last - first + 1 <= _MAX_CANDLES:
        raise ValueError(f"可核实的蜡烛范围必须为8至{_MAX_CANDLES}个位置")
    grid: list[tuple | None] = [None] * (last - first + 1)
    for row, center in zip(measured, centers):
        slot = int(round((center - origin) / step))
        if (first <= slot <= last and abs(center - (origin + step * slot)) <= tolerance
                and center in xs):
            grid[slot - first] = row
    _record_grid_provenance(provenance, "median_gap_fit" if spacing == float(np.median(np.diff(centers)))
                            else "observed_adjacent_gap_retry", grid, origin, step, slots, xs)
    return grid


def _retry_partial_candle_grid_local(measured, typical_width, rgb, masks, soft_masks, band_top, background, *, provenance=None):
    """Retry a failed grid only at a repeatedly observed adjacent spacing."""
    steps = np.diff([row[0] for row in measured])
    candidates = steps[steps >= typical_width]
    if not len(candidates):
        raise ValueError("no observed spacing")
    # ponytail: quadratic vote capped at 1024 slots; bin gaps if retry traffic grows.
    support = [np.count_nonzero(abs(steps - step) <= max(1.5, min(2., step * .12)))
               for step in candidates]
    peak = float(candidates[int(np.argmax(support))])
    group = steps[abs(steps - peak) <= max(1.5, min(2., peak * .12))]
    spacing = float(np.median(group))
    if len(group) < 4 or abs(spacing - np.median(steps)) < .5:
        raise ValueError("no distinct observed spacing")
    grid = _partial_candle_grid(measured, typical_width, spacing, provenance=provenance)
    # The normal grid/spacing gates remain unchanged. Newly admitted rows
    # also need an actual cap boundary and foreground contrast at both tips.
    return [row if row is not None and _partial_endpoints_supported(
        row, rgb, masks, soft_masks, band_top, background) else None for row in grid]


def _retry_partial_candle_grid(measured, typical_width, rgb, masks, soft_masks, band_top, background, *, provenance=None):
    attempt = {} if provenance is not None else None
    try:
        grid = _retry_partial_candle_grid_local(measured, typical_width, rgb, masks, soft_masks, band_top, background,
                                               provenance=attempt)
        if not _clear_rows_fit_grid(measured, grid, rgb, masks, soft_masks, band_top, background):
            raise ValueError("可见完整蜡烛与当前间距不一致，无法可靠保留时间空缺")
        if provenance is not None:
            provenance.update(attempt)
        return grid
    except ValueError as original:
        try:
            return _global_partial_candle_grid(measured, typical_width, rgb, masks, soft_masks, band_top, background,
                                                provenance=provenance)
        except ValueError:
            raise original


def _row_supports_grid_center(row, x, tolerance, masks, soft_masks, band_top):
    if abs(row[0] - x) <= tolerance or row[1] <= x <= row[2] - 1:
        return True
    # A compressed measurement can retain only a hollow body's right/left
    # wall. Its actual connected horizontal caps still span its real slot.
    # Read those original pixels rather than enlarging the measured bbox.
    column = int(math.floor(x + .5))
    anchor = min(row[2] - 1, max(row[1], int(round(row[0]))))
    a, b = sorted((column, anchor))
    index = 0 if row[-1] else 1
    mask, soft = masks[index], soft_masks[index]
    if a < 0 or b >= mask.shape[1]:
        return False
    for edge in (row[5], row[6]):
        y = int(round(edge + band_top))
        if not 0 <= y < len(mask) or not (mask[y, a:b + 1] | soft[y, a:b + 1]).all():
            return False
    return True


def _clear_rows_fit_grid(measured, grid, rgb, masks, soft_masks, band_top, background):
    observed = [(slot, row[0]) for slot, row in enumerate(grid) if row is not None]
    if len(observed) < _MIN_CANDLES:
        return False
    slots, xs = np.array(observed).T
    step, origin = np.polyfit(slots, xs, 1)
    tolerance = max(1.5, min(2., step * .12))
    close = np.flatnonzero(np.diff([row[0] for row in measured]) < step * .65)
    anchors = np.ones(len(measured), dtype=bool)
    anchors[close] = False
    anchors[close + 1] = False
    occupied = set()
    for index, row in enumerate(measured):
        # This proof reads raw measured pixel caps/tips, independently of the
        # proposed grid, and includes bodies omitted by that proposed grid.
        if not anchors[index] or not (_partial_endpoints_supported(row, rgb, masks, soft_masks, band_top, background)
                and _partial_bar_supported(row, rgb, masks, soft_masks, band_top, background)):
            continue
        slot = int(round((row[0] - origin) / step))
        x = origin + step * slot
        if not (0 <= slot < len(grid) and slot not in occupied
                and _row_supports_grid_center(row, x, tolerance, masks, soft_masks, band_top)):
            return False
        occupied.add(slot)
    return True


def _global_partial_candle_grid(measured, typical_width, rgb, masks, soft_masks, band_top, background, *, body_only=False, recovered_body_caps=(), strict_body_edges=False, provenance=None):
    """Recover a unique global phase when quantized gap rounding lost slots."""
    centers = np.array([row[0] for row in measured])
    gaps = np.diff(centers)
    candidates = gaps[gaps >= typical_width]
    if not len(candidates):
        raise ValueError("no observed spacing")
    support = [np.count_nonzero(abs(gaps - step) <= max(1.5, min(2., step * .12))) for step in candidates]
    peak = float(candidates[int(np.argmax(support))])
    if max(support) < 4:
        raise ValueError("insufficient direct spacing evidence")
    close = np.flatnonzero(gaps < peak * .65)
    anchors = np.ones(len(centers), dtype=bool)
    anchors[close] = False
    anchors[close + 1] = False
    original_xs, original_ids = centers[anchors], np.flatnonzero(anchors)
    if len(original_xs) < _MIN_CANDLES:
        raise ValueError("insufficient anchors")
    radius = max(1.5, min(2., peak * .12))
    low, high = max(typical_width, peak - radius), peak + radius
    span = original_xs[-1] - original_xs[0]
    supported = np.array([_partial_endpoints_supported(row, rgb, masks, soft_masks, band_top, background, body_only=body_only)
                          and _partial_bar_supported(row, rgb, masks, soft_masks, band_top, background,
                              verified_body_caps=body_only and row in recovered_body_caps, body_only=body_only,
                              strict_body_edges=strict_body_edges)
                          and (not strict_body_edges or row[6] - row[5] > max(2, (row[2] - row[1]) * .15))
                          for row in measured])
    supported &= anchors
    if np.count_nonzero(supported) < _MIN_CANDLES:
        raise ValueError("insufficient pixel-supported complete bodies")
    best, signature, ambiguous = None, None, False
    conflicting_support = []
    for distance in range(max(1, int(math.ceil(span / high))), min(_MAX_CANDLES - 1, int(math.floor(span / low))) + 1):
        xs, ids = original_xs.copy(), original_ids.copy()
        slots = np.rint((xs - xs[0]) / (span / distance)).astype(int)
        if np.any(np.diff(slots) < 1):
            continue
        for _ in range(3):
            step, origin = np.polyfit(slots, xs, 1)
            updated = np.rint((xs - origin) / step).astype(int)
            if np.any(np.diff(updated) < 1) or np.array_equal(updated, slots):
                break
            slots = updated
        for _ in range(3):
            step, origin = np.polyfit(slots, xs, 1)
            tolerance = max(1.5, min(2., step * .12))
            keep = abs(xs - (origin + step * slots)) <= tolerance
            if np.all(keep):
                break
            xs, slots, ids = xs[keep], slots[keep], ids[keep]
            if len(xs) < _MIN_CANDLES:
                break
        direct = ((np.diff(slots) == 1)
                  & (abs(np.diff(xs) - step) <= max(.5, min(2., step * .12))))
        if (len(xs) < _MIN_CANDLES or len(xs) < len(measured) * .6 or not low <= step <= high
                or np.count_nonzero(direct) < 4
                or not _MIN_CANDLES <= slots[-1] - slots[0] + 1 <= _MAX_CANDLES):
            continue
        # A clear, complete body contradicting this lattice is not an outlier
        # to discard just to make a candidate phase win.
        all_slots = np.rint((centers - origin) / step).astype(int)
        grid_xs = origin + step * all_slots
        clear_on_grid = np.array([not supported[index] or _row_supports_grid_center(
            row, x, tolerance, masks, soft_masks, band_top)
            for index, (row, x) in enumerate(zip(measured, grid_xs))])
        clear_on_grid &= (all_slots >= slots[0]) & (all_slots <= slots[-1])
        if (np.any(supported & ~clear_on_grid)
                or len(np.unique(all_slots[supported])) != np.count_nonzero(supported)):
            if body_only:
                conflicting_support.append((len(xs), int(np.count_nonzero(supported[ids]))))
            continue
        current = (tuple(ids), tuple(slots - slots[0]))
        if best is None or len(xs) > len(best[0]):
            best, signature, ambiguous = (xs, slots, ids, origin, step), current, False
        elif len(xs) == len(best[0]) and current != signature:
            ambiguous = True
    if best is None or ambiguous:
        raise ValueError("no unique supported global phase")
    xs, slots, ids, origin, step = best
    if body_only:
        bodies = int(np.count_nonzero(supported[ids]))
        # A conflicting layout supported by at least as many measured centers
        # and bodies cannot be made certain by choosing a weaker fallback.
        if any(raw >= len(xs) and count >= bodies and (raw > len(xs) or count > bodies)
               for raw, count in conflicting_support):
            raise ValueError("实体证据与时间布局存在冲突，无法核实唯一时间轴")
    grid = [None] * int(slots[-1] - slots[0] + 1)
    for index, slot in zip(ids, slots):
        if supported[index]:
            grid[int(slot - slots[0])] = measured[index]
    _record_grid_provenance(provenance, "global_finite_phase_enumeration", grid, origin, step, slots, xs, unique=True)
    return grid



def _partial_endpoints_supported(row, rgb, masks, soft_masks, band_top, background, *, body_only=False, foreground_caps=False, cap_neighbors=()):
    center, left, right, top, bottom, body_top, body_bottom, is_red = row
    mask, soft = masks[0 if is_red else 1], soft_masks[0 if is_red else 1]
    weights = np.array([.299, .587, .114])
    background_lum = float(background @ weights)
    ys = slice(int(round(body_top + band_top)), int(round(body_bottom + band_top)) + 1)
    sample = rgb[ys, left:right][mask[ys, left:right]]
    if not len(sample):
        return False
    direction = np.sign(float(np.median(sample @ weights)) - background_lum)
    a, b = int(math.floor(center)), int(math.ceil(center)) + 1
    for y in (() if body_only else (int(top + band_top), int(bottom + band_top))):
        # A JPEG chroma halo can be green/red while as dark as background;
        # a real compressed wick still needs visible foreground luminance.
        if np.max(direction * (rgb[y, a:b] @ weights - background_lum)) < 10:
            return False
    cap_width = max(3, (right - left) * .5)
    outside_wick = (np.arange(left, right) < a) | (np.arange(left, right) >= b)
    background_width = min(cap_width, np.count_nonzero(outside_wick))
    for edge, outward in ((body_top, -1), (body_bottom, 1)):
        for delta in range(-2, 3):
            y = int(round(edge + band_top)) + delta
            outside = y + outward
            if not 0 <= min(y, outside) or max(y, outside) >= len(rgb):
                continue
            cap = soft[y, left:right]
            if foreground_caps:
                # A transverse overlay spans the cap and every available
                # adjacent observed axis; one connected side is not proof.
                if cap_neighbors and all((0 <= math.floor(x) < left and soft[y, math.floor(x):right].all())
                       or (right <= math.ceil(x) < soft.shape[1]
                           and soft[y, left:math.ceil(x) + 1].all()) for x in cap_neighbors):
                    continue
                cap = cap & (direction * (rgb[y, left:right] @ weights - background_lum) >= 10)
            painted = np.max(abs(rgb[outside, left:right].astype(float) - background), axis=1) > 60
            # A visible transverse boundary may survive an MA over one
            # corner. Require the same minimum cap width against actual
            # outside background; a wholly painted edge remains uncertain.
            if (cap.sum() >= cap_width
                    and np.count_nonzero(cap & ~painted & outside_wick) >= background_width):
                break
        else:
            return False
    return True


def _single_cap_axis_body_ambiguous(row, rgb, masks, soft_masks, band_top, background, typical_width):
    """A continuous thick axis plus one internal side mark does not prove OC."""
    center, left, right, top, bottom, body_top, body_bottom, is_red = row
    if body_top != top or body_bottom != bottom:
        return False
    pixels = masks[0 if is_red else 1][int(top + band_top):int(bottom + band_top) + 1, left:right]
    if not pixels.size:
        return False
    runs = _column_runs(pixels.all(axis=0), gap=0)
    if len(runs) != 1:
        return False
    a, b = runs[0]
    if not left + a <= math.floor(center) <= math.ceil(center) < left + b:
        return False
    side_columns = abs(np.arange(left, right) - center) >= max(1, typical_width * .25)
    if not side_columns[a:b].any():
        return False
    left_mark = bool(pixels[:, :a].any())
    right_mark = bool(pixels[:, b:].any())
    if left_mark == right_mark:
        return False
    mark = pixels[:, :a].any(axis=1) if left_mark else pixels[:, b:].any(axis=1)
    if mark[0] or mark[-1]:
        return False
    return not _partial_endpoints_supported(row, rgb, masks, soft_masks, band_top, background, body_only=True)


def _partial_bar_supported(row: tuple, rgb: np.ndarray, masks: Sequence[np.ndarray],
                           soft_masks: Sequence[np.ndarray], band_top: int,
                           background: np.ndarray, *, verified_body_caps: bool = False, body_only=False,
                           strict_body_edges=False) -> bool:
    """Leave ambiguous body edges and painted-over wick endpoints unmeasured."""
    center, left, right, top, bottom, body_top, body_bottom, is_red = row
    mask, soft = masks[0 if is_red else 1], soft_masks[0 if is_red else 1]
    top, bottom = int(top + band_top), int(bottom + band_top)
    body_top, body_bottom = int(round(body_top + band_top)), int(round(body_bottom + band_top))
    if not verified_body_caps and any(mask[y, left:right].sum() < max(3, (right - left) * .5)
                                 for y in (body_top, body_bottom)):
        return False
    a, b = int(math.floor(center)), int(math.ceil(center)) + 1
    if not body_only and any(not (mask | soft)[y, a:b].any() for y in (top, bottom)):
        return False
    sides = abs(np.arange(left, right) - center) >= max(1, (right - left) * .25)
    # The additional JPEG palette has weaker edge evidence: short caps and
    # foreign paint even at the centre cannot authorize a filled body.
    if strict_body_edges:
        sides = np.ones(right - left, dtype=bool)
    neighbors = tuple((y, sides) for d in ((1, 2) if strict_body_edges else (1,))
                      for y in (body_top - d, body_bottom + d))
    if not body_only:
        neighbors += ((top - 1, ~sides), (bottom + 1, ~sides))
    for y, columns in neighbors:
        if not 0 <= y < len(mask):
            return False
        foreign = (np.max(abs(rgb[y, left:right].astype(float) - background), axis=1) > 60) & ~soft[y, left:right]
        if np.any(foreign & columns):
            return False
    return True


def extract_candles(
    image_bytes: bytes,
    crop: Sequence[float] | None = None,
    up_color: str = "red",
    candle_colors: dict[str, str] | None = None,
    allow_partial: bool = False,
    body_only: bool = False,
    palette_neighbours: bool = False,
    primary_plot_bounds: Sequence[float] | None = None,
    grid_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract coloured candlesticks from a chart screenshot.

    Coordinates and ``bounds`` are normalized to the original image.  Price
    values are relative screen values (larger means higher on the chart); this
    is deliberate because a screenshot has no reliable price axis calibration.
    """
    # Optional server-internal side channel; never supplies extraction authority.
    if grid_provenance is not None:
        grid_provenance.clear()
    try:
        with _screenshot_image(image_bytes) as image:
            width, height = image.size
            if width < 8 or height < 8:
                return _error_result(width, height, "image is too small")
            box = _crop_box(crop, width, height)
            x0, y0, x1, y1 = box
            rgb = np.asarray(image)[y0:y1, x0:x1]
    except (OSError, ValueError, TypeError) as exc:
        return _error_result(message=f"unable to decode image: {exc}")

    # This semantic scope is supplied only after the API locates the price
    # panel. Keep it separate from extraction crops and their edge padding.
    primary_plot = None
    if isinstance(primary_plot_bounds, (list, tuple)) and len(primary_plot_bounds) == 4:
        try:
            if any(isinstance(v, bool) for v in primary_plot_bounds):
                raise ValueError("boolean plot coordinate")
            p = tuple(map(float, primary_plot_bounds))
            if all(math.isfinite(v) and 0 <= v <= 1 for v in p) and p[0] < p[2] and p[1] < p[3]:
                primary_plot = (p[0] * width - x0, p[1] * height - y0,
                                p[2] * width - x0, p[3] * height - y0)
        except (TypeError, ValueError, OverflowError):
            pass
    warnings: list[str] = []
    if str(up_color).lower() not in {"red", "green"}:
        warnings.append("up_color must be red or green; using red")
        up_color = "red"
    else:
        up_color = str(up_color).lower()

    try:
        red, green = _colour_masks(rgb, candle_colors, palette_neighbours=palette_neighbours)
    except (TypeError, ValueError, AttributeError) as exc:
        return _error_result(width, height, str(exc))
    crop_height, crop_width = red.shape
    masks = (red, green)
    soft_masks = _colour_masks(rgb, candle_colors, antialias=True, palette_neighbours=palette_neighbours)
    palette_scattered = False
    for mask in masks:
        _, colour_counts = np.unique(rgb[mask], axis=0, return_counts=True)
        if len(colour_counts) and colour_counts.max() < colour_counts.sum() * .9:
            palette_scattered = True
    cores = []
    for mask in masks:
        # Blended MA crossings can contain one or two pixels matching a candle
        # colour. They locate no stroke, but remain available for measurement
        # beside a genuine candle (for example a half-occluded doji).
        padded = np.pad(mask, 1)
        neighbours = sum(padded[dy:dy + crop_height, dx:dx + crop_width].astype(np.uint8)
                         for dy in range(3) for dx in range(3))
        core = mask & (neighbours >= 3)
        # A blended MA can also leave a short horizontal island. Remove only
        # disconnected islands too small to contain a candle stroke; keep the
        # original mask for recovering occluded body fragments below.
        unseen = core.copy()
        for y, x in zip(*np.nonzero(core)):
            if not unseen[y, x]:
                continue
            component = [(int(y), int(x))]
            unseen[y, x] = False
            for cy, cx in component:
                for ny in range(max(0, cy - 1), min(crop_height, cy + 2)):
                    for nx in range(max(0, cx - 1), min(crop_width, cx + 2)):
                        if unseen[ny, nx]:
                            unseen[ny, nx] = False
                            component.append((ny, nx))
            if len(component) < 5:
                for cy, cx in component:
                    core[cy, cx] = False
        cores.append(core)
    widths = [b - a for core in cores for a, b in _column_runs(core.any(axis=0), gap=0) if b - a >= 3]
    if not widths:
        return _error_result(width, height, "无法可靠分离蜡烛实体和均线，请框选清晰的主图区域后重试")
    join_gap = min(2, int(np.median(widths) // 6))
    candidates = [(a, b, index) for index, core in enumerate(cores)
                  for a, b in _column_runs(core.any(axis=0), gap=join_gap)]
    centers = sorted((a + b - 1) / 2 for a, b, _ in candidates)
    band_top, band_bottom = _main_y_band(cores[0] | cores[1], centers, allow_partial)
    width_hint = float(np.median(widths))
    spacing_hint = float(np.median(np.diff(centers)))
    background = np.median(rgb, axis=(0, 1))
    regions = []
    separated_centers = set()
    for index, core in enumerate(cores):
        runs = []
        for left, right in _column_runs(core[band_top:band_bottom].any(axis=0), gap=join_gap):
            cuts = []
            if right - left > width_hint * 1.5:
                pixels = core[band_top:band_bottom, left:right]
                spans = np.array([int(v[-1] - v[0]) if len(v := np.flatnonzero(pixels[:, x])) else 0
                                  for x in range(right - left)])
                radius = max(1, int(round(width_hint / 2)))
                # Touching same-colour bodies can join into one wide block.
                # Split only at separately observed, narrow vertical wicks.
                peaks = np.array([value == np.max(local := spans[max(0, x - radius):x + radius + 1])
                                  and value >= np.median(local) + 4 for x, value in enumerate(spans)])
                wicks = [(a + b - 1) / 2 for a, b in _column_runs(peaks, gap=0)
                         if b - a <= max(3, width_hint * .3)]
                if len(wicks) >= 2 and np.all((np.diff(wicks) >= spacing_hint * .65)
                                              & (np.diff(wicks) <= spacing_hint * 1.4)):
                    separated_centers.update(left + wick for wick in wicks)
                    for first, last in zip(wicks[:-1], wicks[1:]):
                        positions = np.arange(int(math.ceil(first)) + 1, int(math.floor(last)))
                        valley = positions[spans[positions] == spans[positions].min()]
                        distance = abs(valley - (first + last) / 2)
                        cuts.append(left + int(valley[distance == distance.min()][-1]) + 1)
            edges = [left] + cuts + [right]
            runs.extend(zip(edges[:-1], edges[1:]))
        for left, right in runs:
            pixels = core[band_top:band_bottom, left:right]
            # A detached same-colour MA cannot enlarge this candle across a
            # real background gap. Painted occlusions remain one region.
            ink = np.max(abs(rgb[band_top:band_bottom, left:right].astype(float) - background), axis=2) > 25
            bands = _column_runs(ink.any(axis=1), gap=0)
            if len(bands) > 1:
                first, last = max(bands, key=lambda pair: int(pixels[pair[0]:pair[1]].sum()))
                others = [pixels[a:b] for a, b in bands if (a, b) != (first, last) and pixels[a:b].any()]
                # Discard only broad horizontal fragments. A second vertical
                # piece may be the real body lost during resampling.
                flat = bool(others) and all(part.sum(axis=0).max() <= 2
                        and part.any(axis=0).sum() >= max(3, (right - left) * .5) for part in others)
                side = abs(np.arange(left, right) - (left + right - 1) / 2) >= max(1, width_hint * .25)
                body = np.flatnonzero(pixels[first:last, side].any(axis=1))
                closed = len(body) and body[-1] - body[0] >= max(3, width_hint * .3)
                if closed:
                    caps = soft_masks[index][band_top + first + body[[0, -1]], left:right]
                    closed = bool(np.all(caps.sum(axis=1) >= max(3, (right - left) * .6)))
                if flat and closed:
                    pixels = pixels.copy()
                    pixels[:first] = False
                    pixels[last:] = False
            ys, _ = np.nonzero(pixels)
            if right - left < 2 or not len(ys) or ys.max() - ys.min() < 4:
                continue
            # Wick columns have the greatest vertical extent. This anchors a
            # partly hidden body to observed pixels, not an interpolated grid.
            spans = [int(v[-1] - v[0]) if len(v := np.flatnonzero(pixels[:, x])) else -1
                     for x in range(right - left)]
            wick_columns = np.flatnonzero(spans == np.max(spans))
            center = left + float((wick_columns[0] + wick_columns[-1]) / 2)
            regions.append((left, right, int(ys.min()), int(ys.max()), index, center))
    if len(regions) < _MIN_CANDLES:
        return _error_result(width, height, "无法可靠分离蜡烛实体和均线，请框选清晰的主图区域后重试")
    typical_width = float(np.median([b - a for a, b, *_ in regions]))
    measured = []
    ambiguous_wicks = set()
    unverified_band_cuts = set()
    band_recovered_body_caps = set()
    band_recovered_rows = set()
    for left, right, top, bottom, index, center in regions:
        separated = center in separated_centers
        box_center = (left + right - 1) / 2
        if not separated and right - left >= typical_width * .85:
            observed_center = center
            center = box_center
            if abs(observed_center - box_center) <= min(right - left, typical_width) * .3:
                evidence = []
                for candidate in (box_center, observed_center):
                    a, b = int(math.floor(candidate)), int(math.ceil(candidate)) + 1
                    evidence.append(int(masks[index][band_top + top:band_top + bottom + 1, a:b].any(axis=1).sum()))
                # A one-column box ray cannot disprove an observed two-column
                # axis by counting their shared pixels a second time. Require
                # both adjacent core columns to reach the original region tips;
                # separated hollow walls do not supply these central columns.
                a, b = int(math.floor(observed_center)), int(math.ceil(observed_center)) + 1
                shared_axis = (b - a == 2 and box_center.is_integer() and a <= box_center < b
                               and bool(cores[index][band_top + top, a:b].all())
                               and bool(cores[index][band_top + bottom, a:b].all()))
                if shared_axis or evidence[1] >= max((bottom - top + 1) * .6,
                                      evidence[0] + max(3, (bottom - top + 1) * .2)):
                    center = observed_center
        # Recover visible side fragments around the measured wick. The y range
        # prevents an unrelated MA far above/below from becoming a long wick.
        x_left = left if separated else max(0, min(left, int(math.floor(center - typical_width / 2))))
        x_right = right if separated else min(crop_width, max(right, int(math.ceil(center + typical_width / 2 + 1))))
        wick_ambiguity = []
        high_y, low_y = _wick_span(rgb, masks[index], soft_masks[index], center,
                                 typical_width, band_top + top, band_top + bottom, palette_scattered,
                                 ambiguity=wick_ambiguity)
        y_top, y_bottom = max(-band_top, high_y - band_top), min(crop_height - band_top, low_y - band_top + 1)
        pixels = masks[index][band_top + y_top:band_top + y_bottom, x_left:x_right]
        ys, xs = np.nonzero(pixels)
        left, right = x_left + int(xs.min()), x_left + int(xs.max()) + 1
        top, bottom = y_top + int(ys.min()), y_top + int(ys.max())
        pixels = masks[index][band_top + top:band_top + bottom + 1, left:right]
        bar_width = right - left
        if not typical_width * 0.65 <= bar_width <= typical_width * 1.5:
            continue
        counts = pixels.sum(axis=1)
        side_columns = abs(np.arange(left, right) - center) >= max(1, typical_width * .25)
        body_rows = np.flatnonzero(pixels[:, side_columns].any(axis=1))
        body_width_verified = counts.max() >= max(3, bar_width * .45)
        if not body_width_verified and bottom - top < bar_width * 2 and counts.max() >= bar_width * .4:
            # Resampling can spread a short body's horizontal edge over two
            # rows. Corroborating blended pixels can verify its width, while
            # its open/close still come from the measured strict side pixels.
            soft_counts = soft_masks[index][band_top + top:band_top + bottom + 1, left:right].sum(axis=1)
            body_width_verified = bool(np.any((counts >= max(3, bar_width * .2))
                                                 & (soft_counts >= max(3, bar_width * .45))))
        if not len(body_rows) or not body_width_verified:
            continue
        occupied = np.flatnonzero(counts)
        if np.max(np.diff(occupied), initial=0) > max(12, (bottom - top) * 0.60):
            continue
        row = (center, left, right, min(top, high_y - band_top), max(bottom, low_y - band_top),
               top + int(body_rows.min()), top + int(body_rows.max()), index == 0)
        restored, band_cut = _recover_band_cut_hollow(row, rgb, masks, band_top, band_bottom, background,
                                                     ambiguity=wick_ambiguity, body_only=body_only, primary_plot=primary_plot)
        if restored is not None:
            row = restored
            band_recovered_rows.add(row)
            if body_only:
                band_recovered_body_caps.add(row)
        elif band_cut:
            unverified_band_cuts.add(row)
        measured.append(row)
        if wick_ambiguity:
            ambiguous_wicks.add(row)
    measured.sort()
    centers = np.array([row[0] for row in measured])
    if len(centers) < _MIN_CANDLES:
        return _error_result(width, height, "可验证的蜡烛实体不足，请放大截图或缩小框选范围")
    spacing = float(np.median(np.diff(centers)))
    steps = np.diff(centers)
    # Only inspect a single missing internal grid position, with real candle
    # neighbours on both sides. Empty/occluded positions still fail below.
    recovered = []
    for first, last, step in zip(centers[:-1], centers[1:], steps):
        if 1.6 * spacing <= step <= 2.4 * spacing:
            doji = _grid_doji(rgb[band_top:band_bottom],
                              [mask[band_top:band_bottom] for mask in masks],
                              float((first + last) / 2), typical_width, spacing,
                              [mask[band_top:band_bottom] for mask in soft_masks])
            if doji is not None:
                wick_ambiguity = []
                # Recovered coloured crosses need the same connected-wick
                # measurement as initial bodies; do not stop at an MA gap.
                index = 0 if doji[-1] else 1
                a, b = int(math.floor(doji[0])), int(math.ceil(doji[0])) + 1
                painted = masks[index][band_top + doji[3]:band_top + doji[4] + 1, a:b]
                if painted.any(axis=1).mean() >= .4:
                    high, low = _wick_span(rgb, masks[index], soft_masks[index], doji[0],
                                           typical_width, band_top + doji[3], band_top + doji[4], palette_scattered,
                                           ambiguity=wick_ambiguity)
                    # Preserve the cross's original short-tip evidence; a
                    # substantial collinear extension identifies an occlusion.
                    high = high - band_top if band_top + doji[3] - high >= max(5, typical_width * .5) else doji[3]
                    low = low - band_top if low - band_top - doji[4] >= max(5, typical_width * .5) else doji[4]
                    doji = (*doji[:3], high, low, *doji[5:])
                recovered.append(doji)
                if wick_ambiguity:
                    ambiguous_wicks.add(doji)
    if recovered:
        measured = sorted(measured + recovered)
        centers = np.array([row[0] for row in measured])
        steps = np.diff(centers)
    recovered_bodies = set()
    recovered_body_caps = set(band_recovered_body_caps)
    uncertain_bodies = set()
    if allow_partial:
        scattered_for_recovery = False
        for mask in masks:
            _, palette_counts = np.unique(rgb[mask], axis=0, return_counts=True)
            if len(palette_counts) and palette_counts.max() < palette_counts.sum() * .9:
                scattered_for_recovery = True
        if scattered_for_recovery:
            replacements = []
            for index, row in enumerate(measured):
                neighbours = [measured[j][0] for j in (index - 1, index + 1) if 0 <= j < len(measured)]
                # A rejected panel assignment must not be promoted later by
                # the legacy short-body recovery using a different tuple.
                if row in unverified_band_cuts:
                    replacements.append(row)
                    continue
                restored = None
                recovery_ambiguity = []
                proposal = None
                if not _partial_endpoints_supported(row, rgb, masks, soft_masks, band_top, background, body_only=body_only):
                    proposal = _soft_filled_body_proposal(row, masks, soft_masks, band_top)
                if proposal is not None:
                    if (_partial_endpoints_supported(proposal, rgb, masks, soft_masks, band_top, background,
                                                    body_only=body_only, foreground_caps=True, cap_neighbors=neighbours)
                            and _partial_bar_supported(proposal, rgb, masks, soft_masks, band_top,
                                                       background, verified_body_caps=True, body_only=body_only)):
                        restored = proposal
                    else:
                        uncertain_bodies.add(row)
                elif _incomplete_hollow_body(row, rgb, masks, band_top, background):
                    restored = _recover_hollow_body(row, rgb, masks, band_top, background,
                                                    ambiguity=recovery_ambiguity, body_only=body_only)
                    if body_only and restored is not None:
                        recovered_body_caps.add(restored)
                replacements.append(restored if restored is not None else row)
                if restored is not None:
                    recovered_bodies.add(restored)
                    if row in ambiguous_wicks or recovery_ambiguity:
                        ambiguous_wicks.add(restored)
            measured = sorted(replacements)
            centers = np.array([row[0] for row in measured])
            steps = np.diff(centers)
    # Strict mode keeps the original whole-sequence gate. Partial mode may
    # retain only separately supported bars, with explicit empty grid slots.
    # A median between one-slot and two-slot gaps is not a complete grid.
    # Verify actual centers against consecutive slots before omitting nulls.
    slot_step, slot_origin = np.polyfit(np.arange(len(centers)), centers, 1)
    slot_tolerance = max(1.5, min(2., slot_step * .12))
    slot_centers = slot_origin + slot_step * np.arange(len(centers))
    centered = abs(centers - slot_centers) <= slot_tolerance
    # The wick can sit off-center on consecutive real bars. Their observed
    # body widths can still directly contain the same uniform slot centers.
    centered |= ((np.array([row[1] for row in measured]) <= slot_centers)
                 & (slot_centers <= np.array([row[2] - 1 for row in measured])))
    # A real wick may sit off its body's center. Its immediate neighbours
    # still prove its one intervening slot when they span exactly two steps.
    centered[1:-1] |= (centered[:-2] & centered[2:]
                       & (abs(centers[2:] - centers[:-2] - 2 * slot_step) <= 2 * slot_tolerance))
    uniform = (np.all(centered)
               and np.count_nonzero(abs(steps - slot_step) <= max(.5, min(2., slot_step * .12))) >= 4)
    incomplete = (not _MIN_CANDLES <= len(measured) <= _MAX_CANDLES or spacing < typical_width or not uniform
                  or np.any((steps < spacing * 0.65) | (steps > spacing * 1.4)))
    grid: list[tuple | None] = list(measured)
    layout = {} if grid_provenance is not None else None
    def publish_layout():
        if layout:
            grid_provenance.update(layout, image_size_px=[width, height],
                                   extraction_crop_box_px=list(box), main_band_y_px=[y0 + band_top, y0 + band_bottom],
                                   coordinate_system="extraction_crop_pixels", x_offset_px=x0,
                                   captured_before="late_ohlc_uncertainty_and_ambiguity_pruning")
    if body_only:
        if not allow_partial:
            return _error_result(width, height, "实体匹配必须保留原始时间空缺")
        try:
            grid = _global_partial_candle_grid(measured, typical_width, rgb, masks, soft_masks,
                                              band_top, background, body_only=True,
                                              recovered_body_caps=recovered_body_caps,
                                              strict_body_edges=palette_neighbours, provenance=layout)
        except ValueError as exc:
            return _error_result(width, height, str(exc))
        publish_layout()
    elif incomplete:
        if not allow_partial:
            return _error_result(width, height, "未能逐根核实蜡烛实体和间距，已停止识别；请优先上传原始清晰PNG，或在行情软件中放大K线后重新截图，并保留价格轴")
        try:
            grid = _partial_candle_grid(measured, typical_width, provenance=layout)
            if not _clear_rows_fit_grid(measured, grid, rgb, masks, soft_masks, band_top, background):
                raise ValueError("可见完整蜡烛与当前间距不一致，无法可靠保留时间空缺")
        except ValueError as exc:
            if layout is not None:
                layout.clear()
            try:
                grid = _retry_partial_candle_grid(measured, typical_width, rgb, masks, soft_masks,
                                                 band_top, background, provenance=layout)
            except ValueError:
                return _error_result(width, height, str(exc))
        publish_layout()
        # The shared measurer already verifies flat native strokes. A
        # scattered palette signals resampling/compression, where apparent
        # body edges need extra corroboration before becoming a partial bar.
        flat_palette = True
        for mask in masks:
            _, counts = np.unique(rgb[mask], axis=0, return_counts=True)
            if len(counts) and counts.max() < counts.sum() * .9:
                flat_palette = False
        if not flat_palette:
            background = np.median(rgb, axis=(0, 1))
            grid = [row if row is not None and (row in recovered_bodies or _partial_bar_supported(
                row, rgb, masks, soft_masks, band_top, background)) else None for row in grid]
        if sum(row is not None for row in grid) < _MIN_CANDLES:
            return _error_result(width, height, "可逐根核实的蜡烛不足8根，已保留缺失而停止匹配")

    else:
        # Equal spacing of colour fragments does not independently prove
        # candles or their count. Keep every original recovery authority,
        # but do not publish a complete grid with no supported measurements.
        recovered_rows = recovered_bodies | band_recovered_rows | set(recovered)
        if not any(row in recovered_rows or _partial_endpoints_supported(
                row, rgb, masks, soft_masks, band_top, background) or _partial_bar_supported(
                row, rgb, masks, soft_masks, band_top, background) for row in grid):
            return _error_result(width, height, "等距笔画缺少可独立核实的蜡烛端点，无法确认根数")
        _record_grid_provenance(layout, "uniform_consecutive_layout", grid, slot_origin, slot_step,
                                np.arange(len(measured)), centers)
        publish_layout()

    background = np.median(rgb, axis=(0, 1))
    suspected = [row is not None and (row in uncertain_bodies or _short_strict_core_ambiguous(
                     row, rgb, masks, soft_masks, band_top, background) or _incomplete_hollow_body(
                     row, rgb, masks, band_top, background)) for row in grid]
    scattered = False
    for mask in masks:
        _, counts = np.unique(rgb[mask], axis=0, return_counts=True)
        if len(counts) and counts.max() < counts.sum() * .9:
            scattered = True
    if scattered and any(suspected):
        if not allow_partial:
            return _error_result(width, height, "存在实体边界无法可靠核实的蜡烛；请使用原始清晰PNG或放大K线后重试")
        grid = [None if missing else row for row, missing in zip(grid, suspected)]
        if sum(row is not None for row in grid) < _MIN_CANDLES:
            return _error_result(width, height, "可核实的完整蜡烛不足8根")

    # Preserve all original measurement/recovery/grid inputs. Ambiguous raw
    # spans may locate a real slot, but must never become authorized OHLC.
    ambiguous = [row is not None and (row in unverified_band_cuts or _single_cap_axis_body_ambiguous(
                     row, rgb, masks, soft_masks, band_top, background, typical_width) or (not body_only and row in ambiguous_wicks))
                 for row in grid]
    if any(ambiguous):
        if not allow_partial:
            return _error_result(width, height, "存在实体或影线端点无法可靠核实的蜡烛，请保留清晰完整截图后重试")
        grid = [None if missing else row for row, missing in zip(grid, ambiguous)]
        if sum(row is not None for row in grid) < _MIN_CANDLES:
            return _error_result(width, height, "可逐根核实的蜡烛不足8根")

    if body_only and sum(row is not None for row in grid) < _MIN_CANDLES:
        return _error_result(width, height, "可逐根核实的蜡烛实体不足8根；未补造缺失数据")
    candles: list[dict[str, Any] | None] = []
    for row in grid:
        if row is None:
            candles.append(None)
            continue
        center_x, left, right, top, bottom, body_top, body_bottom, is_red = row
        is_up = is_red if candle_colors is not None or up_color == "red" else not is_red
        open_y, close_y = (body_bottom, body_top) if is_up else (body_top, body_bottom)
        candle = {
            "open": float(crop_height - band_top - open_y),
            "high": float(crop_height - band_top - top),
            "low": float(crop_height - band_top - bottom),
            "close": float(crop_height - band_top - close_y),
            "x": float((x0 + center_x) / width),
            "pixel": {key + "_y": float(y0 + band_top + value) / height
                      for key, value in (("open", open_y), ("high", top), ("low", bottom), ("close", close_y))},
            "bounds": [float(x0 + left) / width, float(y0 + band_top + top) / height,
                       float(x0 + right) / width, float(y0 + band_top + bottom + 1) / height],
            "body_bounds": [float(x0 + left) / width, float(y0 + band_top + body_top) / height,
                            float(x0 + right) / width, float(y0 + band_top + body_bottom + 1) / height],
        }
        if body_only:
            # The measured wick helped locate a slot, but is not authorized
            # evidence. Keep its fields empty, including original-image y.
            for key in ("high", "low"):
                candle[key] = None
                candle["pixel"][key + "_y"] = None
            candle["bounds"] = list(candle["body_bounds"])
        candles.append(candle)
    if crop is not None:
        warnings.append("已按选区读取原图")
    verified = [c for c in candles if c is not None]
    missing = [i for i, candle in enumerate(candles) if candle is None]
    if missing:
        warnings.append(f"已核实{len(verified)}/{len(candles)}个蜡烛位置；{len(missing)}处无法核实，保持留空，未补造价格或蜡烛")
    if body_only:
        warnings.append("仅核实实体开盘、收盘位置；最高、最低及影线留空，匹配仅比较已核实实体")
    bounds = [min(c["bounds"][0] for c in verified), min(c["bounds"][1] for c in verified),
              max(c["bounds"][2] for c in verified), max(c["bounds"][3] for c in verified)]
    result = {"candles": candles, "bounds": bounds, "width": width, "height": height,
              "pixel_verified": True, "warnings": warnings,
              "quality": "good" if len(verified) >= 20 and not missing else "fair"}
    if allow_partial:
        result.update(partial=bool(missing) or body_only, coverage={"verified_count": len(verified),
                      "total_count": len(candles), "missing_indices": missing})
    if body_only:
        result["field_mode"] = "body"
    return result


def _validate_query(candles: Sequence[dict[str, Any]], *, body_only=False) -> np.ndarray:
    if not isinstance(candles, (list, tuple)):
        raise ValueError("candles must be a list")
    n = len(candles)
    if n < _MIN_CANDLES or n > _MAX_CANDLES:
        raise ValueError(f"candles must contain {_MIN_CANDLES}..{_MAX_CANDLES} bars")
    out = np.empty((n, 4), dtype=np.float64)
    for i, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise ValueError(f"candles[{i}] must be an object")
        try:
            values = [float(candle[key]) if not body_only or key in {"open", "close"} else math.nan
                      for key in ("open", "high", "low", "close")]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"candles[{i}] needs open/high/low/close") from exc
        if not np.all(np.isfinite(np.asarray(values)[[0, 3]] if body_only else values)):
            raise ValueError(f"candles[{i}] contains non-finite OHLC")
        if body_only and any(candle.get(key) is not None for key in ("high", "low")):
            raise ValueError("body-only query must leave high/low null")
        op, hi, lo, cl = values
        if hi < max(op, cl) or lo > min(op, cl) or hi < lo:
            raise ValueError(f"candles[{i}] has invalid OHLC relationship")
        out[i] = values
    return out


def _normalised_query(values: np.ndarray, *, body_only=False) -> np.ndarray:
    lo = float(values[:, [0, 3]].min()) if body_only else float(values[:, 2].min())
    hi = float(values[:, [0, 3]].max()) if body_only else float(values[:, 1].max())
    scale = max(hi - lo, 1e-12)
    # Anchor to the first close and divide by the visible range: invariant to
    # both price level and y-axis scaling.
    return (values.T - float(values[0, 3])) / scale


def _query_layout(n: int, query_positions: Sequence[int] | None = None,
                  query_length: int | None = None) -> tuple[np.ndarray, int]:
    """Validate measured bars' slots without inventing bars for missing slots."""
    length = n if query_length is None else query_length
    if (isinstance(length, (bool, np.bool_)) or not isinstance(length, (int, np.integer))
            or not n <= length <= _MAX_CANDLES):
        raise ValueError(f"query_length must be an integer between the verified bar count and {_MAX_CANDLES}")
    if query_positions is None:
        if length != n:
            raise ValueError("query_positions are required when query_length includes missing bars")
        positions = np.arange(n)
    else:
        if (not isinstance(query_positions, (list, tuple, np.ndarray))
                or (isinstance(query_positions, np.ndarray) and query_positions.ndim != 1)
                or len(query_positions) != n
                or any(isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer))
                       for p in query_positions)):
            raise ValueError("query_positions must contain one integer slot per verified bar")
        if any(p < 0 or p >= length for p in query_positions):
            raise ValueError("query_positions must be strictly increasing slots within query_length")
        positions = np.asarray(query_positions, dtype=np.int64)
        if np.any(np.diff(positions) <= 0):
            raise ValueError("query_positions must be strictly increasing slots within query_length")
    return positions, int(length)


_SHAPE_WEIGHTS = np.array([.45, .15, .05, .05, .20, .10])
_SHAPE_NAMES = ("path", "rhythm", "candles", "direction", "turning_points", "tail")
_MATCH_WEIGHTS = {
    "visual": {"shape": .85, "daily_return": .10, "body_return": .05},
    "strict": {"shape": .60, "daily_return": .25, "body_return": .15},
}
_RETURN_ERROR_SCALE = .03  # Three percentage points means 50% return agreement.


def _shape_weights(positions: np.ndarray, length: int) -> np.ndarray:
    weights = _SHAPE_WEIGHTS.copy()
    if np.count_nonzero(positions >= length - max(3, int(round(length * .20)))) < 2:
        weights[-1] = 0  # A direction needs two measured closes in the actual tail.
        weights /= weights.sum()
    return weights


def _match_weights(match_mode: str, calibrated: bool, positions: np.ndarray) -> dict[str, float]:
    weights = dict(_MATCH_WEIGHTS[match_mode]) if calibrated else {"shape": 1., "daily_return": 0., "body_return": 0.}
    if calibrated and not np.any(np.diff(positions) == 1):
        weights["daily_return"] = 0.
        total = sum(weights.values())
        weights = {name: weight / total for name, weight in weights.items()}
    return weights


def _local_turn_context(values: np.ndarray, slots: np.ndarray, radius: int) -> np.ndarray:
    """Moves to actual endpoints, bounded to one or two nominal real-slot lags."""
    context = np.zeros(values.shape[:-1] + (2, values.shape[-1]))
    if np.all(np.diff(slots) == 1):
        delta = values[..., radius:] - values[..., :-radius]
        context[..., 0, radius:] = delta
        context[..., 1, :-radius] = delta
    else:
        # Exact endpoints keep their original lag. A missing endpoint may use
        # the nearest farther observed slot, at most twice that real-slot lag.
        # Both sides are required; no prices are created inside the gap.
        left = np.searchsorted(slots, slots - radius, side="right") - 1
        right = np.searchsorted(slots, slots + radius, side="left")
        inside = (left >= 0) & (right < len(slots))
        left = np.clip(left, 0, len(slots) - 1)
        right = np.clip(right, 0, len(slots) - 1)
        before, after = slots - slots[left], slots[right] - slots
        valid = inside & (before >= radius) & (after >= radius) & (before <= 2 * radius) & (after <= 2 * radius)
        # Keep the original signed movement between the actual endpoints.
        context[..., 0, valid] = (values[..., valid] - values[..., left[valid]])
        context[..., 1, valid] = (values[..., right[valid]] - values[..., valid])
    return context


def _validate_tolerance(value: float) -> float:
    """A server-derived error budget in normalized OHLC units; zero is exact."""
    try:
        tolerance = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("query_tolerance must be finite and nonnegative") from exc
    if (isinstance(value, (bool, np.bool_)) or not math.isfinite(tolerance)
            or tolerance < 0 or not math.isfinite((2 * tolerance) * (2 * tolerance))):
        raise ValueError("query_tolerance must be finite and nonnegative")
    return tolerance


def _shape_distances(query: np.ndarray, windows: np.ndarray,
                     query_positions: Sequence[int] | None = None,
                     query_length: int | None = None,
                     query_tolerance: float = 0., *, body_only=False) -> np.ndarray:
    """Six bounded shape errors, evaluated at the original candle positions.

    Root mean square error is divided by the combined feature energy. Thus an
    absent feature versus a present one costs 1, identical features cost 0,
    and a reversed feature cannot obtain a high agreement from a large price
    range. No time warping or direction reversal is allowed.
    """
    query_tolerance = _validate_tolerance(query_tolerance)
    slots, length = _query_layout(query.shape[1], query_positions, query_length)
    complete = length == query.shape[1]

    def relative_error(reference: np.ndarray, values: np.ndarray,
                       tolerance: float = 0.) -> np.ndarray:
        axes = tuple(range(1, values.ndim))
        residual = values - reference
        if tolerance:
            residual = np.maximum(abs(residual) - tolerance, 0.)
        difference = np.mean(residual ** 2, axis=axes)
        energy = float(np.mean(reference ** 2)) + np.mean(values ** 2, axis=axes)
        return np.minimum(1., np.sqrt(difference / np.maximum(energy + tolerance ** 2, 1e-24)))

    query_path = query[[0, 3]] if body_only else query
    window_paths = windows[:, [0, 3]] if body_only else windows
    if query_tolerance:
        # Position after min/max normalization has one-pixel uncertainty;
        # movement from a measured first close has two endpoint errors.
        movement = relative_error(query_path, window_paths, 2 * query_tolerance)
        position = relative_error(query_path - np.min(query_path),
                                  window_paths - np.min(window_paths, axis=(1, 2), keepdims=True),
                                  query_tolerance)
        path = np.maximum(position, movement)
    else:
        path = relative_error(query_path, window_paths)
    rhythm = np.zeros(len(windows))
    # Observed-interval rhythm plus shorter/longer swings: the same time slots
    # are compared on both sides, including intervals spanning missing bars.
    # Matching only the endpoints or
    # replacing a choppy rise with a smooth line no longer earns a near-100.
    for lag, weight in ((1, .3), (max(2, query.shape[1] // 8), .4), (max(2, query.shape[1] // 4), .3)):
        rhythm += weight * relative_error(query[3, lag:] - query[3, :-lag],
                                         windows[:, 3, lag:] - windows[:, 3, :-lag], 2 * query_tolerance)
    query_body = query[3] - query[0]
    bodies = windows[:, 3] - windows[:, 0]
    query_parts = np.stack((query_body, query[1] - np.maximum(query[0], query[3]),
                            np.minimum(query[0], query[3]) - query[2]))
    parts = np.stack((bodies, windows[:, 1] - np.maximum(windows[:, 0], windows[:, 3]),
                      np.minimum(windows[:, 0], windows[:, 3]) - windows[:, 2]), axis=1)
    # Bodies/wicks are two-endpoint differences. Keep absent anatomy observable
    # even when a flat screenshot's normalisation produces a very large budget.
    candle_tolerance = 2 * query_tolerance if np.any(query_body if body_only else query_parts) else 0.
    candles = relative_error(query_body, bodies, candle_tolerance) if body_only else relative_error(query_parts, parts, candle_tolerance)
    # Treat a body <= 5% of its candle range as a doji. One screenshot pixel
    # must not turn a nearly zero body into a full red/green disagreement.
    query_sign = np.where(abs(query_body) <= (2 * query_tolerance if body_only else .05 * (query[1] - query[2])), 0, np.sign(query_body))
    signs = np.where(abs(bodies) <= (2 * query_tolerance if body_only else .05 * (windows[:, 1] - windows[:, 2])), 0, np.sign(bodies))
    direction_error = abs(signs - query_sign) / 2
    if query_tolerance and np.any(query[[0, 3]] if body_only else query):
        # A doji has unknown direction; path/anatomy still measure its size.
        # A zero-span query cannot supply a normalised pixel scale.
        direction_error = np.where((signs != 0) & (query_sign != 0), direction_error, 0.)
    direction = np.mean(direction_error, axis=1)
    turns = np.zeros(len(windows))
    for width in (3, 5):
        radius = width // 2
        # Only the turning-location feature uses a local mean. The query and
        # candidate OHLC, paths, prices and displayed candles stay untouched.
        if complete:
            qp = np.pad(query[3], (radius, radius), mode="edge")
            vp = np.pad(windows[:, 3], ((0, 0), (radius, radius)), mode="edge")
            qs = sum(qp[i:i + query.shape[1]] for i in range(width)) / width
            vs = sum(vp[:, i:i + query.shape[1]] for i in range(width)) / width
        else:
            # Mean only measured neighbors inside the real time radius. No
            # interpolation or synthetic values at occluded candle positions.
            left = np.searchsorted(slots, slots - radius)
            right = np.searchsorted(slots, slots + radius, side="right")
            qp = np.concatenate(([0.], np.cumsum(query[3])))
            vp = np.concatenate((np.zeros((len(windows), 1)), np.cumsum(windows[:, 3], axis=1)), axis=1)
            qs = (qp[right] - qp[left]) / (right - left)
            vs = (vp[:, right] - vp[:, left]) / (right - left)
        qspan = np.ptp(qs)
        spans = np.ptp(vs, axis=1)
        # Keep all extreme locations as continuous mass. A tiny height change
        # must not collapse two peaks to one or flip a centroid's order sign.
        qmass = np.exp(np.stack((qs.min() - qs, qs - qs.max())) / max(.01 * qspan, 1e-12))
        mass = np.exp(np.stack((vs.min(axis=1)[:, None] - vs, vs - vs.max(axis=1)[:, None]), axis=1)
                      / np.maximum(.01 * spans[:, None, None], 1e-12))
        qmass /= qmass.sum(axis=-1, keepdims=True)
        mass /= mass.sum(axis=-1, keepdims=True)
        qcdf, cdf = np.cumsum(qmass, axis=-1), np.cumsum(mass, axis=-1)
        # Squared cumulative-mass distance uses actual observed slots, including gaps;
        # it creates no prices at unobserved positions.
        displacement = (((cdf[..., :-1] - qcdf[:, :-1]) ** 2) * np.diff(slots)).sum(axis=-1)
        timing = np.maximum(displacement - radius, 0).sum(axis=1) / (2 * max(3, length * .20))
        qorder = np.sum(qmass[1] * (qcdf[0] - qmass[0]))
        order = np.sum(mass[:, 1] * (cdf[:, 0] - mass[:, 0]), axis=1)
        if query_tolerance and not complete:
            # Compare the same measured extrema roles on both charts. A
            # candidate cannot select a different peak to erase visible error.
            qanchors = qmass @ qs
            anchors = vs @ qmass.T
            qcontrast = qs[None, :] - qanchors[:, None]
            contrast = vs[:, None, :] - anchors[:, :, None]
            error = relative_error(qcontrast, contrast, 2 * query_tolerance)
        else:
            error = np.minimum(1., timing + .5 * abs(order - qorder))
        error = np.where(error < 1e-12, 0., error)  # Affine-equivalent floats stay exact.
        qflat = qspan <= 1e-10
        flat = spans <= 1e-10
        error = np.where(flat | qflat, (flat != qflat).astype(float), error)
        qs /= max(qspan, 1e-12)
        vs /= np.maximum(spans[:, None], 1e-12)
        qcontext = _local_turn_context(qs, slots, width)
        context = _local_turn_context(vs, slots, width)
        qlocal = np.maximum(0., np.stack((np.minimum(-qcontext[0], qcontext[1]), np.minimum(qcontext[0], -qcontext[1]))))
        local = np.maximum(0., np.stack((np.minimum(-context[:, 0], context[:, 1]), np.minimum(context[:, 0], -context[:, 1])), axis=1))
        residual = abs(local - qlocal)
        # Suppress endpoint-motion remnants below screenshot precision. The
        # larger close span keeps a nearly flat query from hiding visible turns
        # in a candidate; this is a noise floor, not a full error interval.
        if query_tolerance:
            residual = np.maximum(residual - (2 * query_tolerance / np.maximum(np.maximum(qspan, spans), 1e-12))[:, None, None], 0.)
        difference = np.sum(np.square(np.square(residual)), axis=(1, 2))
        energy = float(np.sum(np.square(np.square(qcontext)))) + np.sum(np.square(np.square(context)), axis=(1, 2))
        local_error = np.minimum(1., (difference / np.maximum(energy, 1e-48)) ** .25)
        error = np.maximum(error, local_error)
        error = np.where(error < 1e-12, 0., error)
        if query_tolerance:
            extent = np.maximum(qspan, spans)
            # A span uses two measured endpoints; movements inside their
            # propagated error budget contain no reliable turning location.
            error *= np.maximum(extent - 2 * query_tolerance, 0.) / np.maximum(extent, 2 * query_tolerance)
        turns += .5 * error
    tail_slots = np.flatnonzero(slots >= length - max(3, int(round(length * .20))))
    if len(tail_slots) < 2:
        return np.stack((path, rhythm, candles, direction, turns, np.zeros(len(windows))))
    first = int(tail_slots[0])
    query_tail = query[3, tail_slots] - query[3, first]
    tails = windows[:, 3, tail_slots] - windows[:, 3, first, None]
    tail = relative_error(query_tail, tails, 2 * query_tolerance)
    qrms = float(np.sqrt(np.mean(query_tail ** 2)))
    vrms = np.sqrt(np.mean(tails ** 2, axis=1))
    # A substantial rise cannot replace a substantial fall at the end. Tiny
    # net moves inside a choppy tail do not trigger a direction-only veto.
    opposite = ((query_tail[-1] * tails[:, -1] < 0)
                & (abs(query_tail[-1]) > .5 * qrms)
                & (abs(tails[:, -1]) > .5 * vrms))
    opposite_error = opposite.astype(float)
    if query_tolerance:
        extent = np.maximum(abs(query_tail[-1]), abs(tails[:, -1]))
        opposite_error *= np.maximum(extent - 2 * query_tolerance, 0.) / np.maximum(extent, 2 * query_tolerance)
    tail = np.maximum(tail, opposite_error)
    return np.stack((path, rhythm, candles, direction, turns, tail))


def _return_errors(query: np.ndarray, windows: np.ndarray,
                   query_positions: Sequence[int] | None = None,
                   query_length: int | None = None) -> np.ndarray:
    """RMSE of raw returns, with no amplitude or price-range normalization."""
    positions, _ = _query_layout(len(query), query_positions, query_length)
    adjacent = np.diff(positions) == 1
    daily = np.zeros(len(windows))
    if np.any(adjacent):
        reference = (query[1:, 3] / query[:-1, 3] - 1)[adjacent]
        values = (windows[:, 3, 1:] / windows[:, 3, :-1] - 1)[:, adjacent]
        daily = np.sqrt(np.mean((values - reference) ** 2, axis=1))
    body = np.sqrt(np.mean(((windows[:, 3] / windows[:, 0] - 1)
                            - (query[:, 3] / query[:, 0] - 1)) ** 2, axis=1))
    return np.stack((daily, body))


def _return_penalty(error: np.ndarray | float) -> np.ndarray | float:
    """Continuous error/(error+3pp): no shared zero score above a cutoff.

    The equivalent subtraction also maps infinite errors to 1 without inf/inf.
    """
    return 1. - _RETURN_ERROR_SCALE / (error + _RETURN_ERROR_SCALE)


def _return_series(values: np.ndarray, previous_close: float | None = None) -> list[dict[str, float | None]]:
    changes = []
    for row in values:
        valid = bool(np.all(np.isfinite(row)) and np.all(row > 0))
        changes.append({
            "day_change_pct": float((row[3] / previous_close - 1) * 100)
            if valid and previous_close is not None and math.isfinite(previous_close) and previous_close > 0 else None,
            "body_change_pct": float((row[3] / row[0] - 1) * 100) if valid else None,
        })
        previous_close = float(row[3]) if valid else None
    return changes


def _prepare_body_supplement(supplement, query, positions, length, *, calibrated=False):
    """Validate extra server-owned O/C without changing the full query."""
    if (not isinstance(supplement, dict)
            or not {"candles", "query_positions", "query_tolerance"}.issubset(supplement)
            or supplement["query_positions"] is None):
        raise ValueError("body_supplement needs candles, original positions and its own tolerance")
    records = supplement["candles"]
    if (not isinstance(records, (list, tuple))
            or any(not isinstance(c, dict) or any(k not in c or c[k] is not None for k in ("high", "low"))
                   for c in records)):
        raise ValueError("body_supplement must explicitly leave high/low null")
    values = _validate_query(records, body_only=True)
    slots, _ = _query_layout(len(values), supplement["query_positions"], length)
    if len(slots) <= len(positions) or not np.all(np.isin(positions, slots)):
        raise ValueError("body_supplement must contain every full position and at least one extra position")
    common = np.searchsorted(slots, positions)
    if not np.array_equal(values[common][:, [0, 3]], query[:, [0, 3]]):
        raise ValueError("body_supplement must preserve every full open/close exactly")
    if calibrated and np.any(values[:, [0, 3]] <= 0):
        raise ValueError("calibrated body evidence requires strictly positive open/close")
    tolerance = _validate_tolerance(supplement["query_tolerance"])
    return {"query_norm": _normalised_query(values, body_only=True),
            "positions": slots, "length": length, "tolerance": tolerance,
            "weights": _shape_weights(slots, length), "added_count": len(slots) - len(positions)}


def _body_evidence_distances(supplement, windows):
    """Compare union-O/C at each identical candidate window, never another best start."""
    observed = np.asarray(windows[:, :, supplement["positions"]], dtype=np.float64)
    lo = observed[:, [0, 3], :].min(axis=(1, 2))
    hi = observed[:, [0, 3], :].max(axis=(1, 2))
    scale = np.maximum(hi - lo, 1e-12)
    norm = (observed - observed[:, 3, 0][:, None, None]) / scale[:, None, None]
    components = _shape_distances(supplement["query_norm"], norm,
                                 supplement["positions"], supplement["length"],
                                 query_tolerance=supplement["tolerance"], body_only=True)
    return supplement["weights"] @ components, components


def _prepare_ink_supplement(evidence, positions, length):
    """Validate extra actual ink on the server-owned original OHLC time grid."""
    positions, length = _query_layout(len(positions), positions, length)
    spec = _grid_forward_spec(evidence)
    if spec.get("statistics") != "gaussian_w2_v1" or spec["length"] != length:
        raise ValueError("ink supplement needs rich W2 on the same original time slots")
    if not np.any(~np.isin(spec["positions"], positions)):
        raise ValueError("ink supplement needs an additional actually observed ink slot")
    return spec


def _ink_evidence_distances(spec, full_block):
    """Four fixed whole-window styles; no OHLC is inferred for the query."""
    best = np.full(len(full_block), np.inf)
    styles = np.full(len(full_block), None, dtype=object)
    for style in _FORWARD_IMAGE_STYLES:
        count, means, variance, extents = _grid_forward_ink_statistics(
            full_block, spec, style, include_variance=True)
        distance = _grid_forward_w2_distances(spec, count, means, variance, extents)
        take = distance < best
        best[take], styles[take] = distance[take], style
    return best, styles


def _best_window(query_norm: np.ndarray, bars: np.ndarray, chunk_size: int = 2048,
                 query_prices: np.ndarray | None = None,
                 valid_windows: np.ndarray | None = None,
                 match_mode: str = "visual",
                 query_positions: Sequence[int] | None = None,
                 query_length: int | None = None,
                 query_tolerance: float = 0., *, body_only=False,
                 body_supplement: dict | None = None,
                 ink_supplement: dict | None = None) -> tuple[float, int, int]:
    query_tolerance = _validate_tolerance(query_tolerance)
    if match_mode not in _MATCH_WEIGHTS:
        raise ValueError("match_mode must be 'visual' or 'strict'")
    positions, length = _query_layout(query_norm.shape[1], query_positions, query_length)
    if ink_supplement is not None and (ink_supplement.get("statistics") != "gaussian_w2_v1"
                                       or ink_supplement.get("length") != length):
        raise ValueError("ink supplement must keep the original query length and W2 statistics")
    weights = _match_weights(match_mode, query_prices is not None, positions)
    shape_weights = _shape_weights(positions, length)
    if len(bars) < length:
        return math.inf, -1, 0
    windows = np.lib.stride_tricks.sliding_window_view(bars, length, axis=0)
    best_distance = math.inf
    best_start = -1
    count = windows.shape[0]
    if valid_windows is not None:
        valid_windows = np.asarray(valid_windows, dtype=bool)
        if valid_windows.shape != (count,):
            raise ValueError("valid_windows must have one entry per candidate window")
    for start in range(0, count, chunk_size):
        block = windows[start : start + chunk_size]
        indices = None
        if valid_windows is not None:
            indices = np.flatnonzero(valid_windows[start : start + chunk_size])
            if not len(indices):
                continue
            block = block[indices]
        full_block = block  # Ink uses only its actual observed slots, before OHLC slicing.
        body_distances = None
        if body_supplement is not None:
            if body_only:
                raise ValueError("body_supplement requires a full-OHLC main query")
            body_distances, _ = _body_evidence_distances(body_supplement, block)
        # Keep the full window's duration, but normalize and score only the
        # measured slots. Even a huge hidden candle must not change the score.
        block = np.asarray(block[:, :, positions], dtype=np.float64)
        lo = block[:, [0, 3], :].min(axis=(1, 2)) if body_only else block[:, 2, :].min(axis=1)
        hi = block[:, [0, 3], :].max(axis=(1, 2)) if body_only else block[:, 1, :].max(axis=1)
        scale = np.maximum(hi - lo, 1e-12)
        base = block[:, 3, 0]
        norm = (block - base[:, None, None]) / scale[:, None, None]
        distances = shape_weights @ _shape_distances(query_norm, norm, positions, length, query_tolerance=query_tolerance, body_only=body_only)
        if query_prices is not None:
            return_distances = _return_penalty(_return_errors(query_prices, block, positions, length))
            distances = (weights["shape"] * distances
                         + weights["daily_return"] * return_distances[0]
                         + weights["body_return"] * return_distances[1])
        if body_distances is not None:
            distances = np.maximum(distances, body_distances)
        if ink_supplement is not None:
            # The original loss (including body floor) is a lower bound of
            # max(original, ink). A real per-chunk seed gives an upper bound.
            seed = int(np.argmin(distances))
            seed_evaluated = distances[seed] <= best_distance
            if seed_evaluated:
                ink, _ = _ink_evidence_distances(ink_supplement, full_block[seed:seed + 1])
                value = float(max(distances[seed], ink[0]))
                actual_start = start + (seed if indices is None else int(indices[seed]))
                if math.isfinite(value) and (value < best_distance or (value == best_distance and
                                             (best_start < 0 or actual_start < best_start))):
                    best_distance, best_start = value, actual_start
            # Strict > pruning preserves every tie, including a point before
            # the seed. An undefined enabled ink constraint is incomparable.
            remaining = np.flatnonzero(distances <= best_distance)
            if seed_evaluated:
                remaining = remaining[remaining != seed]
            if len(remaining):
                ink, _ = _ink_evidence_distances(ink_supplement, full_block[remaining])
                combined = np.maximum(distances[remaining], ink)
                local = int(np.argmin(combined))
                value, local_index = float(combined[local]), int(remaining[local])
                actual_start = start + (local_index if indices is None else int(indices[local_index]))
                if math.isfinite(value) and (value < best_distance or (value == best_distance and
                                             (best_start < 0 or actual_start < best_start))):
                    best_distance, best_start = value, actual_start
            continue
        local = int(np.argmin(distances))
        value = float(distances[local])
        if value < best_distance:
            best_distance = value
            best_start = start + (local if indices is None else int(indices[local]))
    return best_distance, best_start, count if valid_windows is None else int(valid_windows.sum())


def _score(distance: float) -> float:
    if not math.isfinite(distance):
        return 0.0
    return round(float(max(0.0, min(100.0, 100.0 * (1.0 - distance)))), 2)


def image_ink_evidence(raw, primary_plot, layout, candle_colors=None, *,
                       scope_limit_px=None, fixed_render_config=None):
    """Caller must derive primary_plot from the actual API submission and layout
    from the extractor side-channel. This function cannot authorize client data.
    Primary bounds are inclusive original-image pixel coordinates.
    """
    with _screenshot_image(raw) as im:
        rgb = np.asarray(im)
    height, width = rgb.shape[:2]
    if layout.get('kind') != 'supported_candle_layout_v1' or layout.get('image_size_px') != [width, height]:
        raise ValueError('original supported layout is required')
    n, origin, step, offset = (layout[k] for k in ('length', 'origin_px', 'step_px', 'x_offset_px'))
    if isinstance(n, bool) or not isinstance(n, int) or not 8 <= n <= 1024:
        raise ValueError('invalid original time slots')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (origin, step, offset)) or step <= 0:
        raise ValueError('invalid original grid geometry')
    if not isinstance(primary_plot, (list, tuple)) or len(primary_plot) != 4:
        raise ValueError('API price panel is required')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in primary_plot):
        raise ValueError('invalid API price panel')
    left, top, right, bottom = primary_plot
    if not 0 <= left < right <= width - 1 or not 0 <= top < bottom <= height - 1:
        raise ValueError('API price panel outside image')
    x0, x1 = math.ceil(left), math.floor(right) + 1
    y0, y1 = math.ceil(top), math.floor(bottom) + 1
    palette_metadata = {}
    if fixed_render_config is None:
        masks = _colour_masks(rgb[y0:y1, x0:x1], candle_colors, palette_metadata=palette_metadata)
        raw_mask = np.stack(masks).any(axis=0)
        vertical_mask = np.stack([_vertical_profile_mask(mask, horizontal_limit=step) for mask in masks]).any(axis=0)
    else:
        raw_mask = vertical_mask = _fixed_forward_mask(rgb[y0:y1, x0:x1], fixed_render_config)
    centres = offset + origin + step * np.arange(n)
    edges = np.r_[centres[0] - step / 2, (centres[:-1] + centres[1:]) / 2, centres[-1] + step / 2]
    # Pixel centres belong to one half-open cell only. Preserve every time slot.
    pixel_x = np.arange(x0, x1)
    for mask, mask_basis in ((vertical_mask, "actual palette ink; per-colour H<=observed grid step or V>H; same-colour MA and annotations may remain"),
                             (raw_mask, "actual strict palette ink; same-colour MA and annotations may be included")):
        positions, y_px, slots = [], [], []
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            ys, _ = np.nonzero(mask[:, (pixel_x >= a) & (pixel_x < b)])
            if not len(ys):
                slots.append(None)
                continue
            rows, counts = np.unique(ys + y0, return_counts=True)
            mean = float(np.sum(rows * counts) / counts.sum())
            positions.append(i)
            y_px.append(mean)
            slots.append({'pixel_count': int(counts.sum()),
                          'row_counts': [[int(row), int(count)] for row, count in zip(rows, counts)],
                          'centroid_y_px': mean,
                          'central_second_moment_y_px2': float(np.sum(counts * (rows - mean) ** 2) / counts.sum()),
                          'painted_y_extent_px': [int(rows[0]), int(rows[-1])]})
        if len(positions) >= _MIN_CANDLES and np.ptp(y_px) > 0:
            break
    if len(positions) < 8:
        raise ValueError('fewer than eight observed colour-ink cells')
    evidence = {'kind': 'observed_image_y_centroids_v1', 'query_length': n,
            'positions': positions, 'y_px': y_px, 'slot_statistics': slots,
            'mask_basis': mask_basis,
            'image_proof': {'source_image_sha256': hashlib.sha256(raw).hexdigest(),
                            'image_size_px': [width, height],
                            'primary_plot_bounds_px': list(primary_plot),
                            'scope_source': 'deepseek_primary_plot',
                            'time_grid_source': 'supported_candle_layout_v1',
                            'grid_provenance': copy.deepcopy(layout)}}
    config = {"kind": "fixed_query_mask_v1", "family": "palette", **palette_metadata,
              "foreground_rgb": None, "vertical_dominant": mask is vertical_mask,
              "horizontal_limit_px": step if mask is vertical_mask else None}
    if fixed_render_config is not None:
        config = copy.deepcopy(fixed_render_config)
        evidence["mask_basis"] = ("actual palette ink; per-colour H<=observed grid step or V>H; same-colour MA and annotations may remain"
                                  if config["vertical_dominant"] else "actual strict palette ink; same-colour MA and annotations may be included")
    evidence["forward_render_config"] = copy.deepcopy(config)
    evidence["forward_statistics"] = "gaussian_w2_v1"
    try:
        _grid_forward_spec(evidence)
    except ValueError:
        # The old descriptor remains available when this exact fixed drawing
        # cannot retain the original cell/mask geometry. Never guess new cells.
        evidence.pop("forward_render_config")
        evidence.pop("forward_statistics")
    if "forward_render_config" in evidence:
        view = _grid_boundary_view(evidence)
        support = (np.arange(width) >= edges[0]) & (np.arange(width) < edges[-1])
        clip = _image_x_boundary_clip(rgb, view, mask & support[x0:x1],
                                      scope_limit_px if scope_limit_px is not None else layout["extraction_crop_box_px"],
                                      x_support=support)
        if clip is not None:
            evidence["boundary_clip"] = clip
    return evidence


def _grid_boundary_view(evidence):
    """Known inclusive scope expressed as the shared diagnostic's pixel set."""
    proof = evidence["image_proof"]
    left, top, right, bottom = proof["primary_plot_bounds_px"]
    return {"primary_plot_bounds_px": [math.ceil(left), math.ceil(top), math.floor(right)+1, math.floor(bottom)+1],
            "image_size_px": proof["image_size_px"], "render_config": evidence["forward_render_config"],
            **({"boundary_clip": evidence["boundary_clip"]} if "boundary_clip" in evidence else {})}


def _validate_pixel_evidence(evidence: dict[str, Any], *, require_correlation=True) -> tuple[np.ndarray, int, np.ndarray | None]:
    """Validate a server-owned image statistic, never a measured candle.

    This matcher cannot authenticate image bytes or prove a time grid. The
    caller must bind this descriptor to its cached original image, unpadded
    primary-plot authority and accepted original layout before invoking it.
    Provenance labels supplied by an HTTP client are not such authority.
    """
    if (not isinstance(evidence, dict)
            or evidence.get("kind") != "observed_image_y_centroids_v1"):
        raise ValueError("pixel evidence needs kind observed_image_y_centroids_v1")
    if not {"kind", "query_length", "positions", "y_px", "image_proof"}.issubset(evidence):
        raise ValueError("pixel evidence needs length, positions, image y and provenance")
    y = evidence["y_px"]
    if (not isinstance(y, (list, tuple, np.ndarray))
            or (isinstance(y, np.ndarray) and y.ndim != 1)
            or not _MIN_CANDLES <= len(y) <= _MAX_CANDLES
            or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) for v in y)):
        raise ValueError(f"pixel evidence needs {_MIN_CANDLES}..{_MAX_CANDLES} observed y coordinates")
    if evidence["positions"] is None or evidence["query_length"] is None:
        raise ValueError("pixel evidence needs explicit original slots and length")
    positions, length = _query_layout(len(y), evidence["positions"], evidence["query_length"])
    y = np.asarray(y, dtype=np.float64)
    if "boundary_clip" in evidence:
        _validate_image_x_boundary_clip(_grid_boundary_view(evidence))
    proof = evidence["image_proof"]
    if not isinstance(proof, dict):
        raise ValueError("pixel evidence needs original image provenance")
    digest = proof.get("source_image_sha256")
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in digest)):
        raise ValueError("pixel evidence needs original image SHA256")
    size = proof.get("image_size_px")
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 2 for v in size)):
        raise ValueError("image_size_px needs integer width and height")
    bounds = proof.get("primary_plot_bounds_px")
    if (not isinstance(bounds, (list, tuple)) or len(bounds) != 4
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in bounds)):
        raise ValueError("pixel evidence needs finite original primary-plot bounds")
    left, top, right, bottom = bounds
    if not (0 <= left < right < size[0] and 0 <= top < bottom < size[1]):
        raise ValueError("primary-plot bounds must be inside the original image")
    if (proof.get("scope_source") != "deepseek_primary_plot"
            or proof.get("time_grid_source") != "supported_candle_layout_v1"):
        raise ValueError("pixel evidence needs server primary-plot and original-layout provenance")
    if not np.all(np.isfinite(y)) or np.any(y < top) or np.any(y > bottom):
        raise ValueError("observed image y must be finite and inside the primary plot")
    relative = y - y[0]
    scale = float(np.max(np.abs(relative)))
    if not scale > 0:
        # Only the explicit rich-W2 caller may proceed to literal row-count
        # validation without a Pearson unit. Legacy correlation stays strict.
        if not require_correlation and evidence.get("forward_statistics") == "gaussian_w2_v1":
            return positions, length, None
        raise ValueError("flat image y cannot provide centroid correlation")
    centred = relative / scale
    centred -= centred.mean()
    return positions, length, centred / np.linalg.norm(centred)


def _finite_image_profile_number(value):
    # math.isfinite converts Python integers to float and can itself overflow.
    try:
        return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def _vertical_profile_mask(mask, horizontal_limit=None):
    """Actual paint: prefer vertical runs, optionally keep grid-width strokes."""
    y, x = np.arange(mask.shape[0])[:, None], np.arange(mask.shape[1])[None, :]
    vertical = (np.minimum.accumulate(np.where(~mask, y, mask.shape[0])[::-1], axis=0)[::-1]
                - np.maximum.accumulate(np.where(~mask, y, -1), axis=0) - 1)
    horizontal = (np.minimum.accumulate(np.where(~mask, x, mask.shape[1])[:, ::-1], axis=1)[:, ::-1]
                  - np.maximum.accumulate(np.where(~mask, x, -1), axis=1) - 1)
    retained = vertical > horizontal
    if horizontal_limit is not None:
        retained |= horizontal <= horizontal_limit
    return mask & retained


def _neutral_cap_geometry(panel, bounds):
    """Observe exact neutral transverse paint, never candle/OHLC/time evidence.

    Four-neighbour actual-paint connectivity binds each transverse attachment
    to its own Y extent. Disconnected same-X ink cannot change its denominator.
    No dilation, inferred pixels, largest-component selection or polarity.
    """
    values = panel.astype(np.int16)
    background = np.median(panel, axis=(0, 1))
    neutral = values.max(2) - values.min(2) <= 6
    contrast = np.max(np.abs(values - background), axis=2) >= 60
    vertical = np.zeros(panel.shape[:2], bool)
    vertical[2:-2] = ((np.max(abs(values[2:-2] - values[:-4]), axis=2) < 10)
                      & (np.max(abs(values[2:-2] - values[4:]), axis=2) < 10))
    palettes, counts = np.unique(values[vertical & neutral & contrast], axis=0, return_counts=True)
    palettes = palettes[counts >= 16]
    if not len(palettes):
        return None
    mask = np.zeros(panel.shape[:2], bool)
    for colour in palettes:
        mask |= np.max(abs(values - colour), axis=2) <= 2
    groups = [(a, b) for a, b in _column_runs(mask.any(0), gap=0) if b-a >= 3]
    if len(groups) < _MIN_CANDLES:
        return None
    width = float(np.median([b-a for a, b in groups]))
    rows = []
    for left, right in groups:
        if not width*.65 <= right-left <= width*1.5:
            continue
        pixels = mask[:, left:right]
        spans = [max((b-a for a, b in _column_runs(pixels[:, x], gap=0)), default=0)
                 for x in range(right-left)]
        if max(spans) < max(8, width):
            continue
        columns = np.flatnonzero(spans == np.max(spans))
        center = left + float((columns[0] + columns[-1])/2)
        side = abs(np.arange(left, right)-center) >= max(1, width*.25)
        body = np.flatnonzero(pixels[:, side].any(1))
        if not len(body) or np.any(np.diff(body) > 1):
            continue
        first, last = int(body[0]), int(body[-1])
        cap_width = max(3, (right-left)*.5)
        a, b = int(np.floor(center)), int(np.ceil(center))+1
        outside = (np.arange(left, right) < a) | (np.arange(left, right) >= b)
        background_width = min(cap_width, int(outside.sum()))
        proved = True
        for edge, direction in ((first, -1), (last, 1)):
            y = edge + direction
            if not 0 <= y < len(mask):
                proved = False
                break
            cap = pixels[edge]
            painted = np.max(abs(panel[y, left:right].astype(float)-background), axis=1) > 60
            if cap.sum() < cap_width or np.count_nonzero(cap & ~painted & outside) < background_width:
                proved = False
                break
        if not proved:
            continue
        # Start from observed cap paint, not the largest island in this slab.
        seen = np.zeros(pixels.shape, bool)
        seed = (first, int(np.flatnonzero(pixels[first])[0]))
        component = [seed]
        seen[seed] = True
        for cy, cx in component:
            for ny, nx in ((cy-1, cx), (cy+1, cx), (cy, cx-1), (cy, cx+1)):
                if (0 <= ny < pixels.shape[0] and 0 <= nx < pixels.shape[1]
                        and pixels[ny, nx] and not seen[ny, nx]):
                    seen[ny, nx] = True
                    component.append((ny, nx))
        if any(np.any(pixels[edge] & ~seen[edge]) for edge in (first, last)):
            continue
        yy, xx = np.nonzero(seen)
        if xx.min() != 0 or xx.max() != right-left-1:
            continue  # Foreign paint changed this X-group's width: abstain.
        connected_spans = [max((b-a for a, b in _column_runs(seen[:, x], gap=0)), default=0)
                           for x in range(right-left)]
        connected_columns = np.flatnonzero(connected_spans == np.max(connected_spans))
        if center != left + float((connected_columns[0]+connected_columns[-1])/2):
            continue  # A disconnected island influenced the original X centre.
        top, bottom = int(yy.min()), int(yy.max())
        if bottom-top+1 < max(8, width):
            continue
        rows.append((center, left, right, top, bottom, first, last))
    if len(rows) < _MIN_CANDLES:
        return None
    try:
        grid = _partial_candle_grid(rows, width)
    except ValueError:
        return None
    if any(row is None for row in grid):
        return None
    x0, y0 = map(math.ceil, bounds[:2])
    edges = np.linspace(bounds[0], bounds[2], 33)
    observations = []
    for row in grid:
        if row is None:
            continue
        center, left, right, top, bottom, first, last = row
        observations.append({"x_px": center+x0,
            "ink_bounds_px": [left+x0, top+y0, right+x0, bottom+y0+1],
            "attachment_bounds_px": [left+x0, first+y0, right+x0, last+y0+1],
            "fraction": ((first+last)/2-top)/(bottom-top)})
    observed = sorted({int(np.searchsorted(edges, o["x_px"], side="right")-1) for o in observations})
    if len(observations) < _MIN_CANDLES or len(observed) < _MIN_CANDLES:
        return None
    return {"kind": "neutral_transverse_cap_positions_v1", "image_feature_bin_count": 32,
            "observed_bins": observed, "observations": observations,
            "query_candle_count": None, "query_ohlc": None, "time_grid": None}


def _validate_neutral_cap_geometry(profile):
    geometry = profile["neutral_cap_geometry"]
    if (not isinstance(geometry, dict) or set(geometry) != {"kind", "image_feature_bin_count", "observed_bins",
            "observations", "query_candle_count", "query_ohlc", "time_grid"}
            or geometry.get("kind") != "neutral_transverse_cap_positions_v1"
            or type(geometry.get("image_feature_bin_count")) is not int or geometry["image_feature_bin_count"] != 32
            or any(geometry.get(key) is not None for key in ("query_candle_count", "query_ohlc", "time_grid"))
            or profile["render_config"]["family"] != "achromatic_contrast60"):
        raise ValueError("neutral cap geometry needs unknown candle fields and the actual neutral image family")
    observed, items = geometry.get("observed_bins"), geometry.get("observations")
    if (not isinstance(observed, list) or not _MIN_CANDLES <= len(observed) <= 32
            or any(type(v) is not int or not 0 <= v < 32 for v in observed)
            or any(a >= b for a, b in zip(observed, observed[1:]))
            or not isinstance(items, list) or not _MIN_CANDLES <= len(items) <= _MAX_CANDLES):
        raise ValueError("neutral cap geometry needs sorted observed spatial bins and actual observations")
    bounds = profile["primary_plot_bounds_px"]
    x0, y0, x1, y1 = map(math.ceil, bounds)
    edges = np.linspace(bounds[0], bounds[2], 33)
    bins, previous = {}, -math.inf
    for item in items:
        if not isinstance(item, dict) or set(item) != {"x_px", "ink_bounds_px", "attachment_bounds_px", "fraction"}:
            raise ValueError("neutral cap observation needs its actual original coordinates")
        x, fraction = item["x_px"], item["fraction"]
        boxes = [item["ink_bounds_px"], item["attachment_bounds_px"]]
        if (not all(_finite_image_profile_number(v) for v in (x, fraction)) or not previous < x
                or not 0 <= fraction <= 1
                or any(not isinstance(box, list) or len(box) != 4
                       or any(type(v) is not int or not _finite_image_profile_number(v) for v in box) for box in boxes)):
            raise ValueError("neutral cap coordinates must be finite, sorted, original pixel bounds")
        ink, cap = boxes
        if (not x0 <= ink[0] < ink[2] <= x1 or not y0 <= ink[1] < ink[3]-1 < y1
                or not ink[0] <= x <= ink[2]-1
                or cap[0] != ink[0] or cap[2] != ink[2]
                or not ink[1] <= cap[1] < cap[3] <= ink[3]
                or abs(fraction-((cap[1]+cap[3]-1)/2-ink[1])/(ink[3]-1-ink[1])) > 1e-12):
            raise ValueError("neutral cap fraction and rectangles must agree within the original panel")
        index = int(np.searchsorted(edges, x, side="right")-1)
        if index not in profile["observed_bins"]:
            raise ValueError("neutral cap bin needs original observed image support")
        bins.setdefault(index, []).append(fraction)
        previous = x
    if sorted(bins) != observed:
        raise ValueError("neutral cap bins must be derived from the original X coordinates")
    return bins


def _neutral_cap_distance(query, candidate):
    """Exact empirical fraction W1; a missing query-supported bin is undefined."""
    if candidate is None:
        return None
    def bins(geometry):
        edges = np.linspace(query["primary_plot_bounds_px"][0], query["primary_plot_bounds_px"][2], 33)
        result = {}
        for item in geometry["observations"]:
            result.setdefault(int(np.searchsorted(edges, item["x_px"], side="right")-1), []).append(item["fraction"])
        return result
    qbins = _validate_neutral_cap_geometry(query)
    cbins = bins(candidate)
    if any(i not in cbins for i in qbins):
        return None
    distances = []
    for i, q in qbins.items():
        q, c = np.sort(q), np.sort(cbins[i])
        edges = np.unique(np.r_[0., q, c, 1.])
        qcdf = np.searchsorted(q, edges[:-1], side="right")/len(q)
        ccdf = np.searchsorted(c, edges[:-1], side="right")/len(c)
        distances.append(float(np.sum(abs(qcdf-ccdf)*np.diff(edges))))
    return float(np.mean(distances))


def image_x_profile(raw, primary_bounds_px, candle_colors=None, *, scope_limit_px=None, fixed_render_config=None):
    """Observed ink over 32 fixed spatial bins, never a K-line count.

    Bounds are half-open ORIGINAL decoded-image pixel coordinates. The caller
    must supply its actual unpadded primary-panel authority; this helper cannot
    authenticate API semantics. MA/annotations can enter any returned mask.
    """
    with _screenshot_image(raw) as image:
        rgb = np.asarray(image)
    height, width = rgb.shape[:2]
    if (not isinstance(primary_bounds_px, (list, tuple)) or len(primary_bounds_px) != 4
            or not all(_finite_image_profile_number(v) for v in primary_bounds_px)):
        raise ValueError("image profile needs finite original primary-panel bounds")
    left, top, right, bottom = primary_bounds_px
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("image profile primary panel must be inside the original image")
    x0, y0, x1, y1 = map(math.ceil, primary_bounds_px)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("image profile primary panel contains no pixel centres")
    panel = rgb[y0:y1, x0:x1]
    palette_metadata = {}
    palette_masks = _colour_masks(panel, candle_colors, palette_metadata=palette_metadata)
    raw_mask = np.stack(palette_masks).any(axis=0)
    vertical_mask = np.zeros(raw_mask.shape, dtype=bool)
    for mask in palette_masks:
        vertical_mask |= _vertical_profile_mask(mask)
    palette_config = {"kind": "fixed_query_mask_v1", "family": "palette", **palette_metadata, "foreground_rgb": None}
    choices = [(vertical_mask, "actual_vertical_dominant_palette; per-colour contiguous V>H", dict(palette_config, vertical_dominant=True)),
               (raw_mask, "actual_strict_palette", dict(palette_config, vertical_dominant=False))]
    # Eligibility may inspect visible neutral source colours, but every mask
    # and statistic still uses the actual preview-composited panel above.
    achromatic = np.all(panel[..., 0] == panel[..., 1]) and np.all(panel[..., 1] == panel[..., 2])
    contrast_basis = "achromatic"
    if not achromatic:
        with Image.open(io.BytesIO(raw)) as source:
            source = ImageOps.exif_transpose(source)
            if "A" in source.getbands() or "transparency" in source.info:
                rgba = np.asarray(source.crop((x0, y0, x1, y1)).convert("RGBA"))
                visible = rgba[rgba[..., 3] > 0, :3]
                achromatic = (len(visible) > 0 and np.all(visible[:, 0] == visible[:, 1])
                              and np.all(visible[:, 1] == visible[:, 2]))
                contrast_basis = "source_achromatic_alpha"
    if achromatic:
        background = np.median(panel, axis=(0, 1))
        contrast = np.max(np.abs(panel.astype(float) - background), axis=2) >= 60
        if contrast.any():
            colours, counts = np.unique(panel[contrast], axis=0, return_counts=True)
            foreground = colours[int(np.argmax(counts))].tolist()
            contrast_config = {"kind": "fixed_query_mask_v1", "family": "achromatic_contrast60", "palette_rgb": [None, None],
                               "background_rgb": background.tolist(), "foreground_rgb": foreground}
            choices += [(_vertical_profile_mask(contrast), f"actual_vertical_dominant_{contrast_basis}_contrast60; contiguous V>H", dict(contrast_config, vertical_dominant=True)),
                        (contrast, f"actual_{contrast_basis}_background_contrast60", dict(contrast_config, vertical_dominant=False))]
    if fixed_render_config is not None:
        choices = [(_fixed_forward_mask(panel,fixed_render_config),"fixed original mask after scope review",copy.deepcopy(fixed_render_config))]
    last_error = None
    flat_candidates = []
    for mask, basis, render_config in choices:
        ys, xs = np.nonzero(mask)
        xs, ys = xs + x0, ys + y0
        observed, x_px, x_fraction, y_px, counts, variances, extents = [], [], [], [], [], [], []
        edges = np.linspace(left, right, 33)
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            selected = (xs >= a) & (xs < b)
            if not np.any(selected):
                continue
            mean_x = float(xs[selected].mean())
            observed.append(i)
            x_px.append(mean_x)
            x_fraction.append(float((mean_x - left) / (right - left)))
            y_px.append(float(ys[selected].mean()))
            counts.append(int(selected.sum()))
            variances.append(float(np.mean((ys[selected] - y_px[-1]) ** 2)))
            extents.append([int(ys[selected].min()), int(ys[selected].max()) + 1])
        evidence = {"kind": "normalized_image_x_profile_v1", "query_candle_count": None,
                    "query_ohlc": None, "image_feature_bin_count": 32,
                    "observed_bins": observed, "x_fraction": x_fraction, "x_px": x_px,
                    "y_px": y_px, "pixel_counts": counts,
                    "observed_y_variance_px2": variances, "render_config": copy.deepcopy(render_config),
                    "source_image_sha256": hashlib.sha256(raw).hexdigest(),
                    "image_size_px": [width, height],
                    "primary_plot_bounds_px": list(primary_bounds_px),
                    "bounds_coordinate_system": "half_open_original_pixels",
                    "image_x_bounds_px": [left, right], "x_scope": "fixed_image_span",
                    "mask_basis": basis + "; only retained observed pixels; MA and annotations may remain"}
        if len(ys):
            evidence["recall_y_range_px"] = [int(ys.min()), int(ys.max()) + 1]
        # This image-only choice is fixed BEFORE any API direction or candidate
        # score. Missing bins and undefined flat profiles never get filled.
        try:
            _validate_image_x_profile(evidence, 90)
        except ValueError as exc:
            last_error = exc
            # Preserve every legacy success/mask before considering flat ink.
            if len(observed) >= 8 and np.ptp(y_px) == 0 and any(v > 0 for v in variances):
                flat = dict(evidence, forward_statistics="flat_gaussian_w2_v1",
                            observed_y_extents_px=extents)
                try:
                    _validate_image_x_profile(flat, 90)
                except ValueError:
                    pass
                else:
                    flat_candidates.append((flat, render_config, mask))
            continue
        if render_config["family"] == "achromatic_contrast60":
            geometry = _neutral_cap_geometry(panel, primary_bounds_px)
            if geometry is not None and set(geometry["observed_bins"]).issubset(observed):
                evidence["neutral_cap_geometry"] = geometry
                _validate_neutral_cap_geometry(evidence)
        return _finish_image_x_scope(rgb,evidence,mask,scope_limit_px)
    if flat_candidates:
        evidence, render_config, mask = flat_candidates[0]
        if render_config["family"] == "achromatic_contrast60":
            geometry = _neutral_cap_geometry(panel, primary_bounds_px)
            if geometry is not None and set(geometry["observed_bins"]).issubset(evidence["observed_bins"]):
                evidence["neutral_cap_geometry"] = geometry
                _validate_neutral_cap_geometry(evidence)
        return _finish_image_x_scope(rgb,evidence,mask,scope_limit_px)
    raise ValueError("no defined image profile with at least eight observed bins") from last_error


def _image_x_boundary_clip(rgb, profile, panel_mask, limit, *, x_support=None):
    """Fixed-mask paint only. Crossings are not candle or panel authority."""
    height, width = rgb.shape[:2]
    left, top, right, bottom = profile["primary_plot_bounds_px"]
    x0,y0,x1,y1 = map(math.ceil,(left,top,right,bottom))
    limit = [0,0,width,height] if limit is None else list(limit)
    if (len(limit) != 4 or any(type(v) is not int for v in limit)
            or not 0 <= limit[0] <= x0 < x1 <= limit[2] <= width
            or not 0 <= limit[1] <= y0 < y1 <= limit[3] <= height):
        raise ValueError("boundary diagnostic needs the original actual user crop")
    a,b,c,d = limit
    full = np.zeros((height,width),dtype=bool)
    full[b:d,a:c] = _fixed_forward_mask(rgb[b:d,a:c],profile["render_config"])
    if x_support is not None:
        full[:, ~x_support] = False
    crossings, unresolved = [], []
    sides = (("top",((x,y0) for x in range(x0,x1)),(0,-1)),
             ("bottom",((x,y1-1) for x in range(x0,x1)),(0,1)),
             ("left",((x0,y) for y in range(y0,y1)),(-1,0)),
             ("right",((x1-1,y) for y in range(y0,y1)),(1,0)))
    for side,points,(dx,dy) in sides:
        for x,y in points:
            if not panel_mask[y-y0,x-x0]:
                continue
            xx,yy = x+dx,y+dy
            if not a <= xx < c or not b <= yy < d:
                unresolved.append({"side":side,"inside_px":[x,y],"reason":"source_or_user_boundary"})
                continue
            if not full[yy,xx]:
                continue
            tx,ty = xx,yy
            while a <= tx+dx < c and b <= ty+dy < d and full[ty+dy,tx+dx]:
                tx,ty = tx+dx,ty+dy
            ended = a <= tx+dx < c and b <= ty+dy < d
            crossings.append({"side":side,"inside_px":[x,y],"outside_px":[xx,yy],
                              "terminal_px":[tx,ty],"terminal_observed":bool(ended)})
    if not crossings and not unresolved:
        return None
    proposal = None
    if (crossings and not unresolved and all(r["side"] in {"top","bottom"} and r["terminal_observed"] for r in crossings)):
        proposal = [math.floor(left),min([y0]+[r["terminal_px"][1]-1 for r in crossings if r["side"]=="top"]),
                    math.ceil(right),max([y1]+[r["terminal_px"][1]+2 for r in crossings if r["side"]=="bottom"])]
        if (not a <= proposal[0] < proposal[2] <= c or not b <= proposal[1] < proposal[3] <= d
                or any(r["side"]=="top" for r in crossings) and full[proposal[1],x0:x1].any()
                or any(r["side"]=="bottom" for r in crossings) and full[proposal[3]-1,x0:x1].any()):
            proposal = None
    return {"kind":"fixed_mask_boundary_clip_v1","pixel_bounds_px":[x0,y0,x1,y1],
            "allowed_crop_bounds_px":limit,"crossings":crossings,"touch_unresolved":unresolved,
            "proposal_bounds_px":proposal}


def _finish_image_x_scope(rgb, profile, mask, limit):
    clip = _image_x_boundary_clip(rgb,profile,mask,limit)
    if clip is not None:
        profile["boundary_clip"] = clip
        profile.pop("neutral_cap_geometry",None)
    return profile


def _validate_image_x_boundary_clip(profile):
    clip = profile["boundary_clip"]
    size,bounds = profile["image_size_px"],profile["primary_plot_bounds_px"]
    pixel = list(map(math.ceil,bounds))
    limit = clip.get("allowed_crop_bounds_px") if isinstance(clip,dict) else None
    if (not isinstance(clip,dict) or clip.get("kind") != "fixed_mask_boundary_clip_v1"
            or clip.get("pixel_bounds_px") != pixel
            or not isinstance(limit,list) or len(limit)!=4 or any(type(v)is not int for v in limit)
            or not 0<=limit[0]<=pixel[0]<pixel[2]<=limit[2]<=size[0]
            or not 0<=limit[1]<=pixel[1]<pixel[3]<=limit[3]<=size[1]
            or "neutral_cap_geometry" in profile):
        raise ValueError("censored image scope needs actual bounds and cap abstention")
    rows,touches = clip.get("crossings"),clip.get("touch_unresolved")
    if not isinstance(rows,list) or not isinstance(touches,list) or not (rows or touches):
        raise ValueError("boundary clip needs real crossing or unresolved edge evidence")
    moves = {"top":(0,-1),"bottom":(0,1),"left":(-1,0),"right":(1,0)}
    def point(v):
        return isinstance(v,list) and len(v)==2 and all(type(x)is int for x in v)
    for row in rows+touches:
        side,inside = row.get("side"),row.get("inside_px")
        if side not in moves or not point(inside) or not pixel[0]<=inside[0]<pixel[2] or not pixel[1]<=inside[1]<pixel[3]:
            raise ValueError("boundary evidence needs an actual inside pixel")
        dx,dy = moves[side];outside = [inside[0]+dx,inside[1]+dy]
        if ((side=="top" and inside[1]!=pixel[1]) or (side=="bottom" and inside[1]!=pixel[3]-1)
                or (side=="left" and inside[0]!=pixel[0]) or (side=="right" and inside[0]!=pixel[2]-1)):
            raise ValueError("boundary evidence must touch its declared edge")
        available = limit[0]<=outside[0]<limit[2] and limit[1]<=outside[1]<limit[3]
        if row in touches:
            if available or row.get("reason")!="source_or_user_boundary" or "outside_px" in row:
                raise ValueError("unavailable outside pixels cannot prove continuation")
        else:
            terminal = row.get("terminal_px")
            if (not available or row.get("outside_px")!=outside or not point(terminal)
                    or type(row.get("terminal_observed"))is not bool
                    or not limit[0]<=terminal[0]<limit[2] or not limit[1]<=terminal[1]<limit[3]
                    or dx==0 and (terminal[0]!=inside[0] or (terminal[1]-inside[1])*dy<1)
                    or dy==0 and (terminal[1]!=inside[1] or (terminal[0]-inside[0])*dx<1)):
                raise ValueError("continuation needs actual bounded outside and terminal pixels")
    proposal = clip.get("proposal_bounds_px")
    if proposal is not None:
        expected = [math.floor(bounds[0]),min([pixel[1]]+[r["terminal_px"][1]-1 for r in rows if r["side"]=="top"]),
                    math.ceil(bounds[2]),max([pixel[3]]+[r["terminal_px"][1]+2 for r in rows if r["side"]=="bottom"])]
        if (touches or not rows or any(r["side"]not in {"top","bottom"} or not r["terminal_observed"] for r in rows)
                or proposal!=expected or not limit[0]<=proposal[0]<proposal[2]<=limit[2]
                or not limit[1]<=proposal[1]<proposal[3]<=limit[3]):
            raise ValueError("scope proposal must stop at actual terminals plus one background row")


def _validate_image_x_profile(evidence: dict[str, Any], candidate_window_length: int):
    """Image feature bins are not candle slots or a query time grid.

    This numeric matcher validates a caller-owned image descriptor, not image
    bytes or API panel authority. The declared X span may cover only visible
    ink; it must never be presented as the complete screenshot's candle count.
    """
    if not isinstance(evidence, dict) or evidence.get("kind") != "normalized_image_x_profile_v1":
        raise ValueError("image profile needs kind normalized_image_x_profile_v1")
    if ("query_candle_count" not in evidence or evidence["query_candle_count"] is not None
            or "query_ohlc" not in evidence or evidence["query_ohlc"] is not None):
        raise ValueError("image profile must leave query candle count and OHLC unknown")
    if (isinstance(candidate_window_length, (bool, np.bool_))
            or not isinstance(candidate_window_length, (int, np.integer))
            or not 8 <= candidate_window_length <= _MAX_CANDLES):
        raise ValueError(f"candidate_window_length must be an explicit integer in 8..{_MAX_CANDLES}")
    bins = evidence.get("image_feature_bin_count")
    if isinstance(bins, bool) or not isinstance(bins, int) or not 8 <= bins <= 1024:
        raise ValueError("image_feature_bin_count must be an integer in 8..1024")
    observed = evidence.get("observed_bins")
    if (not isinstance(observed, (list, tuple)) or not 8 <= len(observed) <= bins
            or any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < bins for v in observed)
            or any(a >= b for a, b in zip(observed, observed[1:]))):
        raise ValueError("observed_bins needs increasing feature IDs, not candle positions")
    arrays = []
    for key in ("x_fraction", "y_px"):
        values = evidence.get(key)
        if (not isinstance(values, (list, tuple)) or len(values) != len(observed)
                or any(not _finite_image_profile_number(v) for v in values)):
            raise ValueError(f"{key} needs finite original image statistics for observed bins only")
        arrays.append(np.asarray(values, dtype=np.float64))
    x, y = arrays
    if (np.any(x < 0) or np.any(x >= 1) or np.any(np.diff(x) <= 0)
            or any(not i / bins <= v < (i + 1) / bins for i, v in zip(observed, x))):
        raise ValueError("x_fraction must remain inside its declared image feature bin")
    counts = evidence.get("pixel_counts")
    if (not isinstance(counts, (list, tuple)) or len(counts) != len(observed)
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 or not _finite_image_profile_number(v) for v in counts)):
        raise ValueError("observed feature bins need positive actual pixel counts")
    digest = evidence.get("source_image_sha256")
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in digest)):
        raise ValueError("image profile needs original image SHA256")
    size, bounds = evidence.get("image_size_px"), evidence.get("image_x_bounds_px")
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 2 or not _finite_image_profile_number(v) for v in size)
            or not isinstance(bounds, (list, tuple)) or len(bounds) != 2
            or any(not _finite_image_profile_number(v) for v in bounds)
            or not 0 <= bounds[0] < bounds[1] <= size[0]
            or evidence.get("x_scope") not in {"observed_ink_extent", "fixed_image_span"}):
        raise ValueError("image profile needs explicit original X bounds and their span basis")
    if sum(counts) > size[0] * size[1]:
        raise ValueError("observed pixel counts cannot exceed the original image area")
    if evidence.get("x_scope") == "fixed_image_span":
        primary = evidence.get("primary_plot_bounds_px")
        if (not isinstance(primary, (list, tuple)) or len(primary) != 4
                or not all(_finite_image_profile_number(v) for v in primary)
                or not 0 <= primary[0] < primary[2] <= size[0]
                or not 0 <= primary[1] < primary[3] <= size[1]
                or list(bounds) != [primary[0], primary[2]]
                or evidence.get("bounds_coordinate_system") != "half_open_original_pixels"
                or np.any(y < primary[1]) or np.any(y >= primary[3])):
            raise ValueError("fixed image profile needs its actual half-open primary-panel bounds")
    if np.any(y < 0) or np.any(y >= size[1]):
        raise ValueError("observed image y must be inside the original image")
    if ("observed_y_variance_px2" in evidence or "render_config" in evidence
            or "recall_y_range_px" in evidence or "neutral_cap_geometry" in evidence
            or "forward_statistics" in evidence or "observed_y_extents_px" in evidence):
        _validate_forward_profile_fields(evidence)
    if "boundary_clip" in evidence:
        _validate_image_x_boundary_clip(evidence)
    relative = y - y[0]
    scale = float(np.max(np.abs(relative)))
    if not scale > 0:
        if evidence.get("forward_statistics") == "flat_gaussian_w2_v1":
            return np.asarray(observed), bins, None, x, int(candidate_window_length)
        raise ValueError("flat image profile has no defined correlation")
    unit = relative / scale
    unit -= unit.mean()
    return np.asarray(observed), bins, unit / np.linalg.norm(unit), x, int(candidate_window_length)


def _grid_forward_spec(evidence):
    """Numeric drawing contract only; the server must own image/layout authority."""
    statistics = evidence.get("forward_statistics") if isinstance(evidence, dict) else None
    positions, length, unit = _validate_pixel_evidence(
        evidence, require_correlation=statistics != "gaussian_w2_v1")
    if "forward_statistics" in evidence and statistics != "gaussian_w2_v1":
        raise ValueError("unsupported grid forward statistics")
    config = evidence.get("forward_render_config")
    keys = {"kind", "family", "palette_rgb", "background_rgb", "foreground_rgb",
            "vertical_dominant", "horizontal_limit_px"}
    def rgb(value):
        return (isinstance(value, (list, tuple)) and len(value) == 3
                and all(_finite_image_profile_number(v) and 0 <= v <= 255 for v in value))
    if (not isinstance(config, dict) or set(config) != keys
            or config["kind"] != "fixed_query_mask_v1" or config["family"] != "palette"
            or type(config["vertical_dominant"]) is not bool
            or config["foreground_rgb"] is not None or not rgb(config["background_rgb"])
            or not isinstance(config["palette_rgb"], (list, tuple)) or len(config["palette_rgb"]) != 2
            or all(v is None for v in config["palette_rgb"])
            or any(v is not None and not rgb(v) for v in config["palette_rgb"])):
        raise ValueError("grid forward reference needs its fixed original palette mask")
    if any(v is not None and np.linalg.norm(np.asarray(v)-config["background_rgb"]) < 40
           for v in config["palette_rgb"]):
        raise ValueError("grid forward palette must remain foreground")
    proof = evidence["image_proof"]
    layout = proof.get("grid_provenance")
    if (not isinstance(layout, dict) or layout.get("kind") != "supported_candle_layout_v1"
            or type(layout.get("length")) is not int or layout["length"] != length
            or layout.get("image_size_px") != list(proof["image_size_px"])
            or layout.get("coordinate_system") != "extraction_crop_pixels"):
        raise ValueError("grid forward reference needs its original supported layout")
    origin, step, offset = (layout.get(k) for k in ("origin_px", "step_px", "x_offset_px"))
    if not all(_finite_image_profile_number(v) for v in (origin, step, offset)) or step <= 0:
        raise ValueError("grid forward layout needs finite original axes")
    limit = config["horizontal_limit_px"]
    if (config["vertical_dominant"] and (not _finite_image_profile_number(limit) or limit != step)
            or not config["vertical_dominant"] and limit is not None):
        raise ValueError("grid forward mask must keep exactly the original grid-width rule")
    left, top, right, bottom = proof["primary_plot_bounds_px"]
    x0, y0, x1, y1 = math.ceil(left), math.ceil(top), math.floor(right)+1, math.floor(bottom)+1
    centers = offset + origin + step * np.arange(length)
    if not np.isfinite(centers).all():
        raise ValueError("grid forward axes overflow")
    edges = np.r_[centers[0]-step/2, (centers[:-1]+centers[1:])/2, centers[-1]+step/2]
    if not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("grid forward cells must retain their original order")
    width = max(1, int(round(step*7/12)))
    axes = np.rint(centers)
    starts, ends = axes-width//2, axes-width//2+width
    clipped_left, clipped_right = np.maximum(starts,x0), np.minimum(ends,x1)
    visible = clipped_right > clipped_left
    if np.any(visible & ((clipped_left < np.ceil(edges[:-1])) | (clipped_right > np.ceil(edges[1:])))):
        raise ValueError("fixed candidate body cannot be assigned to its original single cell")
    if config["vertical_dominant"]:
        # Without a blank column, neighbouring caps could join and change H.
        active = np.flatnonzero(visible)
        if np.any(starts[active[1:]] <= ends[active[:-1]]):
            raise ValueError("fixed candidate strokes cannot independently retain the selected mask")
    body_width = np.maximum(clipped_right-clipped_left,0)
    side_count = ((starts >= x0) & (starts < x1)).astype(int)
    side_count += ((ends-1 >= x0) & (ends-1 < x1) & (ends-1 != starts))
    wick = (axes >= x0) & (axes < x1) & (axes >= np.ceil(edges[:-1])) & (axes < np.ceil(edges[1:]))
    if np.any((body_width[positions] == 0) & ~wick[positions]):
        raise ValueError("a query-supported cell has no comparable candidate paint")
    spec = {"positions":positions,"length":length,"unit":unit,"y0":y0,"y1":y1,
            "body_width":body_width[positions],"side_count":side_count[positions],"wick":wick[positions],
            "width":width,"step":step,"centers":centers,"config":copy.deepcopy(config)}
    if statistics is not None:
        slots = evidence.get("slot_statistics")
        if not isinstance(slots, (list, tuple)) or len(slots) != length:
            raise ValueError("grid W2 needs original statistics for every time slot")
        observed = set(positions.tolist())
        variances, extents = [], []
        for i, slot in enumerate(slots):
            if i not in observed:
                if slot is not None:
                    raise ValueError("unobserved grid slots must retain null statistics")
                continue
            if not isinstance(slot, dict):
                raise ValueError("observed grid slots need their original row counts")
            rows = slot.get("row_counts")
            columns = max(0, min(x1, math.ceil(edges[i+1])) - max(x0, math.ceil(edges[i])))
            if (not isinstance(rows, (list, tuple)) or not rows
                    or any(not isinstance(row, (list, tuple)) or len(row) != 2
                           or any(type(v) is not int for v in row)
                           or not y0 <= row[0] < y1 or not 0 < row[1] <= columns for row in rows)
                    or any(a[0] >= b[0] for a, b in zip(rows, rows[1:]))):
                raise ValueError("grid W2 needs ordered actual integer row counts inside each cell")
            row_y, counts = np.asarray(rows, dtype=np.int64).T
            count = int(counts.sum())
            mean = float(np.sum(row_y * counts) / count)
            variance = float(np.sum(counts * (row_y - mean) ** 2) / count)
            extent = slot.get("painted_y_extent_px")
            j = len(variances)
            if (type(slot.get("pixel_count")) is not int or slot["pixel_count"] != count
                    or not _finite_image_profile_number(slot.get("centroid_y_px"))
                    or slot["centroid_y_px"] != mean or evidence["y_px"][j] != mean
                    or not _finite_image_profile_number(slot.get("central_second_moment_y_px2"))
                    or slot["central_second_moment_y_px2"] != variance
                    or not isinstance(extent, (list, tuple)) or len(extent) != 2
                    or any(type(v) is not int for v in extent)
                    or list(extent) != [int(row_y[0]), int(row_y[-1])]):
                raise ValueError("grid W2 statistics must match the original literal row counts")
            variances.append(variance)
            extents.append(extent)
        if unit is None and not any(variance > 0 for variance in variances):
            raise ValueError("flat grid W2 needs actual within-cell spread")
        lower, upper = min(e[0] for e in extents), max(e[1] for e in extents) + 1
        span = upper - lower
        spec.update(statistics=statistics, query_y_range_px=[lower, upper],
                    query_mean=(np.asarray(evidence["y_px"]) - lower) / span,
                    query_std=np.sqrt(variances) / span)
    return spec


def _grid_forward_ink_statistics(block, spec, style, include_variance=False):
    """Exact integer Pillow body/1px-wick count and first moment per observed cell."""
    if style not in _FORWARD_IMAGE_STYLES:
        raise ValueError("style must be one fixed whole-window FF/HF/FH/HH choice")
    observed = np.asarray(block[:,:,spec["positions"]],float)
    low, high = observed[:,2].min(axis=1), observed[:,1].max(axis=1)
    with np.errstate(over="ignore",divide="ignore",invalid="ignore"):
        span = high-low
        defined = np.isfinite(span) & (span > 0)
        coordinates = spec["y1"]-.05*(spec["y1"]-spec["y0"])-np.divide(
            observed-low[:,None,None],span[:,None,None],
            out=np.zeros_like(observed),where=defined[:,None,None])*.90*(spec["y1"]-spec["y0"])
    y = np.rint(coordinates)
    a,b = np.minimum(y[:,0],y[:,3]),np.maximum(y[:,0],y[:,3])
    def stroke(first,last):
        lo,hi = np.maximum(first,spec["y0"]),np.minimum(last,spec["y1"]-1)
        count = np.maximum(hi-lo+1,0)
        return count,count*(lo+hi)/2
    body_count,body_moment = stroke(a,b)
    filled_count = body_count*spec["body_width"]
    filled_moment = body_moment*spec["body_width"]
    top_count,top_moment = stroke(a,a)
    bottom_count,bottom_moment = stroke(b,b)
    bottom_count,bottom_moment = np.where(a==b,0,bottom_count),np.where(a==b,0,bottom_moment)
    side_count,side_moment = stroke(a+1,b-1)
    hollow_count = (top_count+bottom_count)*spec["body_width"]+side_count*spec["side_count"]
    hollow_moment = (top_moment+bottom_moment)*spec["body_width"]+side_moment*spec["side_count"]
    filled = np.where(observed[:,3] >= observed[:,0],style[0]=="F",style[1]=="F")
    count = np.where(filled,filled_count,hollow_count)
    moment = np.where(filled,filled_moment,hollow_moment)
    for first,last in ((y[:,1],a-1),(b+1,y[:,2])):
        mass,total = stroke(first,last)
        count += mass*spec["wick"]
        moment += total*spec["wick"]
    means = np.divide(moment,count,out=np.full_like(moment,np.nan),where=(count>0)&defined[:,None])
    if not include_variance:
        return count,means
    # The variance of each consecutive integer-row stroke is (n*n-1)/12.
    # Sum its exact discrete second central moment about the final ink mean;
    # this avoids subtracting two large raw second moments near the panel edge.
    def stroke_variance(first, last, multiplicity):
        lo, hi = np.maximum(first,spec["y0"]), np.minimum(last,spec["y1"]-1)
        n = np.maximum(hi-lo+1,0)
        mass = n*multiplicity
        central = mass*((n*n-1)/12 + ((lo+hi)/2-means)**2)
        return central, np.where(mass>0,lo,np.inf), np.where(mass>0,hi+1,-np.inf)
    body = stroke_variance(a,b,spec["body_width"])
    caps = [stroke_variance(a,a,spec["body_width"]),
            stroke_variance(b,b,spec["body_width"]*(a!=b)),
            stroke_variance(a+1,b-1,spec["side_count"])]
    hollow = (sum(item[0] for item in caps),
              np.minimum.reduce([item[1] for item in caps]),
              np.maximum.reduce([item[2] for item in caps]))
    central = np.where(filled,body[0],hollow[0])
    lower = np.where(filled,body[1],hollow[1])
    upper = np.where(filled,body[2],hollow[2])
    for first,last in ((y[:,1],a-1),(b+1,y[:,2])):
        addition,lo,hi = stroke_variance(first,last,spec["wick"])
        central += addition
        lower,upper = np.minimum(lower,lo),np.maximum(upper,hi)
    variance = np.divide(central,count,out=np.full_like(central,np.nan),where=(count>0)&defined[:,None])
    return count,means,variance,np.stack((lower,upper),axis=-1)


def _grid_forward_w2_distances(spec, count, means, variance, extents):
    """Same fixed observed slots and each raster's actual [minY,maxY+1) span."""
    lower,upper = extents[:,:,0].min(axis=1),extents[:,:,1].max(axis=1)
    span = upper-lower
    valid = ((count>0).all(axis=1) & np.isfinite(means).all(axis=1)
             & np.isfinite(variance).all(axis=1) & (variance>=0).all(axis=1)
             & np.isfinite(span) & (span>0))
    with np.errstate(invalid="ignore",divide="ignore"):
        normalized_mean = (means-lower[:,None])/span[:,None]
        normalized_std = np.sqrt(variance)/span[:,None]
        distances = np.mean(np.hypot(normalized_mean-spec["query_mean"],
                                    normalized_std-spec["query_std"]),axis=1)
    return np.where(valid,distances,np.inf)


def grid_forward_pixel_w2(evidence, values, style="FF"):
    """One-window diagnostic; query data remain observed pixels, not OHLC."""
    spec = _grid_forward_spec(evidence)
    if spec.get("statistics") != "gaussian_w2_v1":
        raise ValueError("grid W2 needs explicit gaussian_w2_v1 statistics")
    # Reuse the unchanged legacy candidate geometry/finite-value validation.
    correlation = grid_forward_pixel_correlation(evidence,values,style)
    array = np.asarray(values,dtype=float)
    count,means,variance,extents = _grid_forward_ink_statistics(array.T[None],spec,style,include_variance=True)
    distance = float(_grid_forward_w2_distances(spec,count,means,variance,extents)[0])
    if not math.isfinite(distance):
        return None
    return {"distance":distance,"mean_correlation":correlation,"style":style,
            "definition":"observed-slot normalized ink mean and standard deviation",
            "aggregation":"mean_euclidean_normalized_mean_std",
            "query_y_range_px":spec["query_y_range_px"],
            "candidate_y_range_px":[int(extents[0,:,0].min()),int(extents[0,:,1].max())],
            "palette_assumption":"fixed_original_palette_union; candidate themes do not certify query polarity"}


def grid_forward_pixel_correlation(evidence, values, style="FF"):
    """Single-window diagnostic using only actual image slots and actual candidate OHLC."""
    spec = _grid_forward_spec(evidence)
    array = np.asarray(values)
    if array.dtype.kind == "b":
        raise ValueError("candidate OHLC cannot be boolean")
    try:
        array = np.asarray(values,dtype=float)
    except (TypeError,ValueError,OverflowError) as exc:
        raise ValueError("candidate needs finite actual OHLC") from exc
    if (array.shape != (spec["length"],4) or not np.isfinite(array).all()
            or np.any(array[:,1] < np.maximum(array[:,0],array[:,3]))
            or np.any(array[:,2] > np.minimum(array[:,0],array[:,3]))):
        raise ValueError("candidate needs one valid actual OHLC row per original slot")
    if spec["unit"] is None:
        return None  # Undefined secondary diagnostic, never a fake coefficient.
    _,means = _grid_forward_ink_statistics(array.T[None],spec,style)
    centered = means[0]-means[0].mean()
    norm = np.linalg.norm(centered)
    return float(np.clip(centered@spec["unit"]/norm,-1,1)) if norm>0 and np.isfinite(norm) else None


def _best_grid_forward_window(spec, bars, valid_windows=None, chunk_size=2048):
    length = spec["length"]
    if len(bars)<length:
        return math.inf,-1,0,None
    windows = np.lib.stride_tricks.sliding_window_view(bars,length,axis=0)
    count = len(windows)
    if valid_windows is not None:
        valid_windows = np.asarray(valid_windows,dtype=bool)
        if valid_windows.shape != (count,):
            raise ValueError("valid_windows must have one entry per candidate window")
    best_distance,best_start,best_style = math.inf,-1,None
    for offset in range(0,count,chunk_size):
        starts = np.arange(offset,min(offset+chunk_size,count))
        if valid_windows is not None:starts=starts[valid_windows[starts]]
        if not len(starts):continue
        for style in _FORWARD_IMAGE_STYLES:
            if spec.get("statistics") == "gaussian_w2_v1":
                stats = _grid_forward_ink_statistics(windows[starts],spec,style,include_variance=True)
                distances = _grid_forward_w2_distances(spec,*stats)
            else:
                _,means = _grid_forward_ink_statistics(windows[starts],spec,style)
                centered = means-means.mean(axis=1,keepdims=True)
                norm = np.linalg.norm(centered,axis=1)
                coefficients = np.full(len(starts),-np.inf)
                np.divide(centered@spec["unit"],norm,out=coefficients,where=(norm>0)&np.isfinite(norm))
                np.clip(coefficients,-1,1,out=coefficients,where=np.isfinite(coefficients))
                distances = 1-coefficients
            local=int(np.argmin(distances));value=float(distances[local]);start=int(starts[local])
            if value<best_distance or value==best_distance and start<best_start:
                best_distance,best_start,best_style=value,start,style
    return best_distance,best_start,count if valid_windows is None else int(valid_windows.sum()),best_style


def _best_pixel_evidence_window(query_unit: np.ndarray, bars: np.ndarray,
                                positions: np.ndarray, length: int,
                                valid_windows: np.ndarray | None = None,
                                chunk_size: int = 2048, *,
                                image_x_fractions: np.ndarray | None = None) -> tuple[float, int, int]:
    """Correlate observed image y with real database body midpoints.

    Image y increases downward, hence the negative Pearson correlation. Only
    observed pixel positions participate; this does not recover query OHLC or
    measure candlestick shape, amplitude, returns or a percentage similarity.
    """
    if len(bars) < length:
        return math.inf, -1, 0
    windows = np.lib.stride_tricks.sliding_window_view(bars, length, axis=0)
    count = len(windows)
    if valid_windows is not None:
        valid_windows = np.asarray(valid_windows, dtype=bool)
        if valid_windows.shape != (count,):
            raise ValueError("valid_windows must have one entry per candidate window")
    if image_x_fractions is not None:
        # Only the real DB candidate is sampled/interpolated at image-feature
        # coordinates. No missing query bin, price or time slot is generated.
        t = np.clip(image_x_fractions * length - .5, 0, length - 1)
        left = np.floor(t).astype(int)
        right = np.minimum(left + 1, length - 1)
        mix = t - left
    best_distance, best_start = math.inf, -1
    for start in range(0, count, chunk_size):
        block = windows[start:start + chunk_size]
        indices = None
        if valid_windows is not None:
            indices = np.flatnonzero(valid_windows[start:start + chunk_size])
            if not len(indices):
                continue
            block = block[indices]
        # Half each finite endpoint before adding, avoiding midpoint overflow.
        if image_x_fractions is None:
            values = .5 * block[:, 0, positions] + .5 * block[:, 3, positions]
        else:
            a = .5 * block[:, 0, left] + .5 * block[:, 3, left]
            b = .5 * block[:, 0, right] + .5 * block[:, 3, right]
            values = a * (1 - mix) + b * mix
        scale = np.max(np.abs(values), axis=1, keepdims=True)
        values = np.divide(values, scale, out=np.zeros_like(values), where=scale > 0)
        centred = values - values.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(centred, axis=1)
        correlations = np.full(len(values), -np.inf)
        np.divide(-(centred @ query_unit), norm, out=correlations, where=norm > 0)
        correlations = np.clip(correlations, -1., 1., out=correlations,
                               where=np.isfinite(correlations))
        distances = 1. - correlations
        local = int(np.argmin(distances))
        value = float(distances[local])
        if value < best_distance:
            best_distance = value
            best_start = start + (local if indices is None else int(indices[local]))
    return best_distance, best_start, count if valid_windows is None else int(valid_windows.sum())


def _validate_forward_profile_fields(profile):
    variance = profile.get("observed_y_variance_px2")
    observed = profile.get("observed_bins", [])
    config = profile.get("render_config")
    if (not isinstance(variance, (list, tuple)) or len(variance) != len(observed)
            or any(not _finite_image_profile_number(v) or v < 0 for v in variance)
            or not isinstance(config, dict) or config.get("kind") != "fixed_query_mask_v1"
            or config.get("family") not in {"palette", "achromatic_contrast60"}
            or type(config.get("vertical_dominant")) is not bool):
        raise ValueError("forward comparison needs actual variances and a fixed query mask")
    def rgb(value):
        return isinstance(value, (list, tuple)) and len(value) == 3 and all(_finite_image_profile_number(v) and 0 <= v <= 255 for v in value)
    palettes = config.get("palette_rgb")
    if (not rgb(config.get("background_rgb")) or not isinstance(palettes, (list, tuple)) or len(palettes) != 2
            or any(value is not None and not rgb(value) for value in palettes)):
        raise ValueError("forward mask needs fixed actual RGB configuration")
    if config["family"] == "palette":
        if all(value is None for value in palettes) or config.get("foreground_rgb") is not None:
            raise ValueError("palette mask needs an actually observed or supplied palette")
    elif any(value is not None for value in palettes) or not rgb(config.get("foreground_rgb")) or max(abs(a-b) for a,b in zip(config["foreground_rgb"],config["background_rgb"])) < 60:
        raise ValueError("achromatic mask needs its actual preview foreground contrast")
    if profile.get("x_scope") != "fixed_image_span" or profile.get("image_feature_bin_count") != 32:
        raise ValueError("forward renderer needs the fixed 32-bin original primary span")
    height = profile["primary_plot_bounds_px"][3] - profile["primary_plot_bounds_px"][1]
    if any(v > height * height / 4 + 1e-8 for v in variance):
        raise ValueError("observed variance cannot exceed the original panel range")
    if "recall_y_range_px" in profile:
        bounds = profile["recall_y_range_px"]
        primary = profile["primary_plot_bounds_px"]
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or any(type(v) is not int or not _finite_image_profile_number(v) for v in bounds)
                or not math.ceil(primary[1]) <= bounds[0] < bounds[1] <= math.ceil(primary[3])):
            raise ValueError("recall range needs actual half-open integer Y support")
        low, high = bounds[0], bounds[1] - 1
        if (any(not low <= value <= high for value in profile["y_px"])
                or any(v > (high-low)**2/4 + 1e-8 for v in variance)
                or any(v > (mean-low)*(high-mean) + 1e-8 for mean, v in zip(profile["y_px"], variance))):
            raise ValueError("recall means and variance must fit their actual Y support")


    if "forward_statistics" in profile or "observed_y_extents_px" in profile:
        extents = profile.get("observed_y_extents_px")
        primary = profile["primary_plot_bounds_px"]
        if (profile.get("forward_statistics") != "flat_gaussian_w2_v1"
                or not isinstance(extents, (list, tuple)) or len(extents) != len(observed)
                or not profile["y_px"] or any(y != profile["y_px"][0] for y in profile["y_px"])
                or not any(v > 0 for v in variance)):
            raise ValueError("flat image W2 needs its explicit marker and actual nonzero spread")
        edges = np.linspace(primary[0],primary[2],33)
        for j, (extent, mean, var) in enumerate(zip(extents, profile["y_px"], variance)):
            columns = math.ceil(edges[observed[j]+1])-math.ceil(edges[observed[j]])
            count = profile["pixel_counts"][j]
            if (not isinstance(extent, (list, tuple)) or len(extent) != 2
                    or any(type(v) is not int for v in extent)
                    or not math.ceil(primary[1]) <= extent[0] < extent[1] <= math.ceil(primary[3])
                    or not extent[0] <= mean <= extent[1]-1
                    or var > (mean-extent[0])*(extent[1]-1-mean) + 1e-8
                    or var == 0 and extent[1]-extent[0] != 1
                    or count == 1 and (extent[1]-extent[0] != 1 or var != 0)
                    or count > columns*(extent[1]-extent[0])):
                raise ValueError("flat image W2 moments need their actual per-bin integer extents")
        if profile.get("recall_y_range_px") != [min(e[0] for e in extents), max(e[1] for e in extents)]:
            raise ValueError("flat image W2 range must use only observed bins")
    if "neutral_cap_geometry" in profile:
        _validate_neutral_cap_geometry(profile)


def _fixed_forward_mask(panel, config):
    """Use the query's selected palette/family and raw-or-vertical rule once."""
    if config["family"] == "achromatic_contrast60":
        mask = np.max(np.abs(panel.astype(float) - config["background_rgb"]), axis=2) >= 60
        return _vertical_profile_mask(mask) if config["vertical_dominant"] else mask
    mask = np.zeros(panel.shape[:2], dtype=bool)
    values = panel.astype(float)
    for colour in config["palette_rgb"]:
        if colour is None:
            continue
        part = np.sum((values - colour) ** 2, axis=2) <= 25 ** 2
        mask |= _vertical_profile_mask(part, horizontal_limit=config.get("horizontal_limit_px")) if config["vertical_dominant"] else part
    return mask


def _forward_observed_x_support(profile, length):
    """Original rounded raster columns contributing to query-observed X bins."""
    left, _, right, _ = profile["primary_plot_bounds_px"]
    x0, x1 = math.ceil(left), math.ceil(right)
    step = (right-left)/length
    width = max(1, int(round(step*7/12)))
    axes = np.rint(left+(np.arange(length)+.5)*step).astype(int)
    starts, ends = axes-width//2, axes-width//2+width
    columns = np.arange(x0,x1)
    edges = np.linspace(left,right,33)
    visible = np.zeros(len(columns),dtype=bool)
    for i in profile["observed_bins"]:
        visible |= (columns >= edges[i]) & (columns < edges[i+1])
    prefix = np.r_[0,np.cumsum(visible)]
    a,b = np.clip(starts-x0,0,len(columns)), np.clip(ends-x0,0,len(columns))
    body = prefix[b] > prefix[a]
    wick = (axes >= x0) & (axes < x1)
    wick[wick] &= visible[axes[wick]-x0]
    return body, wick


def _forward_image_profile(profile, values, style):
    """Rasterize a real DB window at original pixel resolution inside its panel.

    Candidate geometry is frozen: 5% Y padding, 7/12-cell bodies, 1px wicks.
    A style applies to the whole window, never individual best-fitting bars.
    No query OHLC/count or price scale is inferred.
    """
    if style not in {"FF", "HF", "FH", "HH"}:
        raise ValueError("style must be one whole-window FF/HF/FH/HH choice")
    array = np.asarray(values)
    if array.dtype.kind == "b":
        raise ValueError("candidate OHLC cannot be boolean")
    try:
        values = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("candidate needs a finite OHLC ndarray") from exc
    if values.ndim != 2 or values.shape[1:] != (4,) or not _MIN_CANDLES <= len(values) <= _MAX_CANDLES or not np.isfinite(values).all():
        raise ValueError("candidate needs 8..1024 finite actual OHLC rows")
    if (np.any(values[:,1] < np.maximum(values[:,0],values[:,3])) or np.any(values[:,2] > np.minimum(values[:,0],values[:,3]))):
        raise ValueError("invalid candidate OHLC relationship")
    flat_w2 = profile.get("forward_statistics") == "flat_gaussian_w2_v1"
    body_observed, wick_observed = (None, None)
    if flat_w2:
        body_observed, wick_observed = _forward_observed_x_support(profile,len(values))
        low = float(np.minimum(np.where(body_observed,np.minimum(values[:,0],values[:,3]),np.inf),
                               np.where(wick_observed,values[:,2],np.inf)).min())
        high = float(np.maximum(np.where(body_observed,np.maximum(values[:,0],values[:,3]),-np.inf),
                                np.where(wick_observed,values[:,1],-np.inf)).max())
    else:
        low, high = float(values[:,2].min()), float(values[:,1].max())
    span = high - low
    if not math.isfinite(span) or span <= 0:
        return None
    left, top, right, bottom = profile["primary_plot_bounds_px"]
    x0,y0,x1,y1 = map(math.ceil,(left,top,right,bottom))
    config = profile["render_config"]
    if config["family"] == "palette":
        colours = config["palette_rgb"]
        available = [colour for colour in colours if colour is not None]
        # One observed ink is a fixed global candidate theme, not a new query colour.
        if len(available) == 1:
            colours = [available[0], available[0]]
            palette_assumption = "single_observed_ink_monochrome"
        else:
            palette_assumption = "two_fixed_query_palettes"
    else:
        colours = [config["foreground_rgb"]] * 2
        palette_assumption = "fixed_achromatic_contrast60"
    image = Image.new("RGB", (x1-x0,y1-y0), tuple(int(round(v)) for v in config["background_rgb"]))
    draw = ImageDraw.Draw(image)
    step = (right-left) / len(values)
    width = max(1,int(round(step*7/12)))
    def y(value):
        return int(round(bottom-.05*(bottom-top)-(value-low)/span*.90*(bottom-top))) - y0
    for i,(op,hi,lo,cl) in enumerate(values):
        if flat_w2 and not body_observed[i] and not wick_observed[i]:
            continue
        index = 0 if cl >= op else 1
        colour = tuple(int(round(v)) for v in colours[index])
        center = int(round(left+(i+.5)*step)) - x0
        a,b = sorted((y(op),y(cl)))
        xleft = center-width//2
        if not flat_w2 or wick_observed[i]:
            draw.line((center,y(hi),center,y(lo)),fill=colour,width=1)
        if a == b:
            # A zero-height hollow rectangle adds false side pixels in Pillow.
            draw.line((xleft,a,xleft+width-1,b),fill=colour,width=1)
        else:
            draw.rectangle((xleft,a,xleft+width-1,b),outline=colour,
                           fill=colour if style[index] == "F" else tuple(int(round(v)) for v in config["background_rgb"]),width=1)
    mask = _fixed_forward_mask(np.asarray(image),config)
    yy,xx = np.nonzero(mask);yy,xx = yy+y0,xx+x0
    edges = np.linspace(left,right,33)
    observed,means,counts,variance,extents = [],[],[],[],[]
    for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        selected = yy[(xx>=a)&(xx<b)]
        if not len(selected):
            continue
        observed.append(i);counts.append(len(selected));means.append(float(selected.mean()))
        variance.append(float(np.mean((selected-means[-1])**2)))
        if flat_w2:
            extents.append([int(selected.min()),int(selected.max())+1])
    result = {"observed_bins":observed,"y_px":means,"pixel_counts":counts,"observed_y_variance_px2":variance,
              "render_palette_assumption":palette_assumption}
    if flat_w2:
        result["observed_y_extents_px"] = extents
    if "neutral_cap_geometry" in profile:
        result["neutral_cap_geometry"] = _neutral_cap_geometry(np.asarray(image), profile["primary_plot_bounds_px"])
    return result



_FORWARD_IMAGE_STYLES = ("FF", "HF", "FH", "HH")


def validate_forward_image_profile(profile):
    """Validate rich query evidence. Old profiles stay valid for the old route."""
    _validate_image_x_profile(profile, 90)
    _validate_forward_profile_fields(profile)


def forward_image_profile_loss(profile, ohlc_ndarray, style):
    """Base mean/mass/spread plus damped adjacent-direction floor, not accuracy.

    Only candidates not excluded by a conservative lower bound are rendered. Candidate OHLC is real
    DB data; the query remains original image pixels with unknown candle count.
    """
    validate_forward_image_profile(profile)
    candidate = _forward_image_profile(profile,ohlc_ndarray,style)
    if candidate is None:
        return None
    qid = {value:i for i,value in enumerate(profile["observed_bins"])}
    cid = {value:i for i,value in enumerate(candidate["observed_bins"])}
    # The query normalization is fixed over every observed query bin.
    # Missing candidate ink must not discard a difficult observed query bin.
    if any(value not in cid for value in qid):
        return None
    common = list(qid)
    qi,ci = np.asarray([qid[v] for v in common]),np.asarray([cid[v] for v in common])
    if profile.get("forward_statistics") == "flat_gaussian_w2_v1":
        qext=np.asarray(profile["observed_y_extents_px"],dtype=float)[qi]
        cext=np.asarray(candidate["observed_y_extents_px"],dtype=float)[ci]
        qlow,qhigh=float(qext[:,0].min()),float(qext[:,1].max())
        clow,chigh=float(cext[:,0].min()),float(cext[:,1].max())
        qspan,cspan=qhigh-qlow,chigh-clow
        if not qspan > 0 or not cspan > 0:
            return None
        qmean=(np.asarray(profile["y_px"])[qi]-qlow)/qspan
        cmean=(np.asarray(candidate["y_px"])[ci]-clow)/cspan
        qstd=np.sqrt(np.asarray(profile["observed_y_variance_px2"])[qi])/qspan
        cstd=np.sqrt(np.asarray(candidate["observed_y_variance_px2"])[ci])/cspan
        distance=float(np.mean(np.hypot(qmean-cmean,qstd-cstd)))
        result={"distance":distance,"components":{"gaussian_w2_distance":distance},
                "mean_correlation":None,"style":style,"observed_common_bins":len(common),
                "query_observed_bins":len(qid),"render_palette_assumption":candidate["render_palette_assumption"],
                "definition":"observed-bin normalized ink mean and standard deviation",
                "aggregation":"mean_euclidean_normalized_mean_std",
                "query_y_range_px":[int(qlow),int(qhigh)],"candidate_y_range_px":[int(clow),int(chigh)]}
    else:
        qy,cy = np.asarray(profile["y_px"])[qi],np.asarray(candidate["y_px"])[ci]
        qcent,ccent = qy-qy.mean(),cy-cy.mean()
        qscale,cscale = float(np.mean(qcent*qcent)),float(np.mean(ccent*ccent))
        if min(qscale,cscale) <= 0:
            return None
        correlation = float(np.clip(np.dot(qcent,ccent)/(np.linalg.norm(qcent)*np.linalg.norm(ccent)),-1,1))
        mean_loss = (1-correlation)/2
        qmass = np.asarray(profile["pixel_counts"],float);qmass /= qmass.sum()
        cmass = np.asarray([candidate["pixel_counts"][cid[v]] if v in cid else 0 for v in profile["observed_bins"]],float)
        cmass /= cmass.sum()
        mass_loss = float(np.clip(1-np.sqrt(qmass*cmass).sum(),0,1))
        qvar = np.asarray(profile["observed_y_variance_px2"])[qi]/qscale
        cvar = np.asarray(candidate["observed_y_variance_px2"])[ci]/cscale
        delta = float(np.mean(np.abs(np.log1p(qvar)-np.log1p(cvar))))
        spread_loss = delta/(1+delta)
        components = {"mean_loss":mean_loss,"mass_loss":mass_loss,"spread_loss":spread_loss}
        result = {"distance":float(np.clip((mean_loss+mass_loss+spread_loss)/3,0,1)),"components":components,
                  "mean_correlation":correlation,"style":style,"observed_common_bins":len(common),"query_observed_bins":len(qid),
                  "render_palette_assumption":candidate["render_palette_assumption"]}
    if "neutral_cap_geometry" in profile:
        geometry_distance = _neutral_cap_distance(profile, candidate["neutral_cap_geometry"])
        if geometry_distance is None:
            return None
        old_distance = result["distance"]
        result["distance"] = max(old_distance, geometry_distance)
        result["cap_geometry_comparison"] = {"geometry_distance": geometry_distance, "old_distance": old_distance,
            "floor_applied": geometry_distance > old_distance, "observed_bins": list(profile["neutral_cap_geometry"]["observed_bins"])}
    if profile.get("forward_statistics") != "flat_gaussian_w2_v1":
        adjacent = np.diff(np.asarray(common)) == 1
        dq, dc = np.diff(qy)[adjacent], np.diff(cy)[adjacent]
        reason = "insufficient_contiguous_pairs" if len(dq) < 2 else None
        if reason is None and (not np.isfinite(dq).all() or not np.isfinite(dc).all()):
            reason = "nonfinite_derivative"
        if reason is None and (np.max(np.abs(dq)) == 0 or np.max(np.abs(dc)) == 0):
            reason = "zero_derivative"
        cosine = raw_direction_distance = direction_distance = None
        if reason is None:
            qdirection, cdirection = dq / np.max(np.abs(dq)), dc / np.max(np.abs(dc))
            cosine = float(np.clip(np.dot(qdirection, cdirection) /
                           (np.linalg.norm(qdirection) * np.linalg.norm(cdirection)), -1, 1))
            if math.isfinite(cosine):
                raw_direction_distance = (1 - cosine) / 2
                # Equal-bin between/total variance fractions damp near-flat
                # ink-centroid jitter; they are not calibrated confidence.
                direction_distance = raw_direction_distance * min(
                    1 / (1 + float(np.mean(qvar))), 1 / (1 + float(np.mean(cvar))))
            else:
                cosine, reason = None, "nonfinite_derivative"
        base = result["distance"]
        result["direction_comparison"] = {"status": "undefined" if reason else "defined",
            "reason": reason, "adjacent_pair_count": len(dq), "cosine": cosine,
            "distance": direction_distance, "raw_distance": raw_direction_distance,
            "query_centroid_variance_fraction": 1 / (1 + float(np.mean(qvar))),
            "candidate_centroid_variance_fraction": 1 / (1 + float(np.mean(cvar))),
            "base_distance": base,
            "floor_applied": direction_distance is not None and direction_distance > base}
        if direction_distance is not None:
            result["distance"] = max(base, direction_distance)
    return result


class _ForwardSearchBudget:
    """One trusted, cooperative budget shared across all stocks and lengths."""
    def __init__(self, max_fine_calls, timeout_seconds):
        if (isinstance(max_fine_calls, (bool, np.bool_))
                or not isinstance(max_fine_calls, (int, np.integer)) or max_fine_calls < 0
                or isinstance(timeout_seconds, (bool, np.bool_))
                or not isinstance(timeout_seconds, (int, float, np.integer, np.floating))
                or not math.isfinite(timeout_seconds) or timeout_seconds < 0):
            raise ValueError('forward budget needs nonnegative finite limits')
        self.max_fine_calls = int(max_fine_calls)
        self.timeout_seconds = float(timeout_seconds)
        self.deadline = time.monotonic() + self.timeout_seconds
        if not math.isfinite(self.deadline):
            raise ValueError('forward deadline must be finite')
        self.fine_calls = 0
        self.reason = None

    @property
    def is_disabled(self):
        return self.max_fine_calls == 0 or self.timeout_seconds == 0

    def check(self):
        if self.reason is None:
            if self.fine_calls >= self.max_fine_calls:
                self.reason = 'fine_call_limit'
            elif time.monotonic() >= self.deadline:
                self.reason = 'deadline'
        return self.reason


def _forward_geometry_preflight(profile, length):
    """Prove only fixed-mask/rounded-X eligibility, never candidate Y data."""
    def no(reason):
        return {'supported': False, 'reason': reason}
    if (isinstance(length, (bool, np.bool_))
            or not isinstance(length, (int, np.integer)) or not 8 <= length <= 1024):
        raise ValueError('forward length must be an integer in 8..1024')
    config = profile['render_config']
    left, top, right, bottom = profile['primary_plot_bounds_px']
    x0, y0, x1, y1 = map(math.ceil, (left, top, right, bottom))
    if config['family'] not in {'palette', 'achromatic_contrast60'}:
        return no('unproved_mask_family')
    bg = np.rint(config['background_rgb']).astype(int)
    colours = ([v for v in config['palette_rgb'] if v is not None]
               if config['family'] == 'palette' else [config['foreground_rgb']])
    if not colours:
        return no('missing_palette')
    samples = np.array([[bg] + [np.rint(v).astype(int) for v in colours]], np.uint8)
    paint = _fixed_forward_mask(samples, {**config, 'vertical_dominant': False})[0]
    if paint[0] or not paint[1:].all():
        return no('rounded_palette_not_literal_foreground')
    step = (right - left) / length
    width = max(1, int(round(step * 7 / 12)))
    axes = np.rint(left + (np.arange(length) + .5) * step).astype(int)
    starts, ends = axes - width // 2, axes - width // 2 + width
    body = wick = np.ones(length, bool)
    if profile.get('forward_statistics') == 'flat_gaussian_w2_v1':
        body, wick = _forward_observed_x_support(profile, length)
    active = body | wick
    ids = np.flatnonzero(active)
    if not len(ids):
        return no('no_drawn_stroke')
    if np.any(starts[ids] < x0) or np.any(ends[ids] > x1):
        return no('X_clipping')
    if np.any(starts[ids[1:]] <= ends[ids[:-1]]):
        return no('X_touch_or_overlap')
    return {'supported': True, 'reason': '', 'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1,
            'width': width, 'axes': axes, 'starts': starts, 'ends': ends,
            'body': body, 'wick': wick, 'active': active, 'ids': ids}


def _prepare_forward_bounds(profile, windows):
    arr=np.asarray(windows)
    if arr.dtype.kind=='b':raise ValueError('boolean candidate')
    arr=np.asarray(windows,float)
    if (arr.ndim!=3 or arr.shape[2]!=4 or not 8<=arr.shape[1]<=1024 or not np.isfinite(arr).all()
        or np.any(arr[:,:,1]<np.maximum(arr[:,:,0],arr[:,:,3]))or np.any(arr[:,:,2]>np.minimum(arr[:,:,0],arr[:,:,3]))):raise ValueError('invalid candidate')
    w,n,_=arr.shape
    def no(reason):return {'status':'unsupported','reason':reason,'supported':np.zeros(w,bool)}
    geometry = _forward_geometry_preflight(profile, n)
    if not geometry['supported']:return no(geometry['reason'])
    config=profile['render_config'];left,top,right,bottom=profile['primary_plot_bounds_px']
    x0,y0,x1,y1=(geometry[key] for key in ('x0','y0','x1','y1'))
    width,axes,starts,ends=(geometry[key] for key in ('width','axes','starts','ends'))
    active,wick,ids=(geometry[key] for key in ('active','wick','ids'))
    if profile.get('forward_statistics')=='flat_gaussian_w2_v1':
        body=geometry['body']
        low=np.minimum(np.where(body,np.minimum(arr[:,:,0],arr[:,:,3]),np.inf),np.where(wick,arr[:,:,2],np.inf)).min(1);high=np.maximum(np.where(body,np.maximum(arr[:,:,0],arr[:,:,3]),-np.inf),np.where(wick,arr[:,:,1],-np.inf)).max(1)
    else:low,high=arr[:,:,2].min(1),arr[:,:,1].max(1)
    span=high-low;valid=np.isfinite(span)&(span>0);reasons=np.full(w,'',object);reasons[~valid]='undefined_price_span'
    with np.errstate(over='ignore',divide='ignore',invalid='ignore'):y=np.rint(bottom-.05*(bottom-top)-(arr-low[:,None,None])/np.where(valid,span,1)[:,None,None]*.90*(bottom-top))
    finite=np.isfinite(y).all((1,2));reasons[valid&~finite]='coordinate_overflow';valid&=finite;a,b=np.minimum(y[:,:,0],y[:,:,3]),np.maximum(y[:,:,0],y[:,:,3]);hi=np.where(wick,y[:,:,1],a);lo=np.where(wick,y[:,:,2],b)
    inside=(hi[:,ids]>y0).all(1)&(lo[:,ids]<y1-1).all(1);reasons[valid&~inside]='Y_boundary_touch_or_clip';valid&=inside
    edges=np.ceil(np.linspace(left,right,33)).astype(int);columns=np.maximum(0,np.minimum(ends[:,None],edges[1:])-np.maximum(starts[:,None],edges[:-1])).astype(float);axis=((axes[:,None]>=edges[:-1])&(axes[:,None]<edges[1:])).astype(float);side=((starts[:,None]>=edges[:-1])&(starts[:,None]<edges[1:])).astype(float);side+=((ends[:,None]-1>=edges[:-1])&(ends[:,None]-1<edges[1:])&(width>1)).astype(float)
    for x in (columns,axis,side):x*=active[:,None]
    # Signed F-H reductions require exact integer intermediates, even when
    # their final count/moment cancels to a much smaller value.
    unit = n * width
    if unit >= 2**48:
        return no('integer_moment_range')
    height = np.max(lo, axis=1) - np.min(hi, axis=1) + 1
    max_y = np.maximum(np.abs(hi[:,ids]), np.abs(lo[:,ids])).max(axis=1)
    gross = np.nextafter(float(unit) * height, np.inf)
    gross = np.nextafter(gross * np.maximum(max_y, 1), np.inf)
    safe = np.isfinite(gross) & (gross < 2**50)
    reasons[valid & ~safe] = 'integer_moment_range'
    valid &= safe
    return {'status':'supported','supported':valid,'reason_by_row':reasons,'a':a,'b':b,'hi':hi,'lo':lo,'bull':arr[:,:,3]>=arr[:,:,0],'width':width,'mult':(columns,axis,side),'vertical':config['vertical_dominant'],'horizontal_limit':config.get('horizontal_limit_px')if config['family']=='palette'else None,'query_bins':np.asarray(profile['observed_bins']),'flat':profile.get('forward_statistics')=='flat_gaussian_w2_v1','max_abs_y':np.maximum(np.abs(hi[:,ids]),np.abs(lo[:,ids])).max(1)}


def _forward_mean_mass_statistics(prepared, strategy='sparse', with_ranges=None):
    if strategy not in {'sparse','matmul'}:raise ValueError('invalid aggregate strategy')
    if prepared['status']!='supported':return prepared
    p=prepared;a,b,hi,lo=(p[k]for k in ('a','b','hi','lo'));w,n=a.shape;h=b-a+1;whole=lo-hi+1;up=a-hi+1;down=lo-b+1;width=p['width'];simple=(width<=2)|(h<=2);bull=p['bull'];body_m=h*(a+b)/2;upper_n=a-hi;lower_n=lo-b;upper_m=upper_n*(hi+a-1)/2;lower_m=lower_n*(b+1+lo)/2;zero=np.zeros_like(a)
    if not p['vertical']:
        components=[(h,body_m,1+(b!=a),a+np.where(b!=a,b,0)),(upper_n+lower_n,upper_m+lower_m,upper_n+lower_n,upper_m+lower_m),(zero,zero,np.maximum(h-2,0),np.maximum(h-2,0)*(a+b)/2)]
    else:
        cap_keep=p['horizontal_limit']is not None and width<=p['horizontal_limit'];thin_keep=p['horizontal_limit']is not None and 1<=p['horizontal_limit'];full=(h>width)|cap_keep;axis_wide=(whole>width)|cap_keep;outer=(whole>1)|thin_keep;fcol=h*full;fmcol=body_m*full;fax=h*(axis_wide.astype(int)-full.astype(int))+(upper_n+lower_n)*outer;fmax=body_m*(axis_wide.astype(int)-full.astype(int))+(upper_m+lower_m)*outer
        hcol=np.where(simple,fcol,2*cap_keep);hmcol=np.where(simple,fmcol,(a+b)*cap_keep);hax=np.where(simple,fax,((up>width)&(not cap_keep))+((down>width)&(not cap_keep)).astype(int)+upper_n*((up>1)|thin_keep)+lower_n*((down>1)|thin_keep));hmax=np.where(simple,fmax,a*((up>width)&(not cap_keep))+b*((down>width)&(not cap_keep))+upper_m*((up>1)|thin_keep)+lower_m*((down>1)|thin_keep));hs=np.where(simple,0,h-2+2*(full&(not cap_keep)));hms=np.where(simple,0,(h-2)*(a+b)/2+(a+b)*(full&(not cap_keep)))
        components=[(fcol,fmcol,hcol,hmcol),(fax,fmax,hax,hmax),(zero,zero,hs,hms)]
    # Six groups: HH count/moment, bullish F-H count/moment, bearish F-H.
    # Integer delta sums remain exact within the explicit range guard below.
    totals=np.zeros((6,w,32))
    for (fc,fm,hc,hm),mult in zip(components,p['mult']):
        dc,dm=fc-hc,fm-hm;packed=np.concatenate([hc,hm,dc*bull,dm*bull,dc*~bull,dm*~bull],axis=0)
        if strategy=='matmul':totals+=(packed@mult).reshape(6,w,32)
        else:
            for j in range(32):
                ids=np.flatnonzero(mult[:,j])
                if len(ids):totals[:,:,j]+=(packed[:,ids]*mult[ids,j]).sum(1).reshape(6,w)
    hcnt,hmom,bc,bm,rc,rm=totals;out={}
    for style,count,moment in [('HH',hcnt,hmom),('FH',hcnt+bc,hmom+bm),('HF',hcnt+rc,hmom+rm),('FF',hcnt+bc+rc,hmom+bm+rm)]:
        valid=p['supported'].copy();reasons=p['reason_by_row'].copy();safe=count.max(1)*np.maximum(p['max_abs_y'],1)<2**52;reasons[valid&~safe]='integer_moment_range';valid&=safe;means=np.divide(moment,count,out=np.full((w,32),np.nan),where=count>0);out[style]={'status':'supported','supported':valid,'reason_by_row':reasons,'pixel_counts':count,'y_px':means}
    if with_ranges is None:with_ranges=p['flat']
    if with_ranges:
        ranges=_forward_observed_ranges(p)
        for style in out:out[style].update(ranges[style])
    return out


def _forward_observed_ranges(p):
    """Only positive retained stroke with actual X contribution to query bins.
    Min/max are over the entire original stroke before splitting spatial bins.
    No unobserved bin extremum enters candidate normalization.
    """
    a,b,hi,lo=(p[k]for k in ('a','b','hi','lo'));h=b-a+1;whole=lo-hi+1;up=a-hi+1;down=lo-b+1;width=p['width'];simple=(width<=2)|(h<=2);bull=p['bull'];cols,axis,side=(m[:,p['query_bins']].sum(1)>0 for m in p['mult']);flo=np.full(a.shape,np.inf);fhi=np.full(a.shape,-np.inf);hlo=flo.copy();hhi=fhi.copy()
    def add(lower,upper,first,last,on,role):
        yes=on&role&(last>=first);np.minimum(lower,np.where(yes,first,np.inf),out=lower);np.maximum(upper,np.where(yes,last+1,-np.inf),out=upper)
    if not p['vertical']:
        add(flo,fhi,a,b,True,cols);add(hlo,hhi,a,a,True,cols);add(hlo,hhi,b,b,True,cols);add(hlo,hhi,a+1,b-1,True,side)
        for low,high in [(flo,fhi),(hlo,hhi)]:add(low,high,hi,a-1,True,axis);add(low,high,b+1,lo,True,axis)
    else:
        cap_keep=p['horizontal_limit']is not None and width<=p['horizontal_limit'];thin_keep=p['horizontal_limit']is not None and 1<=p['horizontal_limit'];offaxis=(p['mult'][0]-p['mult'][1])[:,p['query_bins']].sum(1)>0
        add(flo,fhi,a,b,(h>width)|cap_keep,offaxis);add(flo,fhi,a,b,(whole>width)|cap_keep,axis);add(flo,fhi,hi,a-1,(whole>1)|thin_keep,axis);add(flo,fhi,b+1,lo,(whole>1)|thin_keep,axis)
        np.copyto(hlo,flo,where=simple);np.copyto(hhi,fhi,where=simple);hollow=~simple
        add(hlo,hhi,a,a,hollow&cap_keep,cols);add(hlo,hhi,b,b,hollow&cap_keep,cols);add(hlo,hhi,a+1,b-1,hollow,side);add(hlo,hhi,a,a,hollow&((h>width)|cap_keep),side);add(hlo,hhi,b,b,hollow&((h>width)|cap_keep),side)
        add(hlo,hhi,a,a,hollow&((up>width)|cap_keep),axis);add(hlo,hhi,b,b,hollow&((down>width)|cap_keep),axis);add(hlo,hhi,hi,a-1,hollow&((up>1)|thin_keep),axis);add(hlo,hhi,b+1,lo,hollow&((down>1)|thin_keep),axis)
    out={}
    for style in ['FF','HF','FH','HH']:
        filled=np.where(bull,style[0]=='F',style[1]=='F');out[style]={'lower_y_px':np.where(filled,flo,hlo).min(1),'upper_y_px':np.where(filled,fhi,hhi).max(1)}
    return out


def _forward_mean_mass_lower_bounds(profile, stats):
    supported = np.asarray(stats['supported'], dtype=bool)
    result = np.zeros(len(supported))
    undefined = np.zeros(len(supported), dtype=bool)
    if stats['status'] != 'supported' or profile.get('forward_statistics') == 'flat_gaussian_w2_v1':
        return result, undefined
    ids = np.asarray(profile['observed_bins'])
    counts = np.ascontiguousarray(stats['pixel_counts'][:, ids])
    cy = np.ascontiguousarray(stats['y_px'][:, ids])
    integral = (np.isfinite(counts) & (counts >= 0) & (counts == np.floor(counts))).all(axis=1)
    missing = (counts == 0).any(axis=1)
    undefined[supported & integral & missing] = True  # A fixed query bin is absent in the actual candidate mask.
    qy = np.asarray(profile['y_px'], dtype=float)
    qm = np.asarray(profile['pixel_counts'], dtype=float)
    if (not np.isfinite(qm).all() or qm.sum() >= 2**52 or np.any(qm <= 0)):
        return result, undefined
    m = len(ids)
    eps = np.finfo(float).eps  # Twice the usual unit roundoff, conservatively.
    gamma = (m + 8) * eps / (1 - (m + 8) * eps)
    qc = qy - qy.mean()  # Exactly the unchanged fine query expression.
    qnorm = np.linalg.norm(qc)
    if not np.isfinite(qnorm) or qnorm <= np.finfo(float).tiny * 1024:
        return result, undefined
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        cc = cy - cy.mean(axis=1, keepdims=True)
        cnorm = np.linalg.norm(cc, axis=1)
        corr = np.clip(np.sum(cc * qc, axis=1) / (cnorm * qnorm), -1, 1)
        # Two 32-item mean reductions can differ in rounding. Bound their
        # absolute-Y error before normalization; near-flat/high-Y falls back
        # to zero mean information rather than assuming relative accuracy.
        magnitude = np.max(np.abs(cy), axis=1)
        perturbation = np.sqrt(m) * (4 * gamma + 4 * eps) * magnitude
        norm_lower = cnorm * (1 - 4 * gamma) - perturbation
        reliable = (norm_lower > 0) & np.isfinite(norm_lower) & np.isfinite(corr)
        corr_error = np.clip(4 * perturbation / norm_lower + 64 * gamma, 0, 2)
        mean_lower = np.where(reliable, np.maximum(0., (1 - corr - corr_error) / 2), 0.)
        # Count sums are exact integers. Elementwise normalization, product
        # and sqrt have the same inputs as fine; allow both positive-sum
        # reduction orders and subsequent subtraction/clipping.
        qm = qm / qm.sum()
        cm = counts / counts.sum(axis=1, keepdims=True)
        coefficient = np.sqrt(cm * qm).sum(axis=1)
        mass_lower = np.maximum(0., 1 - coefficient - 16 * gamma)
        lower = np.maximum(0., (mean_lower + mass_lower) / 3 - 16 * gamma)
    valid = supported & integral & ~missing & np.isfinite(lower) & (counts.sum(axis=1) < 2**52)
    result[valid] = np.maximum(0., np.nextafter(lower[valid], -np.inf))
    return result, undefined


def _forward_flat_lower_bounds(profile, stats):
    """W2 >= |normalized mean difference|; requires exact observed extents."""
    supported = np.asarray(stats['supported'], dtype=bool)
    result = np.zeros(len(supported))
    undefined = np.zeros(len(supported), dtype=bool)
    if stats['status'] != 'supported' or 'lower_y_px' not in stats or 'upper_y_px' not in stats:
        return result, undefined
    ids = np.asarray(profile['observed_bins'])
    counts = stats['pixel_counts'][:, ids]
    integral = (np.isfinite(counts) & (counts >= 0) & (counts == np.floor(counts))).all(axis=1)
    missing = (counts == 0).any(axis=1)
    undefined[supported & integral & missing] = True
    lo, hi = stats['lower_y_px'], stats['upper_y_px']
    qext = np.asarray(profile['observed_y_extents_px'])
    qlo, qhi = qext[:, 0].min(), qext[:, 1].max()
    qmean = (np.asarray(profile['y_px']) - qlo) / (qhi - qlo)
    with np.errstate(invalid='ignore', divide='ignore'):
        cmean = (stats['y_px'][:, ids] - lo[:, None]) / (hi - lo)[:, None]
        loss = np.abs(cmean - qmean).mean(axis=1)
    gamma = (len(ids) + 8) * np.finfo(float).eps
    valid = supported & integral & ~missing & (hi > lo) & np.isfinite(loss)
    result[valid] = np.maximum(0., np.nextafter(loss[valid] - 64 * gamma, -np.inf))
    return result, undefined


def _forward_cap_batch(profile, prepared, style):
    """Vectorized necessary cap tests before any per-window grid or Pillow work."""
    if style not in ('FF','HF','FH','HH'):raise ValueError('invalid global style')
    def no(reason):return {'status':'unsupported','reason':reason}
    if prepared['status']!='supported':return no('unproved_prepared_geometry')
    config=profile['render_config'];a,b,hi,lo=(prepared[k]for k in ('a','b','hi','lo'));batch,n=a.shape
    if config['family']!='achromatic_contrast60':return no('not_uniform_neutral_candidate_theme')
    bg=np.rint(config['background_rgb']).astype(int);fg=np.rint(config['foreground_rgb']).astype(int)
    if fg.max()-fg.min()>6 or np.max(abs(fg-bg))<60:return no('neutral_foreground_unproved')
    left,top,right,bottom=profile['primary_plot_bounds_px'];x0,y0,x1,y1=map(math.ceil,(left,top,right,bottom));step=(right-left)/n;width=max(1,int(round(step*7/12)))
    if prepared['width']!=width:return no('prepared_width_mismatch')
    axes=np.rint(left+(np.arange(n)+.5)*step).astype(int);starts=axes-width//2;ends=starts+width
    if np.any(starts<=x0)or np.any(ends>=x1)or np.any(starts[1:]<=ends[:-1]):return no('X_touch_overlap_or_clipping')
    if profile.get('forward_statistics')=='flat_gaussian_w2_v1':
        columns=np.arange(x0,x1);edges=np.linspace(left,right,33);seen=np.zeros(len(columns),bool)
        for i in profile['observed_bins']:seen|=(columns>=edges[i])&(columns<edges[i+1])
        prefix=np.r_[0,np.cumsum(seen)];aa,bb=np.clip(starts-x0,0,len(columns)),np.clip(ends-x0,0,len(columns));body=prefix[bb]>prefix[aa]
        wick=(axes>=x0)&(axes<x1);wick[wick]&=seen[axes[wick]-x0]
        if not (body|wick).all():return no('partial_render_cohort')
    h=b-a+1;whole=lo-hi+1;up=a-hi+1;down=lo-b+1
    filled=np.where(prepared['bull'],style[0]=='F',style[1]=='F');simple=filled|(h<=2)|(width<=2)
    paint=np.where(simple,width*h,2*width+2*(h-2))+(a-hi)+(lo-b)
    proved=prepared['supported'].copy()&(paint.sum(1)*2<(x1-x0)*(y1-y0))
    proved&=(hi>y0).all(1)&(lo<y1-1).all(1)
    stable=np.where(simple,(width-1)*np.maximum(h-4,0)+np.maximum(whole-4,0),2*np.maximum(h-4,0)+np.maximum(up-4,0)+np.maximum(down-4,0)).sum(1)
    longest=np.where(simple,whole,np.maximum(h,np.maximum(up,down)))
    valid=(longest>=max(8,width))&(whole>=max(8,width));count=valid.sum(1)
    axis_wins=np.where(simple,whole>h,np.maximum(up,down)>h)
    centers=np.where(axis_wins,axes[None,:],starts[None,:]+(width-1)/2)
    edges=np.linspace(left,right,33);bins=np.searchsorted(edges,centers,side='right')-1
    if np.any((bins<0)|(bins>=32)):return no('candidate_centers_outside_spatial_bins')
    bits=np.left_shift(np.uint64(1),bins.astype(np.uint64));coverage=np.bitwise_or.reduce(np.where(valid,bits,np.uint64(0)),axis=1)
    required=np.uint64(0)
    for j in profile.get('neutral_cap_geometry',{}).get('observed_bins',[]):required|=np.uint64(1)<<np.uint64(j)
    no_geometry=proved&((width<3)|(count<8))
    missing=proved&~no_geometry&((coverage&required)!=required)
    # Seed lower bound<16 alone is never a negative proof. Missing coverage or
    # <8 rows is independent of whether the sole foreground palette is selected.
    needs_grid=proved&~no_geometry&~missing&(stable>=16)
    return {'status':'supported','proved':proved,'undefined_geometry':no_geometry,'undefined_required_support':missing,
            'needs_grid':needs_grid,'unknown':~(no_geometry|missing|needs_grid),'row_valid':valid,'centers':centers,
            'centers_bins':bins,'coverage_bits':coverage,'required_bits':required,'stable_foreground_lower_bound':stable,
            'width':width,'starts':starts,'ends':ends,'x0':x0,'y0':y0,'valid_rows_count':count}


def _forward_cap_geometry(profile, prepared, style, index, precheck=None):
    """Exact filtered-row parity, with original grid routine on small survivors."""
    p=_forward_cap_batch(profile,prepared,style)if precheck is None else precheck
    if p['status']!='supported':return {'status':'unsupported','reason':p['reason']}
    def undefined(reason,geometry_none):return {'status':'undefined','reason':reason,'geometry_proven_none':geometry_none,'meaning':'cap-comparison-only; no-cap base score must not be discarded'}
    if p['undefined_geometry'][index]:return undefined('all_groups_narrow_or_fewer_than8_eligible_rows',True)
    if p['undefined_required_support'][index]:return undefined('candidate_rows_cannot_cover_query_cap_bins',False)
    if not p['needs_grid'][index]:return {'status':'unsupported','reason':'background_seed_or_geometry_not_proved'}
    width=p['width'];x0,y0=p['x0'],p['y0'];ids=np.flatnonzero(p['row_valid'][index]);a,b,hi,lo=(prepared[k][index].astype(int)for k in ('a','b','hi','lo'))
    rows=[(float(p['centers'][index,i]-x0),int(p['starts'][i]-x0),int(p['ends'][i]-x0),int(hi[i]-y0),int(lo[i]-y0),int(a[i]-y0),int(b[i]-y0))for i in ids]
    try:grid=_partial_candle_grid(rows,float(width))
    except ValueError:return undefined('original_grid_rejected_actual_filtered_rows',True)
    if any(row is None for row in grid):return undefined('original_grid_has_unobserved_slots',True)
    edges=np.linspace(profile['primary_plot_bounds_px'][0],profile['primary_plot_bounds_px'][2],33);observations=[]
    for center,left,right,top,bottom,first,last in grid:
        observations.append({'x_px':center+x0,'ink_bounds_px':[left+x0,top+y0,right+x0,bottom+y0+1],
             'attachment_bounds_px':[left+x0,first+y0,right+x0,last+y0+1],'fraction':((first+last)/2-top)/(bottom-top)})
    bins=sorted({int(np.searchsorted(edges,o['x_px'],side='right')-1)for o in observations})
    if len(observations)<8 or len(bins)<8:return undefined('original_observation_or_bin_minimum_failed',True)
    geometry={'kind':'neutral_transverse_cap_positions_v1','image_feature_bin_count':32,'observed_bins':bins,
              'observations':observations,'query_candle_count':None,'query_ohlc':None,'time_grid':None}
    required=profile.get('neutral_cap_geometry',{}).get('observed_bins',[])
    if not set(required)<=set(bins):return {**undefined('filtered_grid_lost_query_cap_bins',False),'geometry':geometry}
    return {'status':'supported','geometry':geometry,'proof':{'candidate_rows':prepared['a'].shape[1],'eligible_rows':len(ids),'observations':len(observations),'body_width_px':width,'palette_stable_lower_bound':int(p['stable_foreground_lower_bound'][index])}}


def _best_forward_profile_window(profile, bars, length, valid_windows=None,
                                 cutoff=math.inf, chunk_size=1024, budget=None):
    """Return actual fine best plus explicit unresolved work if a budget stops.

    The caller must fall back before claiming complete recall. A deadline is
    cooperative: one already-started chunk, cap or literal call can overrun it.
    """
    if not isinstance(chunk_size, (int, np.integer)) or isinstance(chunk_size, (bool, np.bool_)) or chunk_size <= 0:
        raise ValueError('chunk_size must be a positive integer')
    windows = np.lib.stride_tricks.sliding_window_view(bars, length, axis=0)
    starts = np.arange(len(windows)) if valid_windows is None else np.flatnonzero(valid_windows)
    stats = dict(logical_windows=len(starts), logical_hypotheses=4*len(starts),
                 supported_bound_hypotheses=0, pre_render_undefined_hypotheses=0,
                 lower_bound_pruned_hypotheses=0, cap_bound_pruned_hypotheses=0,
                 render_hypotheses=0, undefined_hypotheses=0)
    best = None
    def finish(reason=''):
        accounted = sum(stats[key] for key in ('pre_render_undefined_hypotheses',
            'render_hypotheses', 'lower_bound_pruned_hypotheses', 'cap_bound_pruned_hypotheses'))
        unresolved = stats['logical_hypotheses'] - accounted
        if unresolved < 0 or not reason and unresolved:
            raise RuntimeError('forward comparison coverage accounting mismatch')
        stats.update(unresolved_hypotheses=unresolved, complete_window_coverage=unresolved == 0,
                     fallback_required=unresolved > 0, fallback_reason=reason if unresolved else '')
        return best, stats
    if not len(starts):
        return finish()
    reason = budget.check() if budget is not None else None  # Stock boundary.
    if reason:
        return finish(reason)
    geometry = _forward_geometry_preflight(profile, length)
    if not geometry['supported']:
        return finish('static_geometry:' + geometry['reason'])
    # ponytail: bounds for one daily stock; stream this ordering if intraday grows.
    lower = np.zeros((len(starts), 4))
    undefined = np.zeros(lower.shape, dtype=bool)
    for offset in range(0, len(starts), chunk_size):
        reason = budget.check() if budget is not None else None
        if reason:
            break
        local = starts[offset:offset + chunk_size]
        prepared = _prepare_forward_bounds(profile, windows[local].transpose(0, 2, 1))
        if prepared['status'] != 'supported':
            continue  # Candidate Y/roundoff uncertainty keeps LB zero, not a static rejection.
        by_style = _forward_mean_mass_statistics(prepared, 'matmul')
        for j, style in enumerate(_FORWARD_IMAGE_STYLES):
            measured = by_style[style]
            fun = _forward_flat_lower_bounds if profile.get('forward_statistics') == 'flat_gaussian_w2_v1' else _forward_mean_mass_lower_bounds
            bound, missing = fun(profile, measured)
            if 'neutral_cap_geometry' in profile:
                reason = budget.check() if budget is not None else None
                if reason:
                    break
                cap = _forward_cap_batch(profile, prepared, style)
                if cap['status'] == 'supported':
                    missing |= cap['undefined_geometry'] | cap['undefined_required_support']
            lower[offset:offset + len(local), j] = bound
            undefined[offset:offset + len(local), j] = missing
            stats['supported_bound_hypotheses'] += int(np.sum(measured['supported']))
        if reason:
            break
    stats['pre_render_undefined_hypotheses'] = int(undefined.sum())
    if reason:
        return finish(reason)
    lower[undefined] = np.inf
    order = np.argsort(lower, axis=None, kind='stable')
    for at, flat in enumerate(order):
        i, j = divmod(int(flat), 4)
        if undefined[i, j]:
            continue
        reason = budget.check() if budget is not None else None
        if reason:
            return finish(reason)
        current = min(cutoff, best[0] if best else math.inf)
        if lower[i, j] > current:
            stats['lower_bound_pruned_hypotheses'] += int(np.count_nonzero(~undefined.ravel()[order[at:]]))
            break  # Equality is always rendered; original tie order is retained.
        start, style = int(starts[i]), _FORWARD_IMAGE_STYLES[j]
        values = bars[start:start + length]
        if 'neutral_cap_geometry' in profile:
            reason = budget.check() if budget is not None else None
            if reason:
                return finish(reason)
            prepared = _prepare_forward_bounds(profile, values[None])
            geometry = _forward_cap_geometry(profile, prepared, style, 0)
            if geometry['status'] == 'undefined':
                stats['pre_render_undefined_hypotheses'] += 1
                continue
            if geometry['status'] == 'supported':
                distance = _neutral_cap_distance(profile, geometry['geometry'])
                if distance is None:
                    stats['pre_render_undefined_hypotheses'] += 1
                    continue
                if np.nextafter(distance, -np.inf) > current:
                    stats['cap_bound_pruned_hypotheses'] += 1
                    continue
        reason = budget.check() if budget is not None else None
        if reason:
            return finish(reason)
        if budget is not None:
            budget.fine_calls += 1
        metrics = forward_image_profile_loss(profile, values, style)
        stats['render_hypotheses'] += 1
        if metrics is None:
            stats['undefined_hypotheses'] += 1
            continue
        distance = float(metrics['distance'])
        if not math.isfinite(distance) or not 0 <= distance <= 1:
            raise ValueError('forward image comparison returned an invalid loss')
        key = (distance, start, j)
        if best is None or key < best[:3]:
            best = (*key, metrics)
    return finish()


def _area_profile_window_starts(profile, bars, positions, length, query_unit,
                                valid_windows=None, chunk_size=2048):
    """Bounded ink-area recall; optional Gaussian-W2 moments, no fine-score change."""
    windows = np.lib.stride_tricks.sliding_window_view(bars, length, axis=0)
    count = len(windows)
    left, top, right, bottom = profile["primary_plot_bounds_px"]
    canvas_w, canvas_h = right - left, bottom - top
    step = canvas_w / length
    width = max(1, int(round(step * 7 / 12)))
    centres = (np.arange(length) + .5) * step
    edges = np.linspace(0, canvas_w, 33)
    overlap = np.maximum(0, np.minimum((centres + width / 2)[:, None], edges[1:])
                         - np.maximum((centres - width / 2)[:, None], edges[:-1])) / width
    wick_assign = np.eye(32)[np.minimum((centres / canvas_w * 32).astype(int), 31)]
    moment_mode = "recall_y_range_px" in profile
    if moment_mode:
        body_observed = np.any(overlap[:,positions] > 0,axis=1)
        wick_observed = np.any(wick_assign[:,positions] > 0,axis=1)
        qlow, qhigh = profile["recall_y_range_px"]
        qmean = (np.asarray(profile["y_px"]) - qlow) / (qhigh - qlow)
        qstd = np.sqrt(profile["observed_y_variance_px2"]) / (qhigh - qlow)
    best = {style: [] for style in _FORWARD_IMAGE_STYLES}
    for offset in range(0, count, chunk_size):
        starts = np.arange(offset, min(offset + chunk_size, count))
        if valid_windows is not None:
            starts = starts[np.asarray(valid_windows, dtype=bool)[starts]]
        if not len(starts):
            continue
        block = windows[starts]
        op, hi, lo, cl = (block[:, channel] for channel in range(4))
        if moment_mode:
            body_low,body_high = np.minimum(op,cl),np.maximum(op,cl)
            support_low = np.minimum(np.where(body_observed,body_low,np.inf),np.where(wick_observed,lo,np.inf)).min(axis=1)
            support_high = np.maximum(np.where(body_observed,body_high,-np.inf),np.where(wick_observed,hi,-np.inf)).max(axis=1)
            span = support_high-support_low
            # An unobserved wick must not change the common Y normalization.
            hi,lo = np.where(wick_observed,hi,body_high),np.where(wick_observed,lo,body_low)
            op,cl = np.where(body_observed,op,support_low[:,None]),np.where(body_observed,cl,support_low[:,None])
            hi,lo = np.where(body_observed|wick_observed,hi,support_low[:,None]),np.where(body_observed|wick_observed,lo,support_low[:,None])
        else:
            span = hi.max(axis=1) - lo.min(axis=1)
        positive_span = span > 0
        if moment_mode:
            # Translate before second moments to limit cancellation. This is
            # a continuous-ink moment approximation, not a raster or OHLC read.
            baseline = support_low[:, None]
            op, hi, lo, cl = (np.divide(values-baseline, span[:,None], out=np.zeros_like(values),
                                        where=positive_span[:,None]) for values in (op,hi,lo,cl))
            span = np.ones_like(span)
        scale = np.divide(.9 * canvas_h, span, out=np.zeros_like(span), where=span > 0)[:, None]
        mid = .5 * op + .5 * cl
        body_height = abs(op - cl) * scale
        upper, lower = (hi - np.maximum(op, cl)) * scale, (np.minimum(op, cl) - lo) * scale
        full_area = width * (body_height + 1)
        hollow_area = np.minimum(full_area, 2 * (body_height + 1) + 2 * max(width - 2, 0))
        wick_mass = (upper + lower) @ wick_assign
        wick_moment = (upper * (.5 * hi + .5 * np.maximum(op, cl))
                       + lower * (.5 * lo + .5 * np.minimum(op, cl))) @ wick_assign
        if moment_mode:
            high_body, low_body = np.maximum(op,cl), np.minimum(op,cl)
            wick_second = ((upper * (hi*hi + hi*high_body + high_body*high_body)
                           + lower * (lo*lo + lo*low_body + low_body*low_body))/3) @ wick_assign
        for style in _FORWARD_IMAGE_STYLES:
            filled = np.where(cl >= op, style[0] == "F", style[1] == "F")
            area = np.where(filled, full_area, hollow_area)
            mass = area @ overlap + wick_mass
            moment = (area * mid) @ overlap + wick_moment
            values = np.divide(moment[:, positions], mass[:, positions],
                               out=np.full((len(block), len(positions)), np.nan), where=mass[:, positions] > 0)
            if moment_mode:
                # Hollow-body side strokes are uniform in Y; top/bottom edges
                # lie at the endpoints. Gaussian W2 only approximates the ink.
                side_area = np.where(filled, area, np.minimum(area,2*(body_height+1)))
                body_second = area*mid*mid + (op-cl)**2 * (side_area/12 + (area-side_area)/4)
                second = (body_second @ overlap + wick_second)[:,positions]
                second = np.divide(second,mass[:,positions],out=np.full_like(second,np.nan),where=mass[:,positions]>0)
                std = np.sqrt(np.maximum(second-values*values,0))
                loss = np.sqrt(((1-values)-qmean)**2 + (std-qstd)**2).mean(axis=1)
                coefficients = np.where(positive_span & np.isfinite(loss), -loss, -np.inf)
                local = np.argsort(-coefficients,kind="stable")[:2]
                options = best[style] + [(float(coefficients[i]),int(starts[i])) for i in local if np.isfinite(coefficients[i])]
                best[style] = sorted(options,key=lambda item:(-item[0],item[1]))[:2]
                continue
            centred = values - values.mean(axis=1, keepdims=True)
            norm = np.linalg.norm(centred, axis=1)
            coefficients = np.full(len(block), -np.inf)
            np.divide(-(centred @ query_unit), norm, out=coefficients, where=(norm > 0) & np.isfinite(norm))
            np.clip(coefficients, -1, 1, out=coefficients, where=np.isfinite(coefficients))
            local = np.argsort(-coefficients, kind="stable")[:2]
            options = best[style] + [(float(coefficients[i]), int(starts[i])) for i in local if np.isfinite(coefficients[i])]
            best[style] = sorted(options, key=lambda item: (-item[0], item[1]))[:2]
    return best, count if valid_windows is None else int(np.asarray(valid_windows, dtype=bool).sum())


def _effective_rise(entry, final, last5_mean) -> dict[str, Any]:
    """Fixed 20-day outcome; a temporary intraday high is never a success."""
    entry, final, last5_mean = map(float, (entry, final, last5_mean))
    if not all(math.isfinite(value) and value > 0 for value in (entry, final, last5_mean)):
        raise ValueError("invalid effective-rise prices")
    day20, last5 = (final / entry - 1) * 100, (last5_mean / entry - 1) * 100
    if not all(math.isfinite(value) for value in (day20, last5)):
        raise ValueError("invalid effective-rise returns")
    qualified = day20 >= 3. - 1e-10 and last5_mean > entry
    adverse = min(day20, last5, 0.)
    return {"basis": "day20_close_ge3pct_and_last5_mean_above_entry", "status": "ok",
            "minimum_close_return_pct": 3, "qualified": qualified,
            "day20_return_pct": day20, "last5_mean_return_pct": last5,
            "conservative_return_pct": min(day20, last5),
            "loss_return_pct": -adverse,
            "index_contribution_pct": day20 if qualified else adverse}


def _effective_rise_5(entry, final, future5_mean) -> dict[str, Any]:
    """Five-session screening outcome: fifth close above entry, no intraday high."""
    entry, final, future5_mean = map(float, (entry, final, future5_mean))
    if not all(math.isfinite(value) and value > 0 for value in (entry, final, future5_mean)):
        raise ValueError("invalid five-session rise prices")
    day5, mean5 = (final / entry - 1) * 100, (future5_mean / entry - 1) * 100
    if not all(math.isfinite(value) for value in (day5, mean5)):
        raise ValueError("invalid five-session rise returns")
    qualified = final > entry
    adverse = min(day5, mean5, 0.)
    return {"basis": "day5_close_above_entry", "status": "ok", "minimum_close_return_pct": 0,
            "qualified": qualified, "day5_return_pct": day5, "future5_mean_return_pct": mean5,
            "conservative_return_pct": min(day5, mean5), "loss_return_pct": -adverse,
            "index_contribution_pct": day5 if qualified else adverse}


def _followup_outcome(rows, end: int, horizon: int = 20) -> dict[str, Any]:
    """Use the specified horizon and its final five closes. Keep incomplete outcomes unknown."""
    evidence = _followup_extremes(rows, end, horizon=horizon)
    result = {"basis": "day20_close_ge3pct_and_last5_mean_above_entry" if horizon == 20 else "day5_close_above_entry",
              "status": "insufficient_future", "qualified": None,
              "entry_price": evidence["entry_price"], "entry_date": evidence["entry_date"],
              "observed_end_date": evidence["observed_end_date"],
              "observed_future_bars": evidence["observed_future_bars"],
              "minimum_close_return_pct": 3 if horizon == 20 else 0, "day20_return_pct": None,
              "last5_mean_return_pct": None, "day5_return_pct": None, "future5_mean_return_pct": None,
              "conservative_return_pct": None,
              "loss_return_pct": None, "index_contribution_pct": None}
    if evidence["status"] == "invalid_price":
        result["status"] = "invalid_price"
    elif evidence["complete"]:
        try:
            final = rows[end + horizon]["close"]
            mean = sum(float(row["close"]) for row in rows[end + horizon - 4:end + horizon + 1]) / 5
            result.update(_effective_rise(evidence["entry_price"], final, mean) if horizon == 20
                          else _effective_rise_5(evidence["entry_price"], final, mean))
        except (ValueError, TypeError, OverflowError):
            result["status"] = "invalid_price"
    return result


def _followup_extremes(rows, end: int, horizon: int = 20) -> dict[str, Any]:
    """Extremes in the next 20 actual daily bars, entered at the match close.

    Extra chart history is retained but cannot affect this observation window.
    Calendar gaps remain gaps; no row or future price is generated.
    """
    if not isinstance(horizon, int) or horizon < 1 or horizon > 120:
        raise ValueError("follow-up horizon must be an integer in 1..120")
    observed_end = min(end + horizon, len(rows) - 1)
    dates = [str(row["date"]) for row in rows[end:observed_end + 1]]
    gaps = np.diff(np.asarray(dates, dtype="datetime64[D]"))
    entry = None
    try:
        value = float(rows[end]["close"])
        if math.isfinite(value) and value > 0:
            entry = value
    except (TypeError, ValueError, OverflowError):
        pass
    result = {"basis": f"entry_close_next_{horizon}_trading_days_ohlc", "status": "no_future",
              "horizon_bars": horizon, "available_future_bars": len(rows) - end - 1,
              "complete": observed_end - end == horizon,
              "entry_price": entry, "entry_date": dates[0], "entry_absolute_index": int(end),
              "observed_end_date": dates[-1], "observed_end_absolute_index": observed_end,
              "observed_future_bars": observed_end - end,
              "large_date_gaps": [{"after_date": dates[i], "before_date": dates[i + 1],
                                   "calendar_days": int(gaps[i] / np.timedelta64(1, "D"))}
                                  for i in np.flatnonzero(gaps > np.timedelta64(31, "D"))],
              "max_gain": None, "max_loss": None}
    if end == len(rows) - 1:
        return result
    result["status"] = "invalid_price"
    try:
        prices = np.asarray([[row[key] for key in ("open", "high", "low", "close")]
                             for row in rows[end:observed_end + 1]], dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return result
    if (entry is None or not np.all(np.isfinite(prices)) or np.any(prices <= 0)
            or np.any(prices[:, 1] < np.maximum(prices[:, 0], prices[:, 3]))
            or np.any(prices[:, 2] > np.minimum(prices[:, 0], prices[:, 3]))):
        return result
    high_at = end + 1 + int(np.argmax(prices[1:, 1]))
    low_at = end + 1 + int(np.argmin(prices[1:, 2]))
    high, low = float(rows[high_at]["high"]), float(rows[low_at]["low"])
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        gain = float((np.float64(high) / entry - 1) * 100)
        loss = min(float((np.float64(low) / entry - 1) * 100), 0.)
    if not math.isfinite(gain) or not math.isfinite(loss):
        return result
    if loss == 0:
        low_at, low = end, entry
    result.update(status="ok",
                  max_gain={"pct": gain, "price": high, "date": str(rows[high_at]["date"]),
                            "absolute_index": high_at},
                  max_loss={"pct": loss, "price": low, "date": str(rows[low_at]["date"]),
                            "absolute_index": low_at})
    return result


def _iter_market_windows(conn, candidates, length, calibrated, min_followup_bars, warnings, counts, stop=None):
    for stock in candidates:
        if stop is not None and stop():
            return
        counts["visited_catalogue_stocks"] += 1
        symbol = str(stock["symbol"])
        rows = conn.execute(
            "SELECT date,open,high,low,close,volume FROM bars WHERE symbol=? ORDER BY date",
            (symbol,),
        ).fetchall()
        if len(rows) < length:
            continue
        try:
            bars = np.asarray(
                [[float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])] for row in rows],
                dtype=np.float64,
            )
        except (TypeError, ValueError):
            warnings.append(f"skipped {symbol}: non-numeric OHLC")
            continue
        if not np.all(np.isfinite(bars)) or np.any(bars[:, 1] < np.maximum(bars[:, 0], bars[:, 3])) or np.any(
            bars[:, 2] > np.minimum(bars[:, 0], bars[:, 3])
        ):
            warnings.append(f"skipped {symbol}: invalid OHLC")
            continue
        try:
            dates = np.asarray([row["date"] for row in rows], dtype="datetime64[D]")
            if np.any(np.isnat(dates)):
                raise ValueError("missing date")
        except (TypeError, ValueError):
            warnings.append(f"已跳过 {symbol}：日期无法核实")
            continue
        # No synthetic adjacency across missing history or long halts.
        # Prefix sums keep every valid window on either side searchable.
        gaps = np.diff(dates) > np.timedelta64(31, "D")
        prefix = np.concatenate(([0], np.cumsum(gaps)))
        valid_windows = prefix[length - 1:] == prefix[:len(rows) - length + 1]
        removed = int(len(valid_windows) - valid_windows.sum())
        counts["skipped_windows"] += removed
        counts["skipped_gap_stocks"] += int(removed > 0)
        nonpositive_removed = 0
        if calibrated:
            price_prefix = np.concatenate(([0], np.cumsum(np.any(bars <= 0, axis=1))))
            positive_windows = price_prefix[length:] == price_prefix[:-length]
            nonpositive_removed = int(np.count_nonzero(valid_windows & ~positive_windows))
            counts["skipped_nonpositive_windows"] += nonpositive_removed
            valid_windows &= positive_windows
            if not np.any(positive_windows):
                warnings.append(f"skipped {symbol}: non-positive prices cannot provide returns")
        if min_followup_bars:
            eligible_count = max(0, len(valid_windows) - min_followup_bars)
            counts["skipped_followup_windows"] += int(valid_windows[eligible_count:].sum())
            followup_valid = np.zeros(len(valid_windows), dtype=bool)
            if eligible_count:
                followup_valid[:eligible_count] = (prefix[length + min_followup_bars - 1:]
                                                   == prefix[:eligible_count])
                followup_gaps = int(np.count_nonzero(valid_windows[:eligible_count]
                                                     & ~followup_valid[:eligible_count]))
                counts["skipped_followup_gap_windows"] += followup_gaps
                counts["skipped_followup_windows"] += followup_gaps
            valid_windows &= followup_valid
        yield stock, symbol, bars, valid_windows, removed, nonpositive_removed



def _market_search(
    db_path: str | Path,
    candles: Sequence[dict[str, Any]],
    scope: str = "all",
    source_symbol: str = "",
    subindustry: str = "",
    top_k: int = 20,
    price_basis: str = "relative",
    match_mode: str = "visual",
    min_followup_bars: int = 20,
    query_positions: Sequence[int] | None = None,
    query_length: int | None = None,
    query_tolerance: float = 0.,
    body_only: bool = False,
    *, body_supplement: dict[str, Any] | None = None,
    ink_supplement: dict[str, Any] | None = None,
    pixel_evidence: dict[str, Any] | None = None,
    image_x_evidence: dict[str, Any] | None = None,
    candidate_window_length: int = 90,
    _forward_budget=None, _connection=None,
) -> dict[str, Any]:
    """Find similar historical windows in a SQLite market database.

    ``scope='subindustry'`` requires a known source classification or an
    explicit classification.  Unknown classifications raise ``ValueError``
    rather than silently widening the search to the whole market.

    ``price_basis='calibrated'`` requires positive real prices and includes
    daily/body percentage changes. The compatible ``relative`` default only
    compares shapes; pixel heights must not be treated as prices.

    Visual mode prioritizes the visible trajectory and its major turns;
    strict mode gives more weight to the per-candle percentage changes.

    By default, hits must have 20 subsequent bars without a >31-day gap.
    Follow-up returns are reported after retrieval and never affect ranking.
    Set ``min_followup_bars=0`` to include windows ending at the latest bar.

    For occluded candles, pass only measured OHLC and their zero-based
    ``query_positions`` in a full ``query_length``-bar window. Missing slots
    remain unobserved and never receive interpolated OHLC or daily returns.

    query_tolerance is a server-derived one-pixel budget in normalized OHLC
    units. It affects shape only; numeric queries default to exact comparison.
    """
    pixel_mode, profile_mode = pixel_evidence is not None, image_x_evidence is not None
    if pixel_mode and profile_mode:
        raise ValueError("choose one typed image evidence kind")
    image_mode = pixel_mode or profile_mode
    if body_supplement is not None and (image_mode or body_only):
        raise ValueError("body_supplement requires a full-OHLC main query")
    if ink_supplement is not None and image_mode:
        raise ValueError("ink supplement requires measured OHLC or body evidence")
    prepared_ink = None
    prepared_body = None
    forward_mode = False
    grid_forward_spec = None
    if image_mode:
        if profile_mode:
            positions, feature_bins, query_unit, x_fractions, length = _validate_image_x_profile(image_x_evidence, candidate_window_length)
            forward_mode = "observed_y_variance_px2" in image_x_evidence or "render_config" in image_x_evidence
            if forward_mode:
                validate_forward_image_profile(image_x_evidence)
                if feature_bins != 32:
                    raise ValueError("forward image reference needs the fixed 32-bin descriptor")
        else:
            if "forward_render_config" in pixel_evidence or "forward_statistics" in pixel_evidence:
                grid_forward_spec = _grid_forward_spec(pixel_evidence)
                positions, length, query_unit = (grid_forward_spec[key] for key in ("positions", "length", "unit"))
            else:
                positions, length, query_unit = _validate_pixel_evidence(pixel_evidence)
        query = query_norm = None
        calibrated = False
        weights = {}
        shape_weights = np.zeros(len(_SHAPE_NAMES))
        adjacent_count = 0
        verified_count = 0
    else:
        query_tolerance = _validate_tolerance(query_tolerance)
        query = _validate_query(candles, body_only=body_only)
        positions, length = _query_layout(len(query), query_positions, query_length)
        if price_basis not in {"relative", "calibrated"}:
            raise ValueError("price_basis must be 'relative' or 'calibrated'")
        calibrated = price_basis == "calibrated"
        if body_only and calibrated:
            raise ValueError("body-only matching compares known shapes only")
        if match_mode not in _MATCH_WEIGHTS:
            raise ValueError("match_mode must be 'visual' or 'strict'")
        weights = _match_weights(match_mode, calibrated, positions)
        shape_weights = _shape_weights(positions, length)
        adjacent_count = int(np.count_nonzero(np.diff(positions) == 1))
        verified_count = len(query)
        if body_supplement is not None:
            prepared_body = _prepare_body_supplement(body_supplement, query, positions, length,
                                                     calibrated=calibrated)
        if ink_supplement is not None:
            prepared_ink = _prepare_ink_supplement(ink_supplement, positions, length)
    flat_forward_mode = forward_mode and image_x_evidence.get("forward_statistics") == "flat_gaussian_w2_v1"
    cap_floor_mode = forward_mode and "neutral_cap_geometry" in image_x_evidence
    grid_w2_mode = grid_forward_spec is not None and grid_forward_spec.get("statistics") == "gaussian_w2_v1"
    if (isinstance(min_followup_bars, (bool, np.bool_))
            or not isinstance(min_followup_bars, (int, np.integer))
            or not 0 <= min_followup_bars <= 120):
        raise ValueError("min_followup_bars must be an integer in 0..120")
    min_followup_bars = int(min_followup_bars)
    if calibrated and np.any(query <= 0):
        raise ValueError("calibrated price matching requires strictly positive OHLC")
    if not image_mode:
        query_norm = _normalised_query(query, body_only=body_only)
    try:
        top_k = max(1, min(int(top_k), 20))
    except (TypeError, ValueError) as exc:
        raise ValueError("top_k must be an integer") from exc
    if scope not in {"all", "subindustry"}:
        raise ValueError("scope must be 'all' or 'subindustry'")

    started = time.perf_counter()
    owns_connection = _connection is None
    conn = sqlite3.connect(str(db_path)) if owns_connection else _connection
    conn.row_factory = sqlite3.Row
    warnings: list[str] = []
    if body_only:
        warnings.append("仅比较已核实的开盘、收盘实体形态；未知最高、最低和候选影线不参与归一化或评分")
    if prepared_body is not None:
        warnings.append("保留原完整OHLC评分，并在同一历史窗口核对额外已核实O/C；最终损失取两者较大值，未知最高、最低未补值")
    if prepared_ink is not None:
        warnings.append("同一历史窗口同时核对已测K线与整段可见笔画；取较大损失，未知OHLC与价格未补值，同色均线可能影响画面约束")
    if profile_mode:
        warnings.append(f"仅按声明的可见图像跨度内{feature_bins}个图像特征分区作轮廓粗参考；不是{feature_bins}根K线，查询根数、OHLC及日期仍未知；数据库候选窗口长度由调用者选择为{length}根")
        warnings.append("图像笔画可能包含均线或标注；参考指数不是匹配率，未认证蜡烛细节或整张截图完整区间" if forward_mode else
                        "图像笔画可能包含均线或标注；相关系数不是K线匹配率，未认证蜡烛细节或整张截图完整区间")
    elif pixel_mode:
        warnings.append("固定原图配色和支持网格，逐窗口比较四种全局绘图样式的实际笔画均值与标准差；参考指数不是匹配率，未恢复查询OHLC或价格" if grid_w2_mode else
                        "固定原图配色和支持网格，逐窗口比较四种全局绘图样式的离散笔画Y重心；相关系数不是K线相似率，未恢复查询OHLC或价格" if grid_forward_spec is not None else
                        "仅按原图可见颜色笔画的y重心与真实数据库实体中点做相关粗检索；相关系数不是K线相似率，未恢复查询OHLC或价格")
        if length != len(positions):
            warnings.append(f"查询共{length}个时间槽，仅使用有图像证据的{len(positions)}槽；其余槽不参与画面对照" if grid_w2_mode else
                            f"查询共{length}个时间槽，仅使用有图像证据的{len(positions)}槽；其余槽不参与相关评分")
    elif length != len(query):
        warnings.append(f"查询共{length}个时间槽，仅比较已核实的{len(query)}根K线，缺失{length - len(query)}根未补值；保留原时间位置")
    if calibrated and not adjacent_count:
        warnings.append("没有相邻且均已核实的K线，日涨跌幅评分已停用并重新归一权重")
    if not image_mode and not shape_weights[-1]:
        warnings.append("完整区间末20%不足2根已核实K线，尾段方向评分已停用")
    try:
        if forward_mode:
            conn.execute("PRAGMA query_only=ON")
            if not conn.in_transaction:
                conn.execute("BEGIN")
        stocks = conn.execute(
            "SELECT symbol,name,industry,subindustry,exchange FROM stocks ORDER BY symbol"
        ).fetchall()
        by_symbol = {str(row["symbol"]): row for row in stocks}
        source_symbol = str(source_symbol or "")
        source_row = by_symbol.get(source_symbol) if source_symbol else None
        if source_symbol and source_row is None:
            raise ValueError(f"unknown source_symbol: {source_symbol}")
        selected_subindustry = str(subindustry or "").strip()
        if scope == "subindustry":
            source_sub = str(source_row["subindustry"] or "").strip() if source_row else ""
            if selected_subindustry and source_sub and selected_subindustry != source_sub:
                raise ValueError("subindustry does not match source_symbol")
            selected_subindustry = selected_subindustry or source_sub
            if not selected_subindustry:
                raise ValueError("subindustry scope needs a known source classification or subindustry")
            if not any(str(row["subindustry"] or "").strip() == selected_subindustry for row in stocks):
                raise ValueError(f"unknown subindustry: {selected_subindustry}")
            stocks = [row for row in stocks if str(row["subindustry"] or "").strip() == selected_subindustry]
        elif selected_subindustry:
            warnings.append("subindustry ignored when scope='all'")

        candidates = [row for row in stocks if str(row["symbol"]) != source_symbol]
        catalogue_stocks = len(candidates)
        counter_keys = ("searched_stocks", "searched_windows", "skipped_windows", "skipped_gap_stocks",
                        "skipped_followup_windows", "skipped_followup_gap_windows", "skipped_nonpositive_windows",
                        "visited_catalogue_stocks")
        counts = dict.fromkeys(counter_keys, 0)
        ranked = []
        forward_lookup = {}
        grid_forward_styles = {}
        forward_evaluated = forward_undefined = 0
        forward_search_stats = dict.fromkeys(("logical_windows", "logical_hypotheses", "supported_bound_hypotheses",
            "pre_render_undefined_hypotheses", "lower_bound_pruned_hypotheses", "cap_bound_pruned_hypotheses",
            "render_hypotheses", "undefined_hypotheses", "unresolved_hypotheses"), 0)
        fallback_reason = None
        fallback_work = dict(coarse_searched_stocks=0, coarse_searched_windows=0, fine_calls=0, undefined_fine_calls=0)
        exact_prefix_work = None
        if forward_mode:
            budget = _forward_budget if _forward_budget is not None else _ForwardSearchBudget(20000, 60.)
            fixed = _forward_geometry_preflight(image_x_evidence, length)
            fallback_reason = "static_geometry:"+fixed["reason"] if not fixed["supported"] else budget.check()
            if fallback_reason is None:
                for stock, symbol, bars, valid_windows, removed, nonpositive_removed in _iter_market_windows(
                        conn, candidates, length, calibrated, min_followup_bars, warnings, counts, stop=budget.check):
                    cutoff = ranked[-1][0] if len(ranked) >= top_k else math.inf
                    best, stats = _best_forward_profile_window(image_x_evidence, bars, length, valid_windows,
                                                               cutoff, budget=budget)
                    for key in forward_search_stats:
                        forward_search_stats[key] += stats.get(key, 0)
                    counts["searched_windows"] += stats["logical_windows"]
                    counts["searched_stocks"] += int(stats["logical_windows"] > 0)
                    if best is not None:
                        distance, start, style_index, metrics = best
                        comparison = {"components": metrics["components"], "mean_correlation": metrics["mean_correlation"],
                            "render_palette_assumption": metrics.get("render_palette_assumption"),
                            "style": _FORWARD_IMAGE_STYLES[style_index],
                            "candidate_start_index": start, "candidate_window_length": length,
                            **({"cap_geometry_comparison": metrics["cap_geometry_comparison"]} if "cap_geometry_comparison" in metrics else {}),
                            **({"direction_comparison": metrics["direction_comparison"]} if "direction_comparison" in metrics else {}),
                            **({k:metrics[k] for k in ("definition","aggregation","query_y_range_px","candidate_y_range_px")} if flat_forward_mode else {})}
                        forward_lookup[(symbol, start)] = (distance, comparison)
                        ranked.append((distance, symbol, stock, start))
                        ranked.sort(key=lambda item: (item[0], item[1]))
                        del ranked[top_k:]
                    if not stats["complete_window_coverage"]:
                        fallback_reason = stats["fallback_reason"]
                        break
                if counts["visited_catalogue_stocks"] < catalogue_stocks and fallback_reason is None:
                    fallback_reason = budget.check()
                    if fallback_reason is None:
                        raise RuntimeError("forward traversal stopped without a fallback reason")
            exact_prefix_work = {**forward_search_stats, "visited_catalogue_stocks": counts["visited_catalogue_stocks"]}
            if fallback_reason is not None:
                # ponytail: replay the original bounded pass after exact work stops;
                # keep its same read snapshot rather than cache the whole market.
                counts = dict.fromkeys(counter_keys, 0)
                forward_pools = {style: [] for style in _FORWARD_IMAGE_STYLES}
                for stock, symbol, bars, valid_windows, removed, nonpositive_removed in _iter_market_windows(
                        conn, candidates, length, calibrated, min_followup_bars, warnings, counts):
                    options, count = _area_profile_window_starts(image_x_evidence, bars, positions, length, query_unit,
                        valid_windows=valid_windows if removed or min_followup_bars or nonpositive_removed else None)
                    counts["searched_windows"] += int(count)
                    counts["searched_stocks"] += int(count > 0)
                    for style, starts in options.items():
                        if starts:
                            forward_pools[style].append((starts[0][0], symbol, stock, starts))
                            forward_pools[style].sort(key=lambda item: (-item[0], item[1]))
                            del forward_pools[style][20:]
                fallback_work["coarse_searched_stocks"] = counts["searched_stocks"]
                fallback_work["coarse_searched_windows"] = counts["searched_windows"]
                window_cache = {}
                for style in _FORWARD_IMAGE_STYLES:
                    for _, symbol, stock, starts in forward_pools[style]:
                        for coefficient, start in starts:
                            key = (symbol, start)
                            if key not in window_cache:
                                actual = conn.execute("SELECT open,high,low,close FROM bars WHERE symbol=? ORDER BY date LIMIT ? OFFSET ?",
                                                      (symbol, length, start)).fetchall()
                                window_cache[key] = np.asarray([tuple(row) for row in actual], dtype=np.float64)
                            metrics = forward_image_profile_loss(image_x_evidence, window_cache[key], style)
                            fallback_work["fine_calls"] += 1
                            if metrics is None:
                                fallback_work["undefined_fine_calls"] += 1
                                continue
                            distance = float(metrics["distance"])
                            if not math.isfinite(distance) or not 0 <= distance <= 1:
                                raise ValueError("forward image comparison returned an invalid loss")
                            comparison = {"components": metrics["components"], "mean_correlation": metrics["mean_correlation"],
                                "render_palette_assumption": metrics.get("render_palette_assumption"), "style": style,
                                **({"cap_geometry_comparison": metrics["cap_geometry_comparison"]} if "cap_geometry_comparison" in metrics else {}),
                            **({"direction_comparison": metrics["direction_comparison"]} if "direction_comparison" in metrics else {}),
                                **({"coarse_moment_w2_distance": -coefficient} if "recall_y_range_px" in image_x_evidence
                                   else {"coarse_area_correlation": coefficient}),
                                "candidate_start_index": start, "candidate_window_length": length,
                                **({k:metrics[k] for k in ("definition","aggregation","query_y_range_px","candidate_y_range_px")} if flat_forward_mode else {})}
                            previous = forward_lookup.get(key)
                            if previous is None or (distance, _FORWARD_IMAGE_STYLES.index(style)) < (
                                    previous[0], _FORWARD_IMAGE_STYLES.index(previous[1]["style"])):
                                forward_lookup[key] = (distance, comparison)
                best_stocks = {}
                for (symbol, start), (distance, comparison) in forward_lookup.items():
                    entry = (distance, symbol, by_symbol[symbol], start)
                    rank_key = (distance, start, _FORWARD_IMAGE_STYLES.index(comparison["style"]))
                    if symbol not in best_stocks or rank_key < best_stocks[symbol][0]:
                        best_stocks[symbol] = (rank_key, entry)
                ranked = [entry for _, entry in best_stocks.values()]
                forward_search_stats["unresolved_hypotheses"] += 4*counts["searched_windows"]-forward_search_stats["logical_hypotheses"]
                forward_search_stats["logical_windows"] = counts["searched_windows"]
                forward_search_stats["logical_hypotheses"] = 4*counts["searched_windows"]
                warnings.append("已遍历整个所选股票范围，但精排只覆盖有界召回窗口及预算内已实际评分窗口；不是全部历史窗口的完整精排")
            else:
                warnings.append("已覆盖每只股票的全部有效历史窗口及四种全局绘图样式，仅在下界严格差于已核实结果时跳过精排；参考指数仍不代表真实K线匹配率")
        else:
            for stock, symbol, bars, valid_windows, removed, nonpositive_removed in _iter_market_windows(
                    conn, candidates, length, calibrated, min_followup_bars, warnings, counts):
                if grid_forward_spec is not None:
                    distance, start, count, style = _best_grid_forward_window(grid_forward_spec,bars,
                        valid_windows=valid_windows if removed or min_followup_bars or nonpositive_removed else None)
                    if start >= 0:
                        grid_forward_styles[(symbol,start)] = style
                elif image_mode:
                    distance, start, count = _best_pixel_evidence_window(
                        query_unit, bars, positions, length,
                        valid_windows=valid_windows if removed or min_followup_bars or nonpositive_removed else None,
                        **({"image_x_fractions": x_fractions} if profile_mode else {}))
                else:
                    distance, start, count = _best_window(query_norm, bars, query_prices=query if calibrated else None,
                                                           valid_windows=valid_windows if removed or min_followup_bars or nonpositive_removed else None,
                                                           match_mode=match_mode,
                                                           query_positions=positions, query_length=length,
                                                           query_tolerance=query_tolerance, body_only=body_only,
                                                           **({"body_supplement": prepared_body} if prepared_body is not None else {}),
                                                           **({"ink_supplement": prepared_ink} if prepared_ink is not None else {}))
                counts["searched_windows"] += int(count)
                counts["searched_stocks"] += int(count > 0)
                if start < 0:
                    continue
                ranked.append((distance, symbol, stock, start))
        searched_stocks, searched_windows = counts["searched_stocks"], counts["searched_windows"]
        skipped_windows, skipped_gap_stocks = counts["skipped_windows"], counts["skipped_gap_stocks"]
        skipped_followup_windows, skipped_followup_gap_windows = counts["skipped_followup_windows"], counts["skipped_followup_gap_windows"]
        skipped_nonpositive_windows = counts["skipped_nonpositive_windows"]
        if forward_mode:
            accounted = sum(forward_search_stats[k] for k in ("pre_render_undefined_hypotheses", "render_hypotheses",
                "lower_bound_pruned_hypotheses", "cap_bound_pruned_hypotheses", "unresolved_hypotheses"))
            if accounted != forward_search_stats["logical_hypotheses"]:
                raise RuntimeError("forward retrieval coverage accounting mismatch")
        if skipped_windows:
            warnings.append(f"已排除 {skipped_gap_stocks} 只股票内 {skipped_windows} 个跨越超过31自然日缺口的窗口（含长期停牌），未拼接缺失K线")
        if skipped_followup_windows:
            warnings.append(f"已排除 {skipped_followup_windows} 个不足{min_followup_bars}根连续后续K线的窗口，其中 {skipped_followup_gap_windows} 个后续区间有超过31自然日缺口")
        if skipped_nonpositive_windows:
            warnings.append(f"已排除 {skipped_nonpositive_windows} 个包含非正OHLC的候选窗口，未从这些价格计算涨幅；同股其余有效窗口仍参与检索")
        # Materialize chart context only for the final hits, rather than
        # constructing hundreds of bars for every stock in the market.
        results: list[dict[str, Any]] = []
        for distance, symbol, stock, start in sorted(ranked, key=lambda item: (item[0], item[1]))[:top_k]:
            rows = conn.execute(
                "SELECT date,open,high,low,close,volume FROM bars WHERE symbol=? ORDER BY date", (symbol,)
            ).fetchall()
            end = start + length - 1
            followup_count = len(rows) - end - 1
            followup_end = end + min_followup_bars
            followup_close = float(rows[followup_end]["close"]) if min_followup_bars else None
            match_close = float(rows[end]["close"])
            followup_return = float((followup_close / match_close - 1) * 100) \
                if followup_close is not None and followup_close > 0 and match_close > 0 else None
            matched = np.asarray([[row[key] for key in ("open", "high", "low", "close")]
                                  for row in rows[start:end + 1]], dtype=np.float64)
            observed = None if profile_mode else matched[positions]
            if forward_mode or grid_w2_mode:
                shape_components = {}
                score_components = {"reference_index": float(1. - distance)}
            elif image_mode:
                shape_components = {}
                score_components = {"image_x_profile_correlation" if profile_mode else "centroid_correlation": float(1. - distance)}
            else:
                components = _shape_distances(query_norm, _normalised_query(observed, body_only=body_only)[None, :, :], positions, length,
                                              query_tolerance=query_tolerance, body_only=body_only)[:, 0]
                shape_components = {name: _score(float(error)) if weight else None
                                    for name, error, weight in zip(_SHAPE_NAMES, components, shape_weights)}
                score_components = {"shape": _score(float(shape_weights @ components)),
                                    "daily_return": None, "body_return": None}
                if not calibrated:
                    score_components = dict(shape_components)
            return_error_pct_points = None
            if calibrated:
                errors = _return_errors(query, observed.T[None, :, :], positions, length)[:, 0]
                return_error_pct_points = {name: float(error * 100) if weights[name] else None
                                           for name, error in zip(("daily_return", "body_return"), errors)}
                score_components.update({name: _score(float(_return_penalty(error))) if weights[name] else None
                                         for name, error in zip(("daily_return", "body_return"), errors)})
            body_evidence = ink_evidence = None
            if not image_mode:
                original_distance = float(shape_weights @ components)
                if calibrated:
                    penalties = _return_penalty(errors)
                    original_distance = float(weights["shape"] * original_distance
                                              + weights["daily_return"] * penalties[0]
                                              + weights["body_return"] * penalties[1])
            if prepared_body is not None:
                body_distances, body_components = _body_evidence_distances(prepared_body, matched.T[None, :, :])
                body_evidence = {"combination": "max(original_distance, body_shape_distance)",
                                 "original_distance": original_distance,
                                 "body_shape_distance": float(body_distances[0]),
                                 "original_score": _score(original_distance),
                                 "body_shape_score": _score(float(body_distances[0])),
                                 "shape_components": {name: _score(float(error)) if weight else None
                                     for name, error, weight in zip(_SHAPE_NAMES, body_components[:, 0], prepared_body["weights"])}}
            if prepared_ink is not None:
                ink_distances, ink_styles = _ink_evidence_distances(prepared_ink, matched.T[None, :, :])
                ink_distance = float(ink_distances[0])
                base_distance = max(original_distance, float(body_distances[0])) if prepared_body is not None else original_distance
                if not math.isfinite(ink_distance) or abs(distance - max(base_distance, ink_distance)) > 1e-12:
                    raise ValueError("selected window must satisfy the same enabled ink constraint")
                ink_evidence = {"combination": "max(original_distance, ink_distance)",
                    "original_distance": base_distance, "original_score": _score(base_distance),
                    "ink_distance": ink_distance, "ink_score": _score(ink_distance),
                    "style": ink_styles[0], "floor_applied": ink_distance > base_distance}
            # Keep context and later history draggable; outcome extrema use
            # only the next20 bars through the shared helper.
            context = 80
            context_start = max(0, start - context)
            context_end = len(rows)
            result_bars = [
                {
                    "date": str(rows[i]["date"]),
                    "open": float(rows[i]["open"]),
                    "high": float(rows[i]["high"]),
                    "low": float(rows[i]["low"]),
                    "close": float(rows[i]["close"]),
                    "volume": rows[i]["volume"],
                }
                for i in range(context_start, context_end)
            ]
            context_prices = np.asarray([[bar[key] for key in ("open", "high", "low", "close")]
                                         for bar in result_bars], dtype=np.float64)
            previous_close = float(rows[context_start - 1]["close"]) if context_start > 0 else None
            for bar, changes in zip(result_bars, _return_series(context_prices, previous_close)):
                bar.update(changes)
            context_dates = np.asarray([row["date"] for row in rows[max(0, context_start - 1):context_end]],
                                       dtype="datetime64[D]")
            for offset in np.flatnonzero(np.diff(context_dates) > np.timedelta64(31, "D")):
                bar_index = int(offset) if context_start > 0 else int(offset) + 1
                result_bars[bar_index]["day_change_pct"] = None
            if grid_w2_mode:
                grid_comparison = grid_forward_pixel_w2(pixel_evidence,matched,grid_forward_styles[(symbol,start)])
                if grid_comparison is None:
                    raise ValueError("selected grid W2 window must remain comparable")
            followup_extremes = _followup_extremes(rows, end)
            results.append(
                {
                    "symbol": symbol,
                    "name": str(stock["name"] or ""),
                    "industry": str(stock["industry"] or ""),
                    "subindustry": str(stock["subindustry"] or ""),
                    **({"reference_index": float(1. - distance), "forward_comparison": grid_comparison} if grid_w2_mode else
                       {"reference_index": float(1. - distance), "forward_comparison": forward_lookup[(symbol, start)][1]} if forward_mode else
                       {"image_x_profile_correlation" if profile_mode else "centroid_correlation": float(1. - distance)} if image_mode
                       else {"score": _score(distance)}),
                    **({"forward_comparison": {"style": grid_forward_styles[(symbol,start)],
                            "definition": "discrete rendered ink centroid at original observed slots",
                            "palette_assumption": "fixed_original_palette_union; candidate themes do not certify query polarity"}}
                       if grid_forward_spec is not None and not grid_w2_mode else {}),
                    "score_components": score_components,
                    **({"body_evidence": body_evidence} if body_evidence is not None else {}),
                    **({"ink_evidence": ink_evidence} if ink_evidence is not None else {}),
                    "shape_components": shape_components,
                    "verified_query_bars": verified_count,
                    "missing_query_bars": None if profile_mode else length - verified_count,
                    **({"query_candle_count": None, "candidate_window_length": length,
                        "image_feature_bin_count": feature_bins, "observed_feature_bins": len(positions)} if profile_mode else {}),
                    **({"observed_pixel_positions": len(positions),
                        "missing_pixel_positions": length - len(positions)} if pixel_mode else {}),
                    "query_length": None if profile_mode else length,
                    "return_error_pct_points": return_error_pct_points,
                    "range_change_pct": float((matched[-1, 3] / matched[0, 3] - 1) * 100)
                    if np.all(matched > 0) else None,
                    "start_date": str(rows[start]["date"]),
                    "end_date": str(rows[end]["date"]),
                    "followup_bars": int(followup_count),
                    "followup_horizon": min_followup_bars,
                    "end_of_followup_date": str(rows[followup_end]["date"]) if min_followup_bars else None,
                    "followup_return_pct": followup_return,
                    "followup_max_gain_pct": (followup_extremes["max_gain"] or {}).get("pct"),
                    "followup_extremes": followup_extremes,
                    "outcome": _followup_outcome(rows, end),
                    "bars": result_bars,
                    "match_start": int(start - context_start),
                    "match_end": int(end - context_start),
                    "distance": float(distance),
                }
            )
        if not results and forward_mode and searched_windows:
            warnings.append("没有候选能按同一原图笔画规则完成画面对照，未生成参考结果")
        elif not results and min_followup_bars:
            warnings.append(f"没有找到满足至少{min_followup_bars}根连续后续K线条件的历史片段；本次没有生成匹配结果")
        query_returns = None
        if calibrated:
            query_returns = [{"day_change_pct": None, "body_change_pct": None} for _ in range(length)]
            for i, (position, changes) in enumerate(zip(positions, _return_series(query))):
                if i and position != positions[i - 1] + 1:
                    changes["day_change_pct"] = None
                query_returns[int(position)] = changes
        return {
            "results": results,
            "score_method": "ohlc-ink-evidence-v13" if prepared_ink is not None else "ohlc-body-evidence-v12" if prepared_body is not None else "image-forward-flat-w2-reference-v1" if flat_forward_mode else "image-forward-cap-reference-v2" if cap_floor_mode else "image-forward-reference-v2" if forward_mode else "image-x-profile-correlation-v1" if profile_mode else "ink-forward-w2-reference-v1" if grid_w2_mode else "ink-forward-centroid-correlation-v1" if grid_forward_spec is not None else "ink-centroid-correlation-v1" if pixel_mode else "body-shape-v11" if body_only else "ohlc-shape-returns-v11" if calibrated else "ohlc-shape-v11",
            **({"score_unit": "reference_index" if forward_mode else "correlation", "query_candle_count": None, "query_ohlc": None,
                "candidate_window_length": length, "image_feature_bin_count": feature_bins,
                "observed_feature_bins": len(positions), "missing_feature_bins": feature_bins - len(positions),
                "observed_bins": positions.tolist(), "x_fraction": x_fractions.tolist(),
                "image_x_bounds_px": list(image_x_evidence["image_x_bounds_px"]),
                "x_scope": image_x_evidence["x_scope"],
                "pixel_evidence_kind": image_x_evidence["kind"]} if profile_mode else {}),
            **({"score_unit": "reference_index" if grid_w2_mode else "correlation", "observed_pixel_positions": len(positions),
                "missing_pixel_positions": length - len(positions),
                "pixel_evidence_kind": pixel_evidence["kind"]} if pixel_mode else {}),
            **({"body_evidence": {"combination": "max(original_distance, body_shape_distance)",
                                 "original_score_method": "ohlc-shape-returns-v11" if calibrated else "ohlc-shape-v11",
                                 "query_positions": prepared_body["positions"].tolist(),
                                 "verified_query_bodies": len(prepared_body["positions"]),
                                 "added_query_bodies": prepared_body["added_count"],
                                 "query_tolerance": prepared_body["tolerance"],
                                 "shape_component_weights": {name: float(weight) for name, weight in zip(_SHAPE_NAMES, prepared_body["weights"])}}}
               if prepared_body is not None else {}),
            **({"score_unit": "engineering_percent", "ink_evidence": {
                    "combination": "max(original_distance, ink_distance)",
                    "original_score_method": "ohlc-body-evidence-v12" if prepared_body is not None else "body-shape-v11" if body_only else "ohlc-shape-returns-v11" if calibrated else "ohlc-shape-v11",
                    "query_length": length, "observed_positions": prepared_ink["positions"].tolist(),
                    "additional_positions": np.setdiff1d(prepared_ink["positions"], positions).tolist(),
                    "statistics": "gaussian_w2_v1", "styles": list(_FORWARD_IMAGE_STYLES)}}
                if prepared_ink is not None else {}),
            "field_mode": "image_x_profile" if profile_mode else "pixel_ink" if pixel_mode else "body" if body_only else "ohlc",
            "match_mode": "image_x_profile" if profile_mode else "image_geometry" if grid_w2_mode else "centroid" if pixel_mode else match_mode,
            "query_tolerance": None if image_mode else query_tolerance,
            "min_followup_bars": min_followup_bars,
            "price_basis": "unmeasured" if image_mode else price_basis,
            "score_weights": weights,
            "shape_component_weights": {} if image_mode else {name: float(weight) for name, weight in zip(_SHAPE_NAMES, shape_weights)},
            "verified_daily_return_pairs": adjacent_count if calibrated else 0,
            "return_error_scale_pct_points": _RETURN_ERROR_SCALE * 100 if calibrated else None,
            "query_range_change_pct": float((query[-1, 3] / query[0, 3] - 1) * 100)
            if calibrated and positions[0] == 0 and positions[-1] == length - 1 else None,
            "query_returns": query_returns,
            "query_length": None if profile_mode else length,
            "query_positions": None if profile_mode else positions.tolist(),
            "verified_query_bars": verified_count,
            "missing_query_bars": None if profile_mode else length - verified_count,
            "searched_stocks": searched_stocks,
            "catalogue_stocks": catalogue_stocks,
            "searched_windows": searched_windows,
            "skipped_windows": skipped_windows,
            "skipped_gap_stocks": skipped_gap_stocks,
            **({"skipped_nonpositive_windows": skipped_nonpositive_windows} if skipped_nonpositive_windows else {}),
            **({"forward_search": {**forward_search_stats,
                    "accounting_version": "exact_partition_and_fallback_work_v1",
                    "ranking_method": "all_valid_windows_with_lower_bound_pruning" if fallback_reason is None else "bounded_coarse_fallback",
                    "complete_window_coverage": fallback_reason is None, "scores_unchanged": True,
                    "fallback_reason": fallback_reason, "coarse_scan_complete": fallback_reason is not None,
                    "exact_prefix_work": exact_prefix_work, "fallback_work": fallback_work,
                    "total_fine_calls": forward_search_stats["render_hypotheses"]+fallback_work["fine_calls"],
                    "shortlist_complete": fallback_reason is None, "global_pixel_optimum_proven": False}} if forward_mode else {}),
            "skipped_followup_windows": skipped_followup_windows,
            "skipped_followup_gap_windows": skipped_followup_gap_windows,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            "warnings": warnings,
        }
    finally:
        if owns_connection:
            conn.close()


def search(
    db_path: str | Path,
    candles: Sequence[dict[str, Any]],
    scope: str = "all",
    source_symbol: str = "",
    subindustry: str = "",
    top_k: int = 20,
    price_basis: str = "relative",
    match_mode: str = "visual",
    min_followup_bars: int = 20,
    query_positions: Sequence[int] | None = None,
    query_length: int | None = None,
    query_tolerance: float = 0.,
    body_only: bool = False,
    *, body_supplement: dict[str, Any] | None = None,
    ink_supplement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Search measured OHLC; missing candles need their original time slots.

    The existing OHLC validation, scores and default behavior are unchanged.
    """
    return _market_search(db_path, candles, scope, source_symbol, subindustry,
                          top_k, price_basis, match_mode, min_followup_bars,
                          query_positions, query_length, query_tolerance, body_only,
                          **({"body_supplement": body_supplement} if body_supplement is not None else {}),
                          **({"ink_supplement": ink_supplement} if ink_supplement is not None else {}))


def search_pixel_evidence(
    db_path: str | Path,
    evidence: dict[str, Any],
    scope: str = "all",
    source_symbol: str = "",
    subindustry: str = "",
    top_k: int = 20,
    min_followup_bars: int = 20,
) -> dict[str, Any]:
    """Coarse retrieval from server-owned original-image y statistics.

    Accepts no query OHLC. Pixel positions with no observation are absent and
    cannot influence correlation. The caller, rather than this numeric matcher,
    must authorize the image scope and original layout; provenance strings alone
    do not authenticate client input. Returns a correlation coefficient, never
    a percentage candlestick similarity or query price.
    """
    if evidence is None:
        raise ValueError("pixel evidence is required")
    return _market_search(db_path, None, scope, source_symbol, subindustry,
                          top_k, min_followup_bars=min_followup_bars,
                          pixel_evidence=evidence)


def search_image_x_profile(
    db_path: str | Path,
    evidence: dict[str, Any],
    candidate_window_length: int = 90,
    scope: str = "all",
    source_symbol: str = "",
    subindustry: str = "",
    top_k: int = 20,
    min_followup_bars: int = 20,
    *, _forward_budget=None, _connection=None,
) -> dict[str, Any]:
    """Coarse image-X features versus an explicitly selected real DB length.

    Image bins never imply a query candle count, dates, time grid or OHLC. The
    caller must authorize the declared original-image span; a hash or tag alone
    grants no HTTP/semantic authority. Only observed feature bins are scored.
    """
    if evidence is None:
        raise ValueError("image X profile is required")
    return _market_search(db_path, None, scope, source_symbol, subindustry,
                          top_k, min_followup_bars=min_followup_bars,
                          image_x_evidence=evidence, candidate_window_length=candidate_window_length,
                          _forward_budget=_forward_budget, _connection=_connection)


def search_image_x_profiles(
    db_path: str | Path,
    evidence: dict[str, Any],
    candidate_window_lengths: Sequence[int] = (48, 64, 90, 128),
    scope: str = "all",
    source_symbol: str = "",
    subindustry: str = "",
    top_k: int = 20,
    min_followup_bars: int = 20,
) -> dict[str, Any]:
    """Explicit multi-duration policy; no query count or new market traversal.

    A stock's best coefficient across the selected real DB lengths is retained.
    Per-length stock counts are separate: summing them would double count stocks.
    """
    if (not isinstance(candidate_window_lengths, (list, tuple))
            or not 1 <= len(candidate_window_lengths) <= 4):
        raise ValueError("choose one to four explicit candidate window lengths")
    lengths = []
    for length in candidate_window_lengths:
        _validate_image_x_profile(evidence, length)
        if int(length) in lengths:
            raise ValueError("candidate window lengths must be distinct")
        lengths.append(int(length))
    try:
        top_k = max(1, min(int(top_k), 20))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("top_k must be an integer") from exc
    started = time.perf_counter()
    forward = "render_config" in evidence or "observed_y_variance_px2" in evidence
    budget = _ForwardSearchBudget(20000, 60.) if forward else None
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN")
        parts = [search_image_x_profile(db_path, evidence, length, scope, source_symbol,
                    subindustry, top_k, min_followup_bars, _forward_budget=budget, _connection=conn) for length in lengths]
    finally:
        conn.close()
    best = {}
    for part in parts:
        for hit in part["results"]:
            previous = best.get(hit["symbol"])
            if previous is None or hit["distance"] < previous["distance"]:
                best[hit["symbol"]] = hit
    out = dict(parts[0])
    out.update(results=sorted(best.values(), key=lambda hit: (hit["distance"], hit["symbol"]))[:top_k],
               candidate_window_length=None, candidate_window_lengths=lengths,
               searched_stocks=None, skipped_gap_stocks=None,
               search_stats_by_candidate_length=[{key: part[key] for key in
                   ("candidate_window_length", "catalogue_stocks", "searched_stocks", "searched_windows", "skipped_windows",
                    "skipped_gap_stocks", "skipped_followup_windows", "skipped_followup_gap_windows")}
                   for part in parts],
               elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
               warnings=list(dict.fromkeys(warning for part in parts for warning in part["warnings"])))
    for key in ("searched_windows", "skipped_windows", "skipped_followup_windows", "skipped_followup_gap_windows"):
        out[key] = sum(part[key] for part in parts)
    if out["score_method"] in {"image-forward-reference-v2", "image-forward-cap-reference-v2", "image-forward-flat-w2-reference-v1"}:
        out["forward_search"] = {
            "by_candidate_length": [{"candidate_window_length": part["candidate_window_length"], **part["forward_search"]} for part in parts],
            "render_hypotheses": sum(part["forward_search"]["render_hypotheses"] for part in parts),
            "undefined_hypotheses": sum(part["forward_search"]["undefined_hypotheses"] for part in parts),
            "shortlist_complete": all(part["forward_search"]["shortlist_complete"] for part in parts),
            "complete_window_coverage": all(part["forward_search"]["complete_window_coverage"] for part in parts),
            "accounting_version": "exact_partition_and_fallback_work_v1",
            "ranking_method": "all_valid_windows_with_lower_bound_pruning" if all(part["forward_search"]["complete_window_coverage"] for part in parts) else "bounded_coarse_fallback",
            "fallback_reason": list(dict.fromkeys(part["forward_search"]["fallback_reason"] for part in parts if part["forward_search"]["fallback_reason"])),
            "coarse_scan_complete": any(not part["forward_search"]["complete_window_coverage"] for part in parts) and all(part["forward_search"]["coarse_scan_complete"] for part in parts if not part["forward_search"]["complete_window_coverage"]),
            "total_fine_calls": sum(part["forward_search"]["total_fine_calls"] for part in parts),
            "global_pixel_optimum_proven": False}
    return out


__all__ = ["extract_candles", "image_ink_evidence", "search", "search_pixel_evidence", "search_image_x_profile", "search_image_x_profiles", "image_x_profile", "forward_image_profile_loss", "validate_forward_image_profile"]
