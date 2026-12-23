"""Regression: measured pixels must reproduce bodies, never coloured MAs."""
import io
import unittest
import matcher as engine

from PIL import Image, ImageDraw
import numpy as np

from matcher import extract_candles, _wick_span


def chart():
    image = Image.new('RGB', (720, 430), '#191919')
    draw = ImageDraw.Draw(image)
    for y in range(35, 330, 35):
        draw.line((0, y, 680, y), fill='#333333')
    expected = []
    for i in range(24):
        x = 24 + i * 26
        top = 82 + abs(i - 8) * 5
        bottom = top + 20 + (i % 4) * 7
        high, low = top - 12, bottom + 14
        color = '#ff3d3b' if i % 2 == 0 else '#43bc7c'
        draw.line((x, high, x, low), fill=color, width=2)
        draw.rectangle((x - 6, top, x + 6, bottom), outline=color,
                       fill=None if i % 2 == 0 else color)
        expected.append((x, high, low, bottom if i % 2 == 0 else top,
                         top if i % 2 == 0 else bottom))
        # Volume uses the same colours, but is a separate panel.
        draw.rectangle((x - 5, 395 - i % 4 * 7, x + 5, 418), fill=color)
    for color, y1, y2 in [('#e24663', 305, 252), ('#6ab01c', 270, 190),
                          ('#ff9128', 310, 250), ('#00becc', 295, 200)]:
        draw.line((5, y1, 660, y2), fill=color, width=2)
    # Hide a hollow candle's lower horizontal edge. Its two sides still
    # delimit the body; a counts-only heuristic turns this into a doji.
    x, _, _, bottom, _ = expected[4]
    draw.line((x - 4, bottom, x + 4, bottom), fill='white', width=2)
    draw.text((15, 2), 'RED HEADER', fill='#ff3d3b')
    for y in range(80, 300, 10):
        draw.rectangle((710, y, 715, y + 5), fill='#ff3d3b')
    return image, expected


def png(image):
    data = io.BytesIO()
    image.save(data, format='PNG')
    return data.getvalue()


class PixelMeasurementTests(unittest.TestCase):
    def test_soft_caps_cannot_borrow_transverse_paint_from_neighbour_axes(self):
        for target, missing, local in ((9, {3, 11, 12}, False), (0, {3, 11, 12}, False),
                                      (9, {3, 8, 11, 12}, False), (9, {3, 11, 12}, True)):
            rgb = np.full((145, 425, 3), 25, np.uint8)
            for i in set(range(20)) - missing:
                x = 20 + i * 20
                rgb[40:91, x:x+2] = (255, 61, 59)
                rgb[50:71, x-4:x+6] = (255, 61, 59)
            x = 20 + target * 20
            # The literal body remains50..70. This overlaid MA/smear must
            # never supply a false close at30, including beside missing slots.
            left, right = (x-10, x+11) if local else (1, 424)
            rgb[30, left:right] = (90, 36, 36)
            rgb[31:50, x-2:x+4] = (90, 36, 36)
            rgb[30:91, x:x+2] = (255, 61, 59)
            yy, xx = np.indices(rgb.shape[:2])
            rgb[np.all(rgb == (255, 61, 59), axis=2) & ((yy+xx) % 2 == 0)] = (254, 61, 59)
            # A local same-colour overlay still lacks body authorization;
            # not reaching another axis cannot serve as positive cap proof.
            for body_only in ((True,) if local else (False, True)):
                with self.subTest(target=target, missing=sorted(missing), local=local, body_only=body_only):
                    result = extract_candles(png(Image.fromarray(rgb)), allow_partial=True,
                                             body_only=body_only,
                                             candle_colors={'up': '#ff3d3b', 'down': '#00bd80'})
                    self.assertTrue(result.get('pixel_verified'), result.get('error'))
                    self.assertEqual(len(result['candles']), 20)
                    expected = set(range(20)) - missing - {target}
                    self.assertEqual({i for i, c in enumerate(result['candles']) if c}, expected)
                    for i in expected:
                        c = result['candles'][i]
                        self.assertAlmostEqual(c['x'] * 425, 20 + i*20 + .5)
                        for field, y in (('open', 70), ('close', 50), ('high', 40), ('low', 90)):
                            if body_only and field in ('high', 'low'):
                                self.assertIsNone(c[field])
                                self.assertIsNone(c['pixel'][field+'_y'])
                            else:
                                self.assertAlmostEqual(c['pixel'][field+'_y'] * 145, y)

    def test_soft_filled_perimeter_keeps_its_independent_literal_caps(self):
        rgb = np.full((145, 520, 3), 25, np.uint8)
        known = set(range(20)) - {3, 11, 12}
        for i in known:
            x, top, bottom = 15+i*25, 50+i%3, 80+i%3
            rgb[top:bottom+1, x-7:x+8] = (92, 32, 32)
            rgb[top+3:bottom-2, x-3:x+4] = (250, 48, 48)
            rgb[20:111, x] = (250, 48, 48)
        yy, xx = np.indices(rgb.shape[:2])
        rgb[np.all(rgb == (250, 48, 48), axis=2) & ((yy+xx) % 2 == 0)] = (249, 48, 48)
        result = extract_candles(png(Image.fromarray(rgb)), allow_partial=True,
                                 candle_colors={'up': '#fa3030', 'down': '#00bd80'})
        self.assertTrue(result.get('pixel_verified'), result.get('error'))
        self.assertEqual(len(result['candles']), 20)
        self.assertEqual({i for i, c in enumerate(result['candles']) if c}, known)
        for i in known:
            for field, y in (('open', 80+i%3), ('close', 50+i%3), ('high', 20), ('low', 110)):
                self.assertAlmostEqual(result['candles'][i]['pixel'][field+'_y'] * 145, y)

    def test_adjacent_coloured_wick_marks_ambiguity_without_extending_the_ray(self):
        for light in (False, True):
            background = (230, 230, 230) if light else (25, 25, 25)
            green = (13, 166, 120) if light else (0, 192, 128)
            weak = (100, 188, 166) if light else (73, 174, 144)
            colors = {'up': '#ff3d3b', 'down': '#%02x%02x%02x' % green}
            for kind in ('aligned', 'offcenter', 'wide_ma', 'background_gap'):
                rgb = np.full((110, 120, 3), background, np.uint8)
                rgb[35:51, 46:55] = green
                if kind == 'aligned':
                    rgb[20:81, 50] = green
                elif kind == 'offcenter':
                    rgb[20:81, 51] = weak
                elif kind == 'wide_ma':
                    rgb[51:57, 51:95] = green
                else:
                    rgb[52:81, 51] = green
                masks = engine._colour_masks(rgb, colors)
                soft = engine._colour_masks(rgb, colors, antialias=True)
                ambiguity = []
                span = _wick_span(rgb, masks[1], soft[1], 50., 9., 35, 50,
                                  True, ambiguity=ambiguity)
                with self.subTest(light=light, kind=kind):
                    self.assertEqual(span, (20, 80) if kind == 'aligned' else (35, 50))
                    self.assertEqual(bool(ambiguity), kind == 'offcenter')

    def test_broad_antialias_wicks_keep_their_true_short_body_caps(self):
        for width in (3, 7):
            rgb = np.full((130, 520, 3), 25, np.uint8)
            for i in range(20):
                x = 15 + i * 25
                for y in range(20, 111):
                    colour = np.array((250, 48 + y % 2, 48), float)
                    rgb[y, x-width//2:x+width//2+1] = np.rint(25 + .3*(colour-25)).astype(np.uint8)
                    rgb[y, x] = colour
                rgb[60+i%3, x-width//2:x+width//2+1] = (250, 48, 48)
            result = extract_candles(png(Image.fromarray(rgb)), allow_partial=True,
                                    candle_colors={'up': '#fa3030', 'down': '#00bd80'})
            with self.subTest(width=width):
                self.assertEqual(result['coverage']['verified_count'], 20)
                for i, candle in enumerate(result['candles']):
                    for field, y in (('open', 60+i%3), ('close', 60+i%3), ('high', 20), ('low', 110)):
                        self.assertAlmostEqual(candle['pixel'][field+'_y'] * 130, y, delta=1e-9)

    def test_soft_cap_recovery_cannot_substitute_a_brighter_internal_rectangle(self):
        for ambiguous in (False, True):
            rgb = np.full((145, 425, 3), 25, np.uint8)
            for slot in range(20):
                x, core = 20 + slot * 20, (117 + slot % 2, 39, 39)
                rgb[50:91, x-4:x+6] = core
                if ambiguous:
                    rgb[45:96, x-4:x+6] = (60, 10, 10)  # Hue halo, no body luminance.
                    rgb[50:60, x-4:x+6] = (80, 0, 0)
                    rgb[81:91, x-4:x+6] = (95, 10, 10)
                    rgb[60:81, x-4:x+6] = core
                rgb[30:111, x:x+2] = core
            result = extract_candles(png(Image.fromarray(rgb)), allow_partial=True,
                                     candle_colors={'up': '#752727', 'down': '#00bd80'})
            with self.subTest(ambiguous=ambiguous):
                if ambiguous:
                    self.assertFalse(result.get('pixel_verified'))
                    self.assertTrue(result.get('error'))
                else:
                    self.assertTrue(result.get('pixel_verified'))
                    self.assertEqual(result['coverage']['verified_count'], 20)
                    for bar in result['candles']:
                        for field, y in [('open', 90), ('high', 30), ('low', 110), ('close', 50)]:
                            self.assertAlmostEqual(bar['pixel'][field + '_y'] * result['height'], y)

    def test_band_cut_hollow_requires_complete_original_body_proof(self):
        for kind in ('clear', 'white_ma', 'same_colour_ma', 'missing_far_cap', 'painted_wick_tip'):
            rgb = np.full((145, 425, 3), 25, np.uint8)
            for slot in range(20):
                x, color = 20 + slot * 20, (117 + slot % 2, 39, 39)
                rgb[30:50, x:x+2] = rgb[91:111, x:x+2] = color
                rgb[50:91, x-4] = rgb[50:91, x+5] = color
                rgb[50, x-4:x+6] = rgb[90, x-4:x+6] = color
            if kind != 'clear':
                rgb[70, 10:414] = (180, 124, 124) if kind == 'same_colour_ma' else (250, 250, 250)
            if kind == 'missing_far_cap':
                x = 20 + 9 * 20
                rgb[90, x-3:x+5] = 25
            if kind == 'painted_wick_tip':
                rgb[110, 10:414] = (250, 250, 250)
            if kind in ('white_ma', 'same_colour_ma'):
                # Pixels alone cannot assign continued walls to the price panel.
                self.assertFalse(extract_candles(png(Image.fromarray(rgb)),
                                 candle_colors={'up': '#752727', 'down': '#00bd80'}).get('pixel_verified'))
            for partial in (False, True):
                with self.subTest(kind=kind, partial=partial):
                    body_only = kind == 'painted_wick_tip' and partial
                    result = extract_candles(png(Image.fromarray(rgb)), allow_partial=partial,
                                             primary_plot_bounds=[0, 0, 1, 1],
                                             body_only=body_only, candle_colors={'up': '#752727', 'down': '#00bd80'})
                    if kind in ('missing_far_cap', 'painted_wick_tip') and not partial:
                        self.assertFalse(result.get('pixel_verified'))
                        continue
                    self.assertTrue(result.get('pixel_verified'), result.get('error'))
                    self.assertEqual(len(result['candles']), 20)
                    for slot, bar in enumerate(result['candles']):
                        if kind == 'missing_far_cap' and slot == 9:
                            self.assertIsNone(bar)
                            continue
                        self.assertIsNotNone(bar)
                        for field, y in [('open', 90), ('high', 30), ('low', 110), ('close', 50)]:
                            if body_only and field in ('high', 'low'):
                                self.assertIsNone(bar[field])
                                self.assertIsNone(bar['pixel'][field + '_y'])
                            else:
                                self.assertAlmostEqual(bar['pixel'][field + '_y'] * result['height'], y)

    def test_band_recovery_cannot_turn_crosshair_panels_into_price_candles(self):
        for panel in ('volume', 'title'):
            for bridge in (False, True):
                rgb = np.full((170, 425, 3), 25, np.uint8)
                for slot in range(20):
                    x, color = 20 + slot * 20, (117 + slot % 2, 39, 39)
                    rgb[30:91, x] = color
                    rgb[50:69, x-2:x+3] = color
                    if panel == 'volume':
                        rgb[93:100, x] = color
                        rgb[100:121, x-2:x+3] = color
                if panel == 'title':
                    rgb[21:25, 18:23] = (117, 39, 39)
                    rgb[25:28, 20] = (117, 39, 39)
                if bridge:
                    if panel == 'volume':
                        rgb[91:93, 20] = (250, 250, 250)
                    else:
                        rgb[28:30, 20] = (250, 250, 250)
                result = extract_candles(png(Image.fromarray(rgb)), allow_partial=True,
                                         candle_colors={'up': '#752727', 'down': '#00bd80'})
                with self.subTest(panel=panel, bridge=bridge):
                    self.assertTrue(result.get('pixel_verified'), result.get('error'))
                    self.assertEqual(len(result['candles']), 20)
                    for slot, bar in enumerate(result['candles']):
                        if bridge and slot == 0:
                            self.assertIsNone(bar)
                            continue
                        self.assertIsNotNone(bar)
                        for field, y in [('open', 68), ('high', 30), ('low', 90), ('close', 50)]:
                            self.assertAlmostEqual(bar['pixel'][field + '_y'] * result['height'], y)

    def test_band_cut_cannot_recover_a_separate_rectangle_outside_primary_plot(self):
        rgb = np.full((145, 425, 3), 25, np.uint8)
        for slot in range(20):
            x, color = 20 + slot * 20, (117 + slot % 2, 39, 39)
            rgb[30:50, x:x+2] = color
            for top, bottom in ((50, 69), (71, 98)):
                rgb[top:bottom+1, x-4] = rgb[top:bottom+1, x+5] = color
                rgb[top, x-4:x+6] = rgb[bottom, x-4:x+6] = color
        # The separator hides both adjoining caps. Local walls alone cannot
        # distinguish one occluded candle from price plus a separate VOL box.
        rgb[69:72, 10:415] = (250, 250, 250)
        raw = png(Image.fromarray(rgb))
        for primary in (None, [0, 20/145, 1, 70/145], [False, 0, True, 1],
                        [0, 0, 1, float('inf')]):
            for body in (False, True):
                with self.subTest(primary=primary, body=body):
                    result = extract_candles(raw, allow_partial=True, body_only=body,
                                             primary_plot_bounds=primary,
                                             candle_colors={'up': '#752727', 'down': '#00bd80'})
                    self.assertFalse(result.get('pixel_verified'))
                    self.assertTrue(result.get('error'))

    def test_neighbor_palette_joins_real_shades_without_widening_rgb_radius(self):
        rgb = np.full((32, 88, 3), 25, dtype=np.uint8)
        rgb[6:26, 6:11] = (52, 102, 73)
        for x, color in zip((20, 32, 44), ((62, 183, 122), (66, 185, 124), (75, 187, 132))):
            rgb[6:26, x:x + 4] = color
        rgb[6:26, 70:71] = (230, 255, 240)
        original = engine._colour_masks(rgb)[1]
        retry = engine._colour_masks(rgb, palette_neighbours=True)[1]
        self.assertTrue(original[12, 8])
        self.assertFalse(retry[12, 8])
        for x in (21, 33, 45):
            self.assertFalse(original[12, x])
            self.assertTrue(retry[12, x])
        self.assertFalse(retry[12, 70])
        self.assertFalse(retry[12, 0])

    def test_same_colour_ma_at_wick_tip_never_becomes_a_body_edge(self):
        # Drawn truth: body50..70, wick40..90. Slot9's wick reaches30;
        # a weak same-colour MA at30 is not its actual close/body edge50.
        rgb = np.full((145, 425, 3), 25, dtype=np.uint8)
        for slot in range(20):
            if slot in (3, 11, 12):
                continue
            x = 20 + slot * 20
            rgb[40:91, x:x + 2] = (255, 61, 59)
            rgb[50:71, x - 4:x + 6] = (255, 61, 59)
        x = 20 + 9 * 20
        rgb[30:91, x:x + 2] = (255, 61, 59)
        rgb[30, 1:424] = (80, 34, 34)
        rgb[30, x:x + 2] = rgb[30, x - 4] = (255, 61, 59)
        yy, xx = np.indices(rgb.shape[:2])
        rgb[np.all(rgb == (255, 61, 59), axis=2) & ((yy + xx) % 2 == 0)] = (254, 61, 59)
        result = extract_candles(png(Image.fromarray(rgb)), allow_partial=True,
                                 candle_colors={'up': '#ff3d3b', 'down': '#00bd80'})
        self.assertNotIn('error', result)
        self.assertEqual(len(result['candles']), 20)
        for slot, bar in enumerate(result['candles']):
            if slot in (3, 11, 12):
                self.assertIsNone(bar)
            else:
                if slot != 9:
                    self.assertIsNotNone(bar, 'clear candles must remain available around the ambiguous wick')
            if bar is not None:
                self.assertAlmostEqual(bar['x'] * 425, 20 + slot * 20 + .5)
                actual = [bar['pixel'][key] * 145 for key in ('high_y', 'low_y', 'open_y', 'close_y')]
                np.testing.assert_allclose(actual, [30 if slot == 9 else 40, 90, 70, 50], atol=1e-8)

    def test_transverse_stroke_beyond_a_painted_gap_keeps_an_empty_slot(self):
        # Actual RGB: a white MA joins the real wick to a wider red stroke.
        # Its endpoint is ambiguous; neither side may become invented OHLC.
        for missing in (0, 9, 19):
            rgb = np.full((145, 425, 3), 25, dtype=np.uint8)
            for slot in range(20):
                x = 20 + slot * 20
                rgb[40:91, x:x + 2] = (255, 61, 59)
                rgb[50:71, x - 4:x + 6] = (255, 61, 59)
            rgb[91:94, 1:424] = (250, 250, 250)
            x = 20 + missing * 20
            rgb[94:96, x - 3:x + 5] = (110, 45, 45)
            raw = png(Image.fromarray(rgb))
            with self.subTest(slot=missing):
                self.assertIn('error', extract_candles(raw))
                result = extract_candles(raw, allow_partial=True)
                self.assertNotIn('error', result)
                self.assertEqual(len(result['candles']), 20)
                self.assertEqual([i for i, c in enumerate(result['candles']) if c is None], [missing])
                for i, candle in enumerate(result['candles']):
                    if i != missing:
                        actual = [candle['pixel'][k] * 145 for k in ('high_y', 'low_y', 'open_y', 'close_y')]
                        np.testing.assert_allclose(actual, [40, 90, 70, 50], atol=1e-8)

    def test_ambiguous_rgb_wicks_never_invent_long_hollow_ohlc(self):
        background = np.array([25., 25., 25.])
        for colour in ((255, 61, 59), (55, 25, 25), (25, 25, 55)):
            for x, center, right in ((100, 100., 107), (101, 100.5, 107), (100, 100.5, 108)):
                for width in (1, 2, 3, 4):
                    for foreign in (None, (25, 150, 25), (255, 255, 255)):
                        with self.subTest(colour=colour, x=x, center=center, width=width, foreign=foreign):
                            image = Image.new('RGB', (200, 300), '#191919'); draw = ImageDraw.Draw(image)
                            draw.line((x, 30, x, 260), fill='#ff3d3b', width=width)
                            draw.line((x, 121, x, 149), fill=colour, width=width)
                            for y in (120, 150):
                                draw.line((94, y, right, y), fill='#ff3d3b')
                            for side in (94, right):
                                draw.line((side, 121, side, 150), fill='#ff3d3b')
                            for y in (122, 123):
                                draw.line((90, y, 110, y), fill='#de60e2')
                            if foreign is not None:
                                draw.rectangle((102, 121, 103, 149), fill=foreign)
                            rgb = np.asarray(image); masks = engine._colour_masks(rgb)
                            row = (center, 94, right + 1, 30, 260, 120, 120, True)
                            # Parallel paint can make this slot uncertain/null.
                            # It must never authorize an invented long body.
                            self.assertIsNone(engine._recover_hollow_body(row, rgb, masks, 0, background))
                            self.assertIsNone(engine._recover_hollow_body(row, rgb, masks, 0, background, proof_only=True))
        # A broad weak-blue halo is also unverified RGB paint, even though
        # its luminance is close to background. Conservative recovery abstains.
        rgb = np.asarray(image).copy()
        rgb[121:150, 95:108] = (25, 25, 55)
        masks = engine._colour_masks(rgb)
        self.assertIsNone(engine._recover_hollow_body(row, rgb, masks, 0, background))

    def test_global_phase_recovers_130_slots_with_61_exact_visible_bodies(self):
        # This drawn truth used to reject, despite 61 complete bodies.
        holes = ((10, 23), (45, 58), (80, 93))
        visible = [i for i in range(130) if i % 3 != 2
                   and not any(first <= i < last for first, last in holes)]
        self.assertEqual(len(visible), 61)
        image = Image.new('RGB', (910, 220), '#181818')
        draw = ImageDraw.Draw(image)
        truth = {}
        for slot in visible:
            x, y = round(20 + 6.6 * slot), slot % 13
            draw.line((x, 40 + y, x, 145 + y), fill='#00c188')
            draw.rectangle((x - 1, 65 + y, x + 1, 115 + y), fill='#00c188')
            truth[slot] = (x, 40 + y, 145 + y, 65 + y, 115 + y)
        result = extract_candles(png(image), allow_partial=True)
        self.assertNotIn('error', result)
        self.assertEqual(len(result['candles']), 130)
        self.assertEqual([i for i, bar in enumerate(result['candles']) if bar is not None], visible)
        for slot, bar in enumerate(result['candles']):
            if slot not in truth:
                self.assertIsNone(bar)
                continue
            actual = [bar['x'] * image.width,
                      *[bar['pixel'][key] * image.height for key in ('high_y', 'low_y', 'open_y', 'close_y')]]
            np.testing.assert_allclose(actual, truth[slot], atol=1e-8)

    def test_global_phase_does_not_compress_130_slots_to_122(self):
        # This drawn truth used to return 122 slots with only 43 bodies.
        holes = ((30, 43), (75, 88))
        visible = [i for i in range(130) if i % 3 != 2
                   and not any(first <= i < last for first, last in holes)]
        self.assertEqual(len(visible), 69)
        image = Image.new('RGB', (910, 220), '#181818')
        draw = ImageDraw.Draw(image)
        truth = {}
        for slot in visible:
            x, y = round(20 + 6.6 * slot), slot % 13
            draw.line((x, 40 + y, x, 145 + y), fill='#00c188')
            draw.rectangle((x - 1, 65 + y, x + 1, 115 + y), fill='#00c188')
            truth[slot] = (x, 40 + y, 145 + y, 65 + y, 115 + y)
        result = extract_candles(png(image), allow_partial=True)
        self.assertNotIn('error', result)
        self.assertEqual(len(result['candles']), 130)
        self.assertEqual([i for i, bar in enumerate(result['candles']) if bar is not None], visible)
        for slot, bar in enumerate(result['candles']):
            if slot not in truth:
                self.assertIsNone(bar)
                continue
            actual = [bar['x'] * image.width,
                      *[bar['pixel'][key] * image.height for key in ('high_y', 'low_y', 'open_y', 'close_y')]]
            np.testing.assert_allclose(actual, truth[slot], atol=1e-8)

    def test_global_phase_rejects_ambiguous_gap_and_irregular_body_positions(self):
        ambiguous = [round(origin + 6.6 * i) for origin in (20, 600) for i in range(8)]
        cases = [('ambiguous', ambiguous)]
        for seed in range(30):
            rng = np.random.default_rng(seed)
            cases.append((seed, (20 + np.cumsum(rng.integers(5, 18, 45))).tolist()))
        for label, xs in cases:
            with self.subTest(case=label):
                image = Image.new('RGB', (max(720, max(xs) + 35), 220), '#181818')
                draw = ImageDraw.Draw(image)
                for i, x in enumerate(xs):
                    y = i % 13
                    draw.line((x, 40 + y, x, 145 + y), fill='#00c188')
                    draw.rectangle((x - 1, 65 + y, x + 1, 115 + y), fill='#00c188')
                result = extract_candles(png(image), allow_partial=True)
                self.assertIn('error', result)
                self.assertEqual(result['candles'], [])

    def test_grid_phase_uses_connected_real_caps_but_cannot_cross_background(self):
        image = Image.new('RGB', (32, 28), '#181818')
        ImageDraw.Draw(image).rectangle((12, 8, 18, 16), outline='#ff3d3b')
        palette = {'up': '#ff3d3b', 'down': '#00c188'}
        # The measured bbox retained only the right wall. The actual caps
        # still connect to slot x=13, left of that clipped bbox.
        row = (18, 16, 19, 4, 20, 8, 16, True)
        def supports(pixels, x):
            rgb = np.asarray(pixels)
            masks = engine._colour_masks(rgb, palette)
            soft = engine._colour_masks(rgb, palette, antialias=True)
            return engine._row_supports_grid_center(row, x, 1.5, masks, soft, 0)
        self.assertTrue(supports(image, 13))
        for edge in (8, 16):
            broken = image.copy()
            ImageDraw.Draw(broken).point((15, edge), fill='#181818')
            with self.subTest(broken_cap=edge):
                self.assertFalse(supports(broken, 13))
        for x in (-1, image.width + 1):
            with self.subTest(outside_x=x):
                self.assertFalse(supports(image, x))

    def test_partial_endpoint_boundary_keeps_visible_cap_despite_one_painted_corner(self):
        palette = {'up': '#ff3d3b', 'down': '#00c188'}
        for painted_width, expected in ((0, True), (1, True), (5, True), (6, False)):
            image = Image.new('RGB', (64, 64), '#191919')
            draw = ImageDraw.Draw(image)
            draw.line((30, 10, 30, 50), fill='#00c188')
            draw.rectangle((26, 20, 35, 40), fill='#00c188')
            if painted_width:
                draw.rectangle((26, 15, 25 + painted_width, 19), fill='white')
            pixels = np.asarray(image)
            masks = engine._colour_masks(pixels, palette)
            soft = engine._colour_masks(pixels, palette, antialias=True)
            row = (30, 26, 36, 10, 50, 20, 40, False)
            with self.subTest(painted_width=painted_width):
                self.assertEqual(engine._partial_endpoints_supported(
                    row, pixels, masks, soft, 0, np.array([25., 25., 25.])), expected)
                # Endpoint corroboration must not bypass the independent
                # foreign-paint/occlusion gate elsewhere in the extractor.
                if painted_width:
                    self.assertFalse(engine._partial_bar_supported(
                        row, pixels, masks, soft, 0, np.array([25., 25., 25.])))

    def test_long_central_doji_wick_does_not_supply_invented_body_prices(self):
        image = Image.new('RGB', (200, 300), '#191919'); draw = ImageDraw.Draw(image)
        draw.line((100, 30, 100, 260), fill='#ff3d3b', width=2)
        draw.line((94, 120, 107, 120), fill='#ff3d3b')
        for x in (94, 107):
            draw.line((x, 121, x, 150), fill='#ff3d3b')
        draw.line((94, 150, 107, 150), fill='#ff3d3b')
        for y in (122, 123):
            draw.line((90, y, 110, y), fill='#de60e2')
        rgb = np.asarray(image); masks = engine._colour_masks(rgb)
        doji = (100.5, 94, 108, 30, 260, 120, 120, True)
        # Parallel walls can make this ambiguous, but a real central wick
        # must never authorize invented open/close body endpoints.
        for proof in (False, True):
            self.assertIsNone(engine._recover_hollow_body(
                doji, rgb, masks, 0, np.array([25., 25., 25.]), proof_only=proof))

    def test_uniform_bodies_keep_consecutive_real_off_center_wicks(self):
        image = Image.new('RGB', (430, 230), '#181818')
        draw = ImageDraw.Draw(image)
        truth = []
        for i in range(20):
            body_x = 30 + i * 18
            wick_x = body_x + {5: -3, 6: 3, 14: -3, 15: -3}.get(i, 0)
            draw.line((wick_x, 50 + i, wick_x, 150 + i), fill='#00c188')
            draw.rectangle((body_x - 5, 80 + i, body_x + 5, 120 + i), fill='#00c188')
            truth.append((wick_x, 50 + i, 150 + i, 80 + i, 120 + i))
        data = io.BytesIO()
        image.save(data, 'PNG')
        for partial in (False, True):
            result = extract_candles(data.getvalue(), allow_partial=partial)
            self.assertNotIn('error', result)
            self.assertEqual(len(result['candles']), len(truth))
            for bar, expected in zip(result['candles'], truth):
                actual = [bar['x'] * image.width,
                          *[bar['pixel'][key] * image.height for key in ('high_y', 'low_y', 'open_y', 'close_y')]]
                np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_partial_grid_uses_observed_spacing_and_never_compresses_empty_slots(self):
        # Eight one-slot and eight two-slot gaps have the false median 21,
        # while every drawn bar lies on the independently specified 14px grid.
        for last in (24, 25):
            slots = [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 21, 22, last]
            image = Image.new('RGB', (430, 240), '#181818')
            draw = ImageDraw.Draw(image)
            truth = {}
            for slot in slots:
                x, high, low, opening, close = 30 + 14 * slot, 60 + slot, 150 + slot, 85 + slot, 125 + slot
                draw.line((x, high, x, low), fill='#00c188')
                draw.rectangle((x - 3, opening, x + 3, close), fill='#00c188')
                truth[slot] = (x, high, low, opening, close)
            data = io.BytesIO()
            image.save(data, 'PNG')
            with self.subTest(last_slot=last):
                self.assertIn('error', extract_candles(data.getvalue()))
                result = extract_candles(data.getvalue(), allow_partial=True)
                self.assertNotIn('error', result)
                self.assertEqual(len(result['candles']), last + 1)
                self.assertEqual([i for i, bar in enumerate(result['candles']) if bar is not None], slots)
                for slot, bar in enumerate(result['candles']):
                    if slot not in truth:
                        self.assertIsNone(bar)
                        continue
                    actual = [bar['x'] * image.width,
                              *[bar['pixel'][key] * image.height for key in ('high_y', 'low_y', 'open_y', 'close_y')]]
                    np.testing.assert_allclose(actual, truth[slot], atol=1e-8)

    def test_weak_wick_tip_cannot_cross_background_to_another_stroke(self):
        pixels = np.full((60, 21, 3), 25, dtype=np.uint8)
        strict = np.zeros((60, 21), dtype=bool); strict[20:31, 10] = True
        soft = strict.copy(); soft[33, 10] = True
        pixels[20:31, 10] = (0, 191, 118); pixels[33, 10] = (214, 238, 225)
        self.assertEqual(_wick_span(pixels, strict, soft, 10, 8, 20, 30), (20, 30))
        pixels[31:33, 10] = (255, 255, 255)
        self.assertEqual(_wick_span(pixels, strict, soft, 10, 8, 20, 30), (20, 33))

    def test_hollow_candles_moving_averages_and_volume(self):
        image, expected = chart()
        result = extract_candles(png(image))
        self.assertNotIn('error', result)
        self.assertEqual(len(result['candles']), len(expected))
        for candle, (x, high, low, op, close) in zip(result['candles'], expected):
            self.assertAlmostEqual(candle['x'] * image.width, x, delta=1)
            for key, y in [('high_y', high), ('low_y', low), ('open_y', op), ('close_y', close)]:
                self.assertAlmostEqual(candle['pixel'][key] * image.height, y, delta=1)
        cropped = extract_candles(png(image), crop=[0, .07, 1, .8], up_color='green')
        self.assertNotIn('error', cropped)
        self.assertEqual(len(cropped['candles']), len(expected))
        for original, flipped in zip(result['candles'], cropped['candles']):
            self.assertEqual(original['pixel']['open_y'], flipped['pixel']['close_y'])
            self.assertEqual(original['pixel']['close_y'], flipped['pixel']['open_y'])

    def test_neighbouring_same_colour_bars_and_half_hidden_body(self):
        image = Image.new('RGB', (430, 270), '#191919')
        draw = ImageDraw.Draw(image)
        expected = []
        for i in range(24):
            x, top = 24 + i * 16, 85 + abs(i - 5) * 4
            bottom = top + (4 if i == 15 else 20)
            high, low = top - 10, bottom + 12
            color = '#ff3d3b' if i % 3 == 0 else '#43bc7c'
            draw.line((x, high, x, low), fill=color, width=2)
            draw.rectangle((x - 4, top, x + 5, bottom), outline=color,
                           fill=None if i % 3 == 0 else color)
            if i == 15:
                # A trend-line crossing leaves two right-side body segments,
                # one left pixel, and the real centre wick. No made-up bar.
                draw.rectangle((x - 4, top, x + 5, bottom), fill='#191919')
                draw.line((x, high, x, low), fill=color, width=2)
                draw.line((x + 2, top, x + 5, top), fill=color)
                draw.line((x, bottom, x + 5, bottom), fill=color)
                draw.point((x - 4, top + 2), fill=color)
            expected.append((x + .5, high, low, bottom if i % 3 == 0 else top,
                             top if i % 3 == 0 else bottom))
        # Matching antialiased MA pixels previously made a giant wick and
        # joined the two green bars at x=88 and x=104 into a rejected wide box.
        draw.point((24 + 2 * 16 + 4, 24), fill=(47, 176, 120))
        draw.line((96, 28, 97, 28), fill=(56, 182, 112))
        result = extract_candles(png(image))
        self.assertNotIn('error', result)
        self.assertEqual(len(result['candles']), 24)
        for candle, (x, high, low, op, close) in zip(result['candles'], expected):
            self.assertAlmostEqual(candle['x'] * image.width, x, delta=1)
            for key, y in [('high_y', high), ('low_y', low), ('open_y', op), ('close_y', close)]:
                self.assertAlmostEqual(candle['pixel'][key] * image.height, y, delta=1)

    def test_keeps_a_gapped_last_candle(self):
        image = Image.new('RGB', (500, 300), '#191919')
        draw = ImageDraw.Draw(image)
        for i in range(18):
            x, top = 25 + i * 24, 25 if i == 17 else 150 + i % 3 * 4
            draw.line((x, top - 10, x, top + 50), fill='#43bc7c', width=2)
            draw.rectangle((x - 5, top, x + 5, top + 30), fill='#43bc7c')
        result = extract_candles(png(image))
        self.assertNotIn('error', result)
        self.assertEqual(len(result['candles']), 18)
        self.assertAlmostEqual(result['candles'][-1]['pixel']['high_y'] * 300, 15)

    def test_touching_same_colour_bodies_keep_separate_wicks(self):
        for colour, hollow in [('#43bc7c', False), ('#ff3d3b', True)]:
            with self.subTest(colour=colour, hollow=hollow):
                image = Image.new('RGB', (400, 250), '#191919')
                draw = ImageDraw.Draw(image)
                for i in range(24):
                    x = 25 + i * 14 - (2 if i >= 9 else 0)
                    if i == 8:
                        draw.line((x, 110, x, 165), fill=colour, width=2)
                        draw.rectangle((x - 4, 130, x + 7, 131), fill=colour)
                    elif i == 9:
                        draw.line((x, 118, x, 169), fill=colour, width=2)
                        draw.rectangle((x - 4, 130, x + 5, 135), outline=colour,
                                       fill=None if hollow else colour)
                    else:
                        color = '#ff3d3b' if i % 2 else '#43bc7c'
                        top = 100 + i % 5 * 5
                        draw.line((x, top - 12, x, top + 42), fill=color, width=2)
                        draw.rectangle((x - 4, top, x + 5, top + 28), outline=color,
                                       fill=None if i % 2 else color)
                result = extract_candles(png(image))
                self.assertNotIn('error', result)
                self.assertEqual(len(result['candles']), 24)
                for i, x, high, low, top, bottom in [(8, 137.5, 110, 165, 130, 131),
                                                    (9, 149.5, 118, 169, 130, 135)]:
                    candle = result['candles'][i]
                    self.assertAlmostEqual(candle['x'] * image.width, x)
                    op, close = (bottom, top) if hollow else (top, bottom)
                    for key, wanted in [('high_y', high), ('low_y', low), ('open_y', op), ('close_y', close)]:
                        self.assertAlmostEqual(candle['pixel'][key] * image.height, wanted)

    def test_detached_ma_colour_fragments_do_not_erase_candles(self):
        image = Image.new('RGB', (500, 320), '#191919')
        draw = ImageDraw.Draw(image)
        expected = []
        for i in range(18):
            x, top = 25 + i * 24, 45 + i * 10
            draw.line((x, top - 10, x, top + 40), fill='#43bc7c', width=2)
            draw.rectangle((x - 6, top, x + 6, top + 25), fill='#43bc7c')
            expected.append((x, top - 10, top + 40, top, top + 25))
        # A few blended MA pixels share a true candle's columns, far below
        # its wick but inside the full chart's price range. They are not a
        # detached price candle and must not enlarge or erase the real bar.
        for i, length in [(2, 3), (4, 4), (6, 5)]:
            x = expected[i][0] - 6
            draw.line((x, 242, x + length - 1, 242), fill='#43bc7c')
        result = extract_candles(png(image))
        self.assertNotIn('error', result)
        self.assertEqual(len(result['candles']), len(expected))
        for candle, (x, high, low, op, close) in zip(result['candles'], expected):
            self.assertAlmostEqual(candle['x'] * image.width, x, delta=1)
            for key, y in [('high_y', high), ('low_y', low), ('open_y', op), ('close_y', close)]:
                self.assertAlmostEqual(candle['pixel'][key] * image.height, y, delta=1)

    def test_rejects_lines_and_missing_internal_candle(self):
        image = Image.new('RGB', (720, 430), '#191919')
        draw = ImageDraw.Draw(image)
        for y in range(50, 300, 20):
            draw.line((0, y, 700, y + 40), fill='#ff3d3b', width=2)
        self.assertIn('error', extract_candles(png(image)))
        image, _ = chart()
        draw = ImageDraw.Draw(image)
        draw.rectangle((24 + 12 * 26 - 8, 35, 24 + 12 * 26 + 8, 330), fill='#191919')
        result = extract_candles(png(image))
        self.assertIn('error', result)
        self.assertEqual(result['candles'], [])

    def test_measures_occluded_and_neutral_doji_only_with_cross_evidence(self):
        for background, neutral, average in [('#191919', '#ffffff', '#fafafa'),
                                              ('#ffffff', '#000000', '#050505')]:
            with self.subTest(background=background):
                image = Image.new('RGB', (500, 300), background)
                draw = ImageDraw.Draw(image)
                for i in range(18):
                    x, top = 25 + i * 24, 120 + i % 3 * 10
                    if i == 4:
                        # Only one side of the short red body survives the MA crossing.
                        draw.line((x, 85, x, 205), fill='#ff3d3b', width=2)
                        draw.line((x + 1, 111, x + 4, 111), fill='#ff3d3b')
                    elif i == 9:
                        draw.line((x, 75, x, 195), fill=neutral, width=2)
                        draw.rectangle((x - 5, 130, x + 6, 131), fill=neutral)
                    elif i == 12:
                        draw.line((x, 75, x, 195), fill='#43bc7c', width=2)
                        draw.rectangle((x - 5, 128, x + 2, 132), fill='#e943dd')
                        draw.line((x + 3, 130, x + 6, 130), fill='#43bc7c')
                    else:
                        color = '#ff3d3b' if i % 2 == 0 else '#43bc7c'
                        draw.line((x, 60 if i == 0 else top - 12, x, top + 42), fill=color, width=2)
                        draw.rectangle((x - 5, top, x + 5, top + 28), outline=color,
                                       fill=None if i % 2 == 0 else color)
                draw.line((10, 200, 470, 30), fill=average, width=2)
                result = extract_candles(png(image))
                self.assertNotIn('error', result)
                self.assertEqual(len(result['candles']), 18)
                for i, high, low, body in [(4, 85, 205, 111), (9, 75, 195, 130.5), (12, 75, 195, 130)]:
                    candle = result['candles'][i]
                    self.assertEqual(candle['open'], candle['close'])
                    self.assertAlmostEqual(candle['x'] * image.width, 25.5 + i * 24)
                    for key, wanted in [('high_y', high), ('low_y', low), ('open_y', body), ('close_y', body)]:
                        self.assertAlmostEqual(candle['pixel'][key] * image.height, wanted)
                # An off-panel title cross cannot replace a missing price body.
                missing = image.copy()
                missing_draw = ImageDraw.Draw(missing)
                x = 25 + 12 * 24
                missing_draw.line((x + 3, 130, x + 6, 130), fill=background)
                missing_draw.line((x, 15, x, 45), fill=neutral, width=2)
                missing_draw.line((x - 5, 25, x + 6, 25), fill=neutral, width=2)
                self.assertIn('error', extract_candles(png(missing)))
                # Neutral bodies require a cross, not an L or a bare vertical line.
                x = 25 + 9 * 24
                draw.rectangle((x - 6, 129, x - 1, 132), fill=background)
                self.assertIn('error', extract_candles(png(image)))
                draw.rectangle((x - 6, 129, x + 7, 132), fill=background)
                draw.line((x, 129, x, 132), fill=neutral, width=2)
                missing_body = extract_candles(png(image))
                self.assertIn('error', missing_body)
                self.assertEqual(missing_body['candles'], [])

    def test_observed_two_column_axis_is_not_replaced_by_its_one_column_subset(self):
        palette = {'up': '#fa3030', 'down': '#00bd80'}
        for side in ('left', 'right'):
            for antialias in (False, True):
                rgb = np.full((130, 430, 3), 25, np.uint8)
                for i in range(20):
                    x, top = 15 + i*20, 60 + i%3
                    bottom, colour = top + i%3, (250, 48, 48) if i%2 == 0 else (0, 189, 128)
                    left = x-1 if side == 'left' else x
                    if antialias:
                        rgb[top-3:bottom+4, left:left+3] = np.rint(25*.7 + np.asarray(colour)*.3).astype(np.uint8)
                    for y in range(20, 111):
                        rgb[y, x:x+2] = (colour[0], colour[1]+y%2, colour[2])
                    rgb[top:bottom+1, left:left+3] = colour
                raw = io.BytesIO(); Image.fromarray(rgb).save(raw, 'PNG')
                for mode in ('strict', 'partial', 'body'):
                    with self.subTest(side=side, antialias=antialias, mode=mode):
                        result = engine.extract_candles(raw.getvalue(), candle_colors=palette,
                            allow_partial=mode != 'strict', body_only=mode == 'body')
                        self.assertTrue(result.get('pixel_verified'), result.get('error'))
                        self.assertEqual(len(result['candles']), 20)
                        self.assertGreaterEqual(sum(c is not None for c in result['candles']), 8)
                        if mode != 'body':
                            self.assertTrue(all(result['candles']))
                        for i, candle in enumerate(result['candles']):
                            if candle is None:
                                continue
                            top, bottom = 60+i%3, 60+2*(i%3)
                            op, close = (bottom, top) if i%2 == 0 else (top, bottom)
                            self.assertAlmostEqual(candle['x']*430, 15.5+i*20)
                            for field, y in (('open', op), ('close', close), ('high', 20), ('low', 110)):
                                if mode == 'body' and field in ('high', 'low'):
                                    self.assertIsNone(candle[field])
                                    self.assertIsNone(candle['pixel'][field+'_y'])
                                else:
                                    self.assertAlmostEqual(candle['pixel'][field+'_y']*130, y)


if __name__ == '__main__':
    unittest.main()
