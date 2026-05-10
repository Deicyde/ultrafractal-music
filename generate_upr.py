#!/usr/bin/env python3
"""
Generate an audio-reactive Mandelbrot zoom .upr file from an analyzed song.

Reads the analysis.npz cache produced by analyze.py, applies beat-driven
pulse animations to magnification + rotation on top of slow continuous
baseline motion, and writes a complete UF parameter file.

First iteration: just zoom pulses + rotation kicks on beats. Color
flashes, drops accents, etc. will be layered in subsequent iterations.
"""
import numpy as np
from pathlib import Path

# ====================================================================
# CONFIG
# ====================================================================

ANALYSIS = Path("~/Downloads/Melancauliflower.analysis.npz").expanduser()
OUTPUT = Path("~/Documents/Ultra Fractal 6/Parameters/audio-mandelbrot.upr").expanduser()

# --- Preview mode for fast iteration (small resolution, no AA) ---
PREVIEW_MODE  = True   # Set False for the final full-quality render

# --- Mandelbrot zoom target (verses) ---
# Seahorse Valley - spiraling double-spirals at every depth.
CENTER_START = (-0.5, 0.0)
CENTER_END   = (-0.7454288028475190162, 0.1130087687)
CENTER_PAN_COMPLETE_SEC = 5.0   # fast initial pan so we don't traverse cardioid interior

# Verses zoom from MAGN_START to MAGN_AT_SOLO_START over [0, SOLO_START_SEC].
# At solo start, control passes to SOLO_WAYPOINTS (camera pans through MB regions).
MAGN_START          = 1.0
MAGN_AT_SOLO_START  = 1.0e10    # 10 orders of magnitude in 86 seconds = ~0.116 OOM/sec
SOLO_START_SEC      = 86.0      # 1:26 - guitar solo starts
ROT_START           = 0.0       # degrees
ROT_END             = 360.0     # one full rotation across the song
MAXITER_START       = 500
MAXITER_END         = 25000

# --- Solo "flying" waypoints (1:26 onwards) ---
# Camera flies through famous Mandelbrot regions instead of zooming. Linear
# interpolation between waypoints in c-coordinate space for center, log-linear
# for magn. Stops zoom-pulses entirely (pulse_scale=0 for solo section).
# Format: (time_sec, center_re, center_im, magn)
SOLO_WAYPOINTS = [
    (86.0,  -0.7454288028, 0.1130087687, 1.0e10),   # solo start: deep zoom (carryover)
    (90.0,  -0.7454288028, 0.1130087687, 1.0e6),    # bridging zoom out
    (94.0,  -0.7454288028, 0.1130087687, 1.0e3),    # mid-altitude at seahorse
    (102.0, -1.25,          0.0,           50.0),   # pan to period-2 boundary
    (110.0, -1.7548776662,  0.0,           1.0e4),  # antenna mini-Mandelbrot
    (118.0, -0.10109636,    0.95628651,    300.0),  # Misiurewicz dendrite area
    (126.0, -0.122,         0.745,         500.0),  # 1/3 bulb area
    (134.0,  0.36,          0.10,          50.0),   # period-3 bulb to the right
    (144.0, -0.5,           0.0,           1.0),    # zoom all the way out to wide view
]

# --- Morph transform (true plane <-> sphere via custom .uxf) ---
# A custom 3d-morph transform (in morph.uxf alongside Standard.uxf) blends
# the plane and sphere mapping equations via a continuous parameter. We apply
# this transform to BOTH existing layers (color base + orbit traps) so that
# the entire rendered composite morphs together. The morph parameter animates
# 0 -> 1 -> 0 across the solo: flat -> sphere -> flat. The flying camera
# (SOLO_WAYPOINTS) drives fraccenter/fracmagn/fracangle of the transform, so
# the morphing surface displays whatever region the camera is currently
# flying through.
MORPH_FADE_IN_START   = 84.0      # slightly before solo
MORPH_PEAK_START      = 96.0      # full sphere from here...
MORPH_PEAK_END        = 128.0     # ...until here
MORPH_FADE_OUT_END    = 140.0     # back to flat by here
MORPH_ROT_END         = 360.0     # sphere spin during peak phase (one rev)
MORPH_TRANSZ          = 2.0       # distance of sphere from camera

# --- Audio-reactive pulse settings ---
PULSE_MAGN_FACTOR = 1.05     # zoom kick on each beat (5% boost above baseline)
PULSE_ROT_DELTA   = 3.0      # degrees of extra rotation kick on each beat
PULSE_PRE_SEC     = 0.05     # baseline keyframe placed this far before each beat
PULSE_POST_SEC    = 0.10     # baseline keyframe placed this far after each beat
BEAT_STRIDE       = 2        # take every Nth beat (1=all, 2=half-notes, 4=downbeats only)

# --- Spectrum-driven color animation ---
# The 8 color stops each get their index position animated by ONE of the 8
# frequency bands' cumulative energy. Result: color stops drift through the
# gradient at rates proportional to how loud their band has been so far.
# Bass-heavy songs -> low-band colors drift faster. Treble-heavy moments
# advance high-band colors. No beat-flash spikes, just smooth music-driven motion.
BAND_DRIFT_AMOUNT     = 40     # max drift per color stop. Must stay BELOW the inter-stop
                                # spacing (50) to prevent adjacent stops from crossing each
                                # other in the gradient - crossings cause visible "color swaps"
                                # where the gradient between two stops suddenly reverses. With
                                # drift in [0, 40] and spacing 50, stops stay in well-ordered
                                # slots: stop i is always between (i*50) and (i*50 + 40).
BAND_SAMPLE_INTERVAL  = 12.0   # seconds between band-energy keyframes. UF's gradient parser
                                # apparently can't handle line continuations on `index="..." color=N`
                                # lines (works fine for `magn=` which has no following attribute).
                                # Keeping each index= animation under ~300 chars so it fits on
                                # one physical line. Cumulative-energy curves are smooth so linear
                                # interpolation between 12 keyframes still gives smooth drift.

# --- Sections: per-segment overrides ---
# Each section applies a multiplicative scale to the beat pulse amounts.
# pulse_scale=0   -> intro/outro feel: no audio-reactive jitter, just slow zoom
# pulse_scale=1.0 -> normal verse intensity
# pulse_scale=2.0 -> emphasis (e.g. drop, solo, breakdown)
SECTIONS = [
    {"start": 0.0,   "end": 12.0,   "name": "intro",       "pulse_scale": 0.0},   # 0:00-0:12 calm
    {"start": 12.0,  "end": 86.0,   "name": "verses",      "pulse_scale": 1.0},   # 0:12-1:26 normal
    {"start": 86.0,  "end": 144.19, "name": "guitar_solo", "pulse_scale": 0.0},   # 1:26+ flying mode
]

# --- Output / framing ---
# Toggle PREVIEW_MODE at the top of the file for fast test renders.
WIDTH       = 480 if PREVIEW_MODE else 720
HEIGHT      = 854 if PREVIEW_MODE else 1280   # 9:16 mobile portrait
ANTIALIAS   = not PREVIEW_MODE
FRAMES_PER_SEC = 30
TICKS_PER_SEC  = 4800       # UF internal time unit
TITLE       = ("Audio Mandelbrot PREVIEW - Melancauliflower" if PREVIEW_MODE
                else "Audio Mandelbrot - Melancauliflower")

# --- Outside coloring (two-layer composite) ---
# Bottom layer: Smooth (Standard.ucl) - reliable rainbow color base
# Top layer:    OrbitTraps (Standard.ucl) - geometric pattern overlay
#
# Smooth alone is zoom-stable but can feel flat. OrbitTraps adds textured
# rings/shapes that give visual structure independent of depth, since the
# trap distance metric is bounded and well-behaved at any zoom.
FORMULA_BAILOUT       = 128.0   # standard for Smooth (high bailout would distort)

# Smooth (color base, bottom layer)
SMOOTH_DENSITY        = 2.0
SMOOTH_BAILOUT        = 128.0

# Orbit traps (top overlay)
TRAP_OPACITY          = 60       # 0-100, how strongly traps overlay the color base
TRAP_MERGEMODE        = "overlay"  # overlay/screen/multiply/softlight/hardlight
TRAP_SHAPE            = "ring"   # point/line/ring/cross/gauss/hyperbola/square...
TRAP_DIAMETER         = 2.0
TRAP_TRAPORDER        = 4.0
TRAP_TRAPFREQ         = 1.0
TRAP_TRAPCOLOR        = "distance"  # distance/iteration/etc.
TRAP_TRAPTYPE         = "closest"   # closest/farthest/both
TRAP_THRESHOLD        = 0.25
TRAP_DENSITY          = 1.0

# --- Gradient color stops (orig_index, color) ---
# Curated 8-color "moody psychedelic stoner" palette. Earthy darks (charcoal,
# indigo, plum), warm fires (wine, burnt orange, mustard), smoky brass and teal.
# Album-cover energy for an indie hip-hop weed track - dim, atmospheric, with
# psychedelic accents instead of pure rainbow.
#
# Stop ordering is paired with the 8 frequency bands (sub-bass to air) so:
#   - Bass kicks drive dark colors (charcoal, indigo, plum)
#   - Mids drive fire (wine, orange, mustard)
#   - Trebles drive cool lighter tones (brass, teal)
SMOOTH_GRADIENT_STOPS = [
    (0,   2104350),    # band 0 (sub-bass 40-80 Hz)    - charcoal RGB(30, 28, 32)
    (50,  6233645),    # band 1 (bass 80-200 Hz)       - deep indigo RGB(45, 30, 95)
    (100, 6890355),    # band 2 (low-mid 200-500)      - plum RGB(115, 35, 105)
    (150, 3612305),    # band 3 (mid 500-1200)         - wine red RGB(145, 30, 55)
    (200, 1985465),    # band 4 (upper-mid 1200-3000)  - burnt orange RGB(185, 75, 30)
    (250, 2331075),    # band 5 (presence 3000-6000)   - mustard ochre RGB(195, 145, 35)
    (300, 5277605),    # band 6 (brilliance 6-12k)     - smoky brass RGB(165, 135, 80)
    (350, 5267240),    # band 7 (air 12-20k)           - smoky teal RGB(40, 95, 80)
]

# Trap gradient: subdued amber + plum peaks against black (matches palette aesthetic)
TRAP_GRADIENT_STOPS = [
    (0,   0),          # black
    (100, 1331300),    # dim amber peak  RGB(100, 70, 20)
    (200, 0),          # black
    (300, 3938635),    # dim plum peak   RGB(75, 25, 60)
    (399, 0),          # black wrap
]


# ====================================================================
# HELPERS
# ====================================================================

def baseline_magn(t, duration):
    """Verses: exponential 1 -> MAGN_AT_SOLO_START over [0, SOLO_START_SEC].
    Solo: log-linear interp through SOLO_WAYPOINTS magn values."""
    if t < SOLO_START_SEC:
        return MAGN_START * (MAGN_AT_SOLO_START / MAGN_START) ** (t / SOLO_START_SEC)
    # Find bounding waypoints and log-interp
    for i in range(len(SOLO_WAYPOINTS) - 1):
        t_a, _, _, m_a = SOLO_WAYPOINTS[i]
        t_b, _, _, m_b = SOLO_WAYPOINTS[i + 1]
        if t_a <= t < t_b:
            f = (t - t_a) / (t_b - t_a)
            return m_a * (m_b / m_a) ** f
    return SOLO_WAYPOINTS[-1][3]


def baseline_rot(t, duration):
    return ROT_START + (ROT_END - ROT_START) * (t / duration)


def section_for_time(t, sections=SECTIONS):
    """Return the section dict that contains time t (seconds)."""
    for s in sections:
        if s["start"] <= t < s["end"]:
            return s
    return sections[-1]


def gen_band_drift_keyframes(band_energy, band_times, total_drift, sample_interval_sec):
    """One color stop's drift driven by ONE frequency band's cumulative energy.

    Computes integral of band_energy over time. Result is normalized so that
    over the full song, the cumulative drift reaches `total_drift` gradient
    indices. Sampled at `sample_interval_sec` for smooth interpolation.

    Returns list of (tick, drift_value) keyframes. Caller adds the original
    color-stop index to each value to get the animated index.
    """
    if len(band_times) < 2:
        return [(0, 0.0)]
    dt = float(band_times[1] - band_times[0])
    cum = np.cumsum(band_energy) * dt
    if cum[-1] > 1e-12:
        cum_norm = cum / cum[-1] * total_drift
    else:
        cum_norm = np.zeros_like(cum)
    duration = float(band_times[-1])
    sample_times = np.arange(0.0, duration + 1e-6, sample_interval_sec)
    sample_times = np.clip(sample_times, 0.0, duration)
    sample_values = np.interp(sample_times, band_times, cum_norm)
    # Round drift values to integers - UF's gradient index parser apparently
    # requires integer keyframe values (the working ColorCycledJulia example
    # uses integers throughout, and floats here cause parse failures even on
    # short single-physical-line index= entries).
    return [(int(t * TICKS_PER_SEC), int(round(v))) for t, v in zip(sample_times, sample_values)]


def baseline_maxiter(t, duration):
    return MAXITER_START + (MAXITER_END - MAXITER_START) * (t / duration)


def baseline_center(t, duration):
    cr = CENTER_START[0] + (CENTER_END[0] - CENTER_START[0]) * (t / duration)
    ci = CENTER_START[1] + (CENTER_END[1] - CENTER_START[1]) * (t / duration)
    return (cr, ci)


def gen_pulse_keyframes(beat_times, duration, baseline_fn, pulse_op_factory, pre, post):
    """
    Build a list of (tick, value) keyframes that follow `baseline_fn` everywhere
    except at each beat where the pulse from `pulse_op_factory(scale)` is applied.

    Each beat's pulse is scaled by its section's `pulse_scale`. Beats in
    sections with pulse_scale=0 are skipped entirely (no pulse keyframes
    generated for those beats - the baseline shows through).

    `pulse_op_factory` takes a scale value and returns a pulse_op:
       lambda baseline_value -> pulsed_value
    """
    kf = [(0, baseline_fn(0.0))]

    for T in beat_times:
        section = section_for_time(T)
        scale = section.get("pulse_scale", 1.0)
        if scale <= 1e-6:
            continue
        pulse_op = pulse_op_factory(scale)

        t_pre = max(T - pre, 0.0)
        t_post = min(T + post, duration)

        if t_pre > 1e-6:
            kf.append((int(t_pre * TICKS_PER_SEC), baseline_fn(t_pre)))
        kf.append((int(T * TICKS_PER_SEC), pulse_op(baseline_fn(T))))
        if t_post < duration - 1e-6:
            kf.append((int(t_post * TICKS_PER_SEC), baseline_fn(t_post)))

    kf.append((int(duration * TICKS_PER_SEC), baseline_fn(duration)))

    seen = {}
    for tick, val in kf:
        seen[tick] = val
    return sorted(seen.items())


def gen_linear_keyframes(duration, baseline_fn):
    """Two-keyframe linear interpolation from start to end."""
    return [(0, baseline_fn(0.0)),
            (int(duration * TICKS_PER_SEC), baseline_fn(duration))]


def gen_step_keyframes(beat_times, duration, baseline_fn, step_amount):
    """Each beat triggers a discrete persistent step-up. Plateaus between beats.

    Two keyframes per beat: 'pre' (10ms before, at previous plateau) and 'peak'
    (at beat, jumped to new plateau). Linear interpolation between consecutive
    beats' keyframes is flat (because pre-of-next-beat sits at peak-of-current-beat),
    giving sustained color shifts rather than pulses-and-decay.

    Use this for color flashes: each downbeat causes a visible, persistent
    half-cycle hue jump that stays until the next downbeat.
    """
    EPS_SEC = 0.01
    kf = [(0, baseline_fn(0.0))]
    cumulative = 0.0
    for T in beat_times:
        t_pre = max(T - EPS_SEC, 0.0)
        if t_pre > 1e-6:
            kf.append((int(t_pre * TICKS_PER_SEC), baseline_fn(t_pre) + cumulative))
        cumulative += step_amount
        kf.append((int(T * TICKS_PER_SEC), baseline_fn(T) + cumulative))
    kf.append((int(duration * TICKS_PER_SEC), baseline_fn(duration) + cumulative))

    # Dedupe by tick - keep latest value
    seen = {}
    for tick, val in kf:
        seen[tick] = val
    return sorted(seen.items())


def fmt_real(kf, max_chars=400):
    """Format keyframes as 'value1@#tick1SSvalue2@#tick2...' (real-valued).

    Uses 12-digit precision so values up to ~1e12 stay in standard decimal
    form. UF's parser chokes on lowercase scientific notation when it sits
    next to '@#' (it tries to parse 'e+10@#' as part of the number's exponent
    and fails).

    UF also has a per-line length limit (working .upr files typically stay
    under ~500 chars per line). Long animations are wrapped with backslash-
    newline continuations, which UF treats as transparent line joins.
    """
    parts = [f"{v:.12g}@#{t}" for t, v in kf]
    s = "SS".join(parts)
    if len(s) <= max_chars:
        return s
    chunks = []
    i = 0
    while i < len(s):
        end = i + max_chars
        if end >= len(s):
            chunks.append(s[i:])
            break
        # Prefer breaking at an SS boundary inside (i, end]
        cut = s.rfind("SS", i + max_chars // 2, end)
        if cut > i:
            chunks.append(s[i:cut + 2])
            i = cut + 2
        else:
            chunks.append(s[i:end])
            i = end
    return "\\\n".join(chunks)


def fmt_real_exp(kf):
    """For magnification with dense keyframes: emit values WITHOUT the E flag.

    UF's E flag is for sparse 2-keyframe exponential interpolation. With many
    densely-spaced keyframes that already trace the exponential curve, linear
    interp between them is a fine approximation of exponential. Adding E flags
    everywhere actually breaks UF's parser (the E followed by SS looks like
    incomplete scientific notation), so the entire magn animation silently
    fails to load and UF falls back to magn=1.
    """
    return fmt_real(kf)


def fmt_complex(duration, fn):
    """Format a 2-keyframe complex animation 'r1/i1@#0SSr2/i2@#tick_end'."""
    cr0, ci0 = fn(0.0)
    cr1, ci1 = fn(duration)
    end_tick = int(duration * TICKS_PER_SEC)
    return f"{cr0:.18g}/{ci0:.18g}@#0SS{cr1:.18g}/{ci1:.18g}@#{end_tick}"


def make_animated_gradient_block(stops_with_drift, comments, static_rotation=0):
    """Build a gradient block where each stop's index has its OWN animation.

    `stops_with_drift` is a list of (orig_idx, color, drift_kf) tuples.
    `drift_kf` is a list of (tick, drift_value) keyframes for that stop.
    The actual animated index is orig_idx + drift_value at each keyframe.

    If drift_kf is None or empty, the stop is rendered with a static index.
    """
    lines = [
        'gradient:',
        f'  comments="{comments}"',
        '  smooth=yes',
        f'  rotation={static_rotation}',
    ]
    for orig_idx, color, drift_kf in stops_with_drift:
        if drift_kf and len(drift_kf) >= 2:
            shifted = [(tick, orig_idx + val) for tick, val in drift_kf]
            lines.append(f'  index="{fmt_real(shifted)}" color={color}')
        else:
            lines.append(f'  index={orig_idx} color={color}')
    return '\n'.join(lines)


def fmt_center_with_waypoints(duration):
    """Center animation: pan to target, hold through verses, then fly through
    SOLO_WAYPOINTS during the guitar solo.

    Keyframe sequence:
      t=0:                     CENTER_START
      t=CENTER_PAN_COMPLETE_SEC: CENTER_END (target reached)
      t=SOLO_START_SEC-eps:    CENTER_END (hold during verses; first solo
                               waypoint at SOLO_START_SEC may differ slightly)
      t=waypoint_t:            (cr, ci) for each solo waypoint
    """
    parts = []
    parts.append(f"{CENTER_START[0]:.18g}/{CENTER_START[1]:.18g}@#0")
    parts.append(f"{CENTER_END[0]:.18g}/{CENTER_END[1]:.18g}@#{int(CENTER_PAN_COMPLETE_SEC * TICKS_PER_SEC)}")
    # Add a hold keyframe right before the solo so the verse view stays static
    pre_solo_tick = int((SOLO_START_SEC - 0.01) * TICKS_PER_SEC)
    parts.append(f"{CENTER_END[0]:.18g}/{CENTER_END[1]:.18g}@#{pre_solo_tick}")
    # Solo waypoints
    for wp_time, cr, ci, _ in SOLO_WAYPOINTS:
        tick = int(wp_time * TICKS_PER_SEC)
        if tick > pre_solo_tick:
            parts.append(f"{cr:.18g}/{ci:.18g}@#{tick}")
    return "SS".join(parts)


def add_waypoint_anchors_to_magn(magn_kf):
    """Add SOLO_WAYPOINTS magn values as anchor keyframes to the existing
    pulse-based keyframe list, deduplicating by tick."""
    kf = list(magn_kf)
    for wp_time, _, _, magn in SOLO_WAYPOINTS:
        kf.append((int(wp_time * TICKS_PER_SEC), magn))
    seen = {}
    for tick, val in kf:
        seen[tick] = val
    return sorted(seen.items())


# ====================================================================
# MAIN
# ====================================================================

def main():
    print(f"Loading analysis cache from {ANALYSIS}...")
    data = np.load(ANALYSIS)
    all_beats = data["beat_times"]
    duration = float(data["duration"])
    band_energies = data["band_energies"]
    band_times = data["band_times"]
    band_edges = data["band_edges_hz"]
    print(f"  Duration: {duration:.2f}s")
    print(f"  Beats:    {len(all_beats)} detected")
    beat_times = all_beats[::BEAT_STRIDE]
    print(f"    Zoom/rot pulses (every {BEAT_STRIDE} beats): {len(beat_times)}")
    print(f"  Bands: {band_energies.shape[0]} ({list(band_edges)} Hz edges)")
    print(f"  Sections:")
    for s in SECTIONS:
        beats_in_section = [b for b in beat_times
                            if s["start"] <= b < s["end"]]
        print(f"    {s['start']:6.1f}-{s['end']:6.1f}s '{s['name']}'  "
              f"pulse_scale={s['pulse_scale']}  ({len(beats_in_section)} beats)")

    # --- Generate keyframes ---
    # Pulse generators take a factory: factory(scale) -> pulse_op.
    # The scale is determined per-beat from its section's pulse_scale.
    magn_kf = gen_pulse_keyframes(
        beat_times, duration, lambda t: baseline_magn(t, duration),
        pulse_op_factory=lambda scale: (lambda v: v * (1.0 + (PULSE_MAGN_FACTOR - 1.0) * scale)),
        pre=PULSE_PRE_SEC, post=PULSE_POST_SEC)
    # Inject solo waypoint magn values as anchor keyframes (since pulse_scale=0
    # for solo means gen_pulse_keyframes doesn't emit solo keyframes from beats)
    magn_kf = add_waypoint_anchors_to_magn(magn_kf)

    rot_kf = gen_pulse_keyframes(
        beat_times, duration, lambda t: baseline_rot(t, duration),
        pulse_op_factory=lambda scale: (lambda v: v + PULSE_ROT_DELTA * scale),
        pre=PULSE_PRE_SEC, post=PULSE_POST_SEC)

    maxiter_kf = gen_linear_keyframes(
        duration, lambda t: baseline_maxiter(t, duration))

    # Morph parameter (0=plane, 1=sphere). 0 outside the solo, ramps 0->1 over
    # the fade-in segment, stays at 1 during peak, ramps back 1->0 over fade-out.
    morph_kf = [
        (0,                                            0.0),
        (int(MORPH_FADE_IN_START * TICKS_PER_SEC),     0.0),
        (int(MORPH_PEAK_START    * TICKS_PER_SEC),     1.0),
        (int(MORPH_PEAK_END      * TICKS_PER_SEC),     1.0),
        (int(MORPH_FADE_OUT_END  * TICKS_PER_SEC),     0.0),
        (int(duration            * TICKS_PER_SEC),     0.0),
    ]
    morph_roty_kf = [
        (0,                                            0.0),
        (int(MORPH_FADE_IN_START * TICKS_PER_SEC),     0.0),
        (int(MORPH_FADE_OUT_END  * TICKS_PER_SEC),     MORPH_ROT_END),
        (int(duration            * TICKS_PER_SEC),     MORPH_ROT_END),
    ]

    # Per-band drift keyframes - each color stop driven by ONE frequency band.
    # 8 bands paired 1-to-1 with the 8 SMOOTH_GRADIENT_STOPS in order.
    band_drift_kfs = [
        gen_band_drift_keyframes(band_energies[i], band_times,
                                 total_drift=BAND_DRIFT_AMOUNT,
                                 sample_interval_sec=BAND_SAMPLE_INTERVAL)
        for i in range(min(len(SMOOTH_GRADIENT_STOPS), band_energies.shape[0]))
    ]

    print(f"  Magn keyframes:        {len(magn_kf)}")
    print(f"  Rot  keyframes:        {len(rot_kf)}")
    print(f"  Maxiter keyframes:     {len(maxiter_kf)}")
    print(f"  Band drift keyframes:  {len(band_drift_kfs[0])} per stop x {len(band_drift_kfs)} stops")

    total_frames = int(duration * FRAMES_PER_SEC)
    end_tick = int(duration * TICKS_PER_SEC)

    # Common animated mapping + formula block (shared by both layers)
    center_str  = fmt_center_with_waypoints(duration)
    magn_str    = fmt_real_exp(magn_kf)
    rot_str     = fmt_real(rot_kf)
    maxiter_str = fmt_real(maxiter_kf)

    # Pre-compute strings for the morph keyframes
    morph_str      = fmt_real(morph_kf)
    morph_roty_str = fmt_real(morph_roty_kf)

    def mapping_and_formula():
        # The LAYER's mapping is now static (camera fixed at origin, magn=1).
        # The flying-camera animation (center/magn/angle) moves to the transform's
        # fraccenter/fracmagn/fracangle parameters. The morph parameter handles
        # the plane<->sphere transition.
        return f"""mapping:
  center=0/0 magn=1 angle=0 stretch=1 skew=0 transforms=1
transform:
  filename="morph.uxf" entry="3d-morph"
  p_morph="{morph_str}"
  p_rotx=0
  p_roty="{morph_roty_str}"
  p_rotz=0
  p_transx=0 p_transy=0 p_transz={MORPH_TRANSZ:g}
  p_fraccenter="{center_str}"
  p_fracmagn="{magn_str}"
  p_fracangle="{rot_str}"
formula:
  maxiter="{maxiter_str}" adjust=yes filename="Standard.ufm"
  entry="FastMandel" p_start=0/0 p_bailout={FORMULA_BAILOUT:g}"""

    # (Sphere layer removed - morph transform is now applied directly to the
    # existing color base + orbit traps layers via the 3d-morph custom transform.)

    # Build animated gradient blocks - each color stop has its own index drift
    # driven by its paired frequency band's cumulative energy.
    smooth_stops_with_drift = [
        (orig_idx, color, band_drift_kfs[i] if i < len(band_drift_kfs) else None)
        for i, (orig_idx, color) in enumerate(SMOOTH_GRADIENT_STOPS)
    ]
    smooth_gradient = make_animated_gradient_block(
        smooth_stops_with_drift,
        "Moody psychedelic palette: each of 8 color stops drifts independently, driven by cumulative energy in its paired frequency band (sub-bass thru air).")

    # Trap gradient: keep static (no per-band animation) for clean trap rings.
    trap_stops_with_drift = [(idx, c, None) for idx, c in TRAP_GRADIENT_STOPS]
    trap_gradient = make_animated_gradient_block(
        trap_stops_with_drift,
        "Static moody trap palette - dim amber and plum peaks against black.")

    # Layer 1 (top): Orbit Traps overlay. Interior stays transparent (solid black
    # via inside transfer=none), so the bottom layer's interior color shows through.
    orbit_trap_layer = f"""layer:
  method=multipass caption="Orbit Traps" opacity={TRAP_OPACITY} mergemode={TRAP_MERGEMODE}
{mapping_and_formula()}
inside:
  transfer=none
outside:
  density={TRAP_DENSITY:g} transfer=linear filename="Standard.ucl" entry="OrbitTraps"
  p_trapshape="{TRAP_SHAPE}" p_diameter={TRAP_DIAMETER:g} p_traporder={TRAP_TRAPORDER:g} p_trapfreq={TRAP_TRAPFREQ:g}
  p_trapcolor="{TRAP_TRAPCOLOR}" p_traptype="{TRAP_TRAPTYPE}" p_threshold={TRAP_THRESHOLD:g}
  p_trapcenter=0/0 p_aspect=1.0 p_angle=0 p_solidcolor=no
{trap_gradient}
opacity:
  smooth=no index=0 opacity=255"""

    # Layer 2 (bottom): Smooth color base. Inside coloring = Gradient/Cone gives
    # an angular pinwheel pattern centered on the origin - each interior pixel's
    # color depends on the angle of its c-coordinate. Different bulbs end up
    # different hues based on their angular position in the c-plane. Since the
    # gradient is band-drift-animated, interior colors drift with the music too.
    smooth_layer = f"""layer:
  method=multipass caption="Smooth color base" opacity=100
{mapping_and_formula()}
inside:
  density=1 transfer=linear filename="Standard.ucl" entry="Gradient"
  p_type="Cone"
outside:
  density={SMOOTH_DENSITY:g} transfer=log filename="Standard.ucl" entry="Smooth"
  p_power=2/0 p_bailout={SMOOTH_BAILOUT:g}
{smooth_gradient}
opacity:
  smooth=no index=0 opacity=255"""

    # --- Build .upr text ---
    aa = "yes" if ANTIALIAS else "no"
    section_summary = "\n".join(
        f";   {s['start']:6.1f}-{s['end']:6.1f}s '{s['name']}' pulse_scale={s['pulse_scale']}"
        for s in SECTIONS
    )
    upr = f"""; Audio-reactive Mandelbrot zoom - generated by generate_upr.py
; Source song: Melancauliflower.wav
; Coloring: each of 8 color stops drifts independently, driven by cumulative
;           energy of its paired frequency band (sub-bass thru air).
; Motion:   beat-driven zoom + rotation kicks, scaled per section:
{section_summary}


AudioMandelbrot {{
fractal:
  title="{TITLE}" width={WIDTH} height={HEIGHT} layers=2 frames={total_frames} antialiasing={aa}
  credits="Audio-synced spectrum-driven Mandelbrot zoom; Seahorse Valley c=(-0.7454288028, 0.1130087687); 'Melancauliflower' moody psychedelic palette; section-based dynamics + true plane->sphere morph during guitar solo via custom 3d-morph transform"
{orbit_trap_layer}
{smooth_layer}
}}
"""

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(upr)
    print(f"\nWrote {OUTPUT}")
    print(f"Animation: {duration:.1f}s @ {FRAMES_PER_SEC} fps = {total_frames} frames")
    print(f"Open in Ultra Fractal: refresh the browser, find AudioMandelbrot in audio-mandelbrot.upr")


if __name__ == "__main__":
    main()
