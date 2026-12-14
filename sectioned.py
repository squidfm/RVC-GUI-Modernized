"""Section-by-section conversion for learning from ratings.

The file is split into sections at pauses (gaps of 0.25 s or more between phrases); each section
is converted with its own settings (chosen by the learner for that passage type) and the
sections are spliced back with short cross-fades placed in the middle of the pauses, so the
voice itself is never cut. Pitch is planned once for the whole file first (auto pitch,
per-phrase octaves), so sections stay in key with each other.

Every conversion writes <output>.sections.json: the sections, their passage types and the
settings used. The rating window reads it, and your ratings go to the learner.
"""
import json
import os

import numpy as np

from learner import Learner, bucket_of, apply_settings, PARAMS

XFADE = 0.02         # seconds, cross-fade at section borders (inside the pause)
CONTEXT = 0.5        # seconds of real audio given to each side of a section as context
SECTION_PAD = 1      # seconds of reflect padding per section call (the pipeline default is up to 4)
MIN_SECTION = 1.0    # seconds; shorter phrases join a neighbour (if it has the same octave plan)
FPS = 100            # pitch frames per second at 16 kHz / hop 160


def raw_pitch(vc, audio16k):
    """Plain RMVPE pitch track of the input (100 fps) with the octave guard applied,
    used for planning sections, auto pitch and passage types."""
    from vc_infer_pipeline import get_rmvpe, fix_octave_errors
    f0 = get_rmvpe(vc.device, vc.is_half).infer_from_audio(np.asarray(audio16k, dtype=np.float32), thred=0.03)
    f0 = np.asarray(f0, dtype=np.float64)
    f0[(f0 < vc.f0_min) | (f0 > vc.f0_max)] = 0
    f0, _ = fix_octave_errors(f0, getattr(vc, "octave_fix", "down"))
    n = len(audio16k) // 160
    return f0[:n] if len(f0) >= n else np.pad(f0, (0, n - len(f0)))


def plan_shifts(vc, f0, manual_shift):
    """Base transpose and per-frame octave offsets, exactly like the whole-file pipeline does."""
    from vc_infer_pipeline import auto_transpose, plan_phrase_octaves
    base = manual_shift
    octs = np.zeros(len(f0), dtype=np.int64)
    if getattr(vc, "auto_pitch", False):
        base = manual_shift + auto_transpose(f0, vc.target_hz, vc.auto_step)
        if getattr(vc, "per_phrase", False):
            octs, _ = plan_phrase_octaves(f0, vc.target_hz, base, vc.range_oct)
    return base, octs


def plan_sections(f0, octs, min_len=MIN_SECTION):
    """Contiguous sections covering the whole file, borders in the middle of pauses.
    Returns a list of (start_frame, end_frame, octave_offset)."""
    from vc_infer_pipeline import split_phrases
    n = len(f0)
    phr = [[s, e, int(octs[s])] for s, e in split_phrases(f0, 25)]
    if not phr:
        return [(0, n, 0)]
    # join short phrases to a neighbour with the same octave plan (nearest pause first)
    merged = True
    while merged and len(phr) > 1:
        merged = False
        for i, (s, e, o) in enumerate(phr):
            if (e - s) / FPS >= min_len:
                continue
            gl = s - phr[i - 1][1] if i > 0 and phr[i - 1][2] == o else None
            gr = phr[i + 1][0] - e if i + 1 < len(phr) and phr[i + 1][2] == o else None
            if gl is None and gr is None:
                continue
            if gr is None or (gl is not None and gl <= gr):
                phr[i - 1][1] = e
            else:
                phr[i + 1][0] = s
            del phr[i]
            merged = True
            break
    bounds = [0] + [(phr[i][1] + phr[i + 1][0]) // 2 for i in range(len(phr) - 1)] + [n]
    return [(bounds[i], bounds[i + 1], phr[i][2]) for i in range(len(phr))]


def section_features(f0, audio16k, s, e, shift, harm=None):
    """Passage type inputs: median pitch the model has to produce, breathiness."""
    seg = f0[s:e]
    v = seg[seg > 0]
    med = float(2 ** np.median(np.log2(v))) * 2 ** (shift / 12.0) if len(v) else 0.0
    a = np.asarray(audio16k[s * 160:e * 160], dtype=np.float64)
    hop = 160
    nfr = len(a) // hop
    active = 0
    if nfr:
        fr = np.sqrt(np.mean(a[:nfr * hop].reshape(nfr, hop) ** 2, axis=1) + 1e-20)
        ref = np.percentile(fr, 95) + 1e-12
        active = int((fr > ref * 10 ** (-30 / 20)).sum())
    voiced_ratio = len(v) / max(active, 1)
    hnr = None
    if harm is not None:
        h = harm[s:e]
        h = h[(seg > 0)[:len(h)]] if len(h) == len(seg) else h
        h = h[h > -100]
        hnr = float(np.median(h)) if len(h) else None
    breathy = voiced_ratio < 0.5 or (hnr is not None and hnr < 7.0)
    return med, breathy, voiced_ratio, hnr


def harmonicity(audio16k):
    """Harmonics-to-noise ratio track at 100 fps (Praat), -200 where undefined."""
    try:
        import parselmouth
        snd = parselmouth.Sound(np.asarray(audio16k, dtype=np.float64), sampling_frequency=16000)
        h = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=75.0)
        vals = h.values[0]
        times = np.array([h.get_time_from_frame_number(i + 1) for i in range(h.n_frames)])
        n = len(audio16k) // 160
        return np.interp(np.arange(n) / FPS + 0.005, times, vals, left=-200, right=-200)
    except Exception:
        return None


class _ShortPads:
    """Temporarily use 1 s reflect padding for short section calls (restored afterwards)."""

    def __init__(self, vc, tgt_sr):
        self.vc, self.tgt_sr = vc, tgt_sr

    def __enter__(self):
        v = self.vc
        self.saved = (v.x_pad, v.t_pad, v.t_pad_tgt, v.t_pad2)
        v.x_pad = SECTION_PAD
        v.t_pad = v.sr * SECTION_PAD
        v.t_pad_tgt = self.tgt_sr * SECTION_PAD
        v.t_pad2 = v.t_pad * 2

    def __exit__(self, *a):
        v = self.vc
        v.x_pad, v.t_pad, v.t_pad_tgt, v.t_pad2 = self.saved


def convert_sectioned(bundle, hubert, audio16k, s, learner, mode, part="lead", channel=None, log=print):
    """Convert mono 16 kHz audio section by section.
    bundle: dict(net_g, vc, tgt_sr, if_f0, version, index, name)
    s:      dict(pitch, method, index_rate, crepe_hop) - the user's settings
    mode:   "best" or "explore" (learner choice) or "off" (user settings everywhere)
    Returns (audio at tgt_sr, list of section records with times in seconds)."""
    vc = bundle["vc"]
    tgt_sr = bundle["tgt_sr"]
    audio16k = np.asarray(audio16k, dtype=np.float32)
    n16 = len(audio16k)
    f0 = raw_pitch(vc, audio16k)
    base_shift, octs = plan_shifts(vc, f0, s["pitch"])
    secs = plan_sections(f0, octs)
    harm = harmonicity(audio16k)
    user = dict(index_rate=s["index_rate"], protect=vc.protect, formant=vc.formant_ratio,
                method=s["method"], rms_mix=vc.rms_mix_rate)
    saved = dict(auto_pitch=vc.auto_pitch, protect=vc.protect, formant_ratio=vc.formant_ratio,
                 rms_mix_rate=vc.rms_mix_rate)
    n_out = int(round(n16 * tgt_sr / 16000.0))
    out = np.zeros(n_out, dtype=np.float64)
    wsum = np.zeros(n_out, dtype=np.float64)
    records = []
    ctx = int(CONTEXT * 16000)
    xf = XFADE
    log("  %d sections (%s settings)" % (len(secs), {"best": "best known", "explore": "exploring",
                                                     "off": "your"}.get(mode, mode)))
    try:
        vc.auto_pitch = False  # pitch is planned once for the whole file above
        for k, (fs, fe, octv) in enumerate(secs):
            shift = int(base_shift + 12 * octv)
            med, breathy, vratio, hnr = section_features(f0, audio16k, fs, fe, shift, harm)
            bucket = bucket_of(part, med if med else 300.0, breathy)
            choice = learner.choose(user, bucket, bundle["name"], mode) if mode in ("best", "explore") \
                else {p: (0.0 if PARAMS[p][0] == "delta" else user[p]) for p in PARAMS}
            st = apply_settings(choice, user)
            vc.protect, vc.formant_ratio, vc.rms_mix_rate = st["protect"], st["formant"], st["rms_mix"]
            a0 = max(0, fs * 160 - ctx)
            a1 = min(n16, fe * 160 + ctx)
            seg = audio16k[a0:a1]
            long_seg = len(seg) > vc.t_max
            if long_seg:
                y = vc.pipeline(hubert, bundle["net_g"], 0, seg, [0, 0, 0], shift, st["method"],
                                bundle["index"], st["index_rate"], bundle["if_f0"], bundle["version"],
                                s["crepe_hop"], None)
            else:
                with _ShortPads(vc, tgt_sr):
                    y = vc.pipeline(hubert, bundle["net_g"], 0, seg, [0, 0, 0], shift, st["method"],
                                    bundle["index"], st["index_rate"], bundle["if_f0"], bundle["version"],
                                    s["crepe_hop"], None)
            y = np.asarray(y, dtype=np.float64)
            # place the render on the output timeline
            o0 = int(round(a0 * tgt_sr / 16000.0))
            seg_len = int(round((a1 - a0) * tgt_sr / 16000.0))
            y = y[:seg_len] if len(y) >= seg_len else np.pad(y, (0, seg_len - len(y)))
            t = (o0 + np.arange(seg_len)) / float(tgt_sr)
            t_s, t_e = fs / FPS, fe / FPS
            w = np.ones(seg_len)
            if k > 0:
                w *= np.clip((t - (t_s - xf)) / (2 * xf), 0, 1)
            if k < len(secs) - 1:
                w *= np.clip(((t_e + xf) - t) / (2 * xf), 0, 1)
            end = min(n_out, o0 + seg_len)
            out[o0:end] += (y * w)[:end - o0]
            wsum[o0:end] += w[:end - o0]
            energy = float(np.sqrt(np.mean(np.square(audio16k[fs * 160:fe * 160], dtype=np.float64)) + 1e-20))
            records.append(dict(part=part, channel=channel, start=t_s, end=t_e, bucket=bucket,
                                choice={p: v for p, v in choice.items()}, settings=st, shift=shift,
                                median_hz=round(med, 1), breathy=bool(breathy),
                                voiced_ratio=round(vratio, 2), hnr=(round(hnr, 1) if hnr is not None else None),
                                energy=energy, model=bundle["name"]))
    finally:
        for k2, v2 in saved.items():
            setattr(vc, k2, v2)
    out = out / np.maximum(wsum, 1e-9)
    out[wsum < 1e-9] = 0.0
    peak = np.abs(out).max() if len(out) else 0
    if peak > 0.99:
        out *= 0.99 / peak
    return out.astype(np.float32), records


def rating_units(records):
    """Sections to rate on the output timeline: the lead's sections (or the first part's)."""
    if not records:
        return []
    parts = [r["part"] for r in records]
    main = "lead" if "lead" in parts else parts[0]
    seen = set()
    units = []
    for r in records:
        # one set of sections per part: a part converted left/right separately is rated on its left channel
        if r["part"] != main or r.get("channel") not in (None, 0):
            continue
        key = (round(r["start"], 3), round(r["end"], 3))
        if key in seen:
            continue  # left/right channel of the same part share sections
        seen.add(key)
        units.append(dict(start=r["start"], end=r["end"]))
    units.sort(key=lambda u: u["start"])
    return units


def write_sections_json(path, input_path, output_path, records, mode):
    data = dict(version=1, input=os.path.abspath(input_path), output=os.path.abspath(output_path),
                mode=mode, units=rating_units(records), parts=records, ratings={})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    return path


def sections_json_path(output_path):
    return os.path.splitext(output_path)[0] + ".sections.json"


def ratings_to_rows(data):
    """Turn the ratings in a sections file into learner rows: every rated time unit credits
    each converted section that overlaps it, weighted by overlap and by how loud that part is."""
    rows = []
    for ui, score in data.get("ratings", {}).items():
        u = data["units"][int(ui)]
        over = []
        for r in data["parts"]:
            ov = min(u["end"], r["end"]) - max(u["start"], r["start"])
            if ov <= 0:
                continue
            frac = ov / max(r["end"] - r["start"], 1e-6)
            over.append((r, frac * r.get("energy", 1.0)))
        tot = sum(w for _, w in over)
        for r, w in over:
            w = w / tot if tot > 0 else 0
            if w < 0.05:
                continue
            rows.append(dict(model=r.get("model", ""), part=r["part"], bucket=r["bucket"],
                             choice=r["choice"], score=float(score), weight=round(w, 3)))
    return rows
