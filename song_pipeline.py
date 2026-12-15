"""Song mode: convert a sung vocal stem that has reverb/echo, backing vocals/harmonies
and more than one singer.

  vocal stem
    -> lead / backing split            (karaoke Mel-RoFormer)
    -> reverb + echo removal per part  (dereverb-echo Mel-RoFormer)
    -> the original reverb/echo is measured as an impulse response (dry -> wet)
    -> each part converted with RVC (per stereo channel when the part is wide,
       so harmonies panned left/right are converted as separate voices)
    -> the measured reverb/echo is put back on the converted dry voice
    -> lead + backing remixed, plus every stem written out

Everything runs at 44.1 kHz stereo; RVC itself gets 16 kHz mono per part/channel.
"""
import os
import time

import numpy as np
from scipy import fft as sfft
from scipy.signal import fftconvolve

SR = 44100


# ---------------------------------------------------------------- audio io

def load_stereo(path, sr=SR):
    """Decode any audio file to float32 stereo (2, n) at `sr` with ffmpeg."""
    import ffmpeg
    out, _ = (
        ffmpeg.input(path, threads=0)
        .output("-", format="f32le", acodec="pcm_f32le", ac=2, ar=sr)
        .run(cmd=["ffmpeg", "-nostdin"], capture_stdout=True, capture_stderr=True)
    )
    a = np.frombuffer(out, np.float32).reshape(-1, 2).T
    return np.ascontiguousarray(a)


def resample(x, sr_in, sr_out):
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float32)
    import librosa
    return librosa.resample(np.asarray(x, dtype=np.float32), orig_sr=sr_in, target_sr=sr_out).astype(np.float32)


def fit_length(x, n):
    x = np.asarray(x, dtype=np.float32)
    if x.shape[-1] >= n:
        return x[..., :n]
    pad = [(0, 0)] * (x.ndim - 1) + [(0, n - x.shape[-1])]
    return np.pad(x, pad)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


# ---------------------------------------------------------------- reverb measuring / restoring

def estimate_reverb_ir(dry, wet_part, ir_seconds=3.0, sr=SR, reg=None):
    """Impulse response of the reverb/echo, per channel, from the dry vocal and the
    reverb/echo that was removed from it (wet_part = original - dry).
    Wiener deconvolution over the whole track: H = R D* / (|D|^2 + reg * mean|D|^2).
    Returns (2, ir_len) float32."""
    n = dry.shape[-1]
    if reg is None:
        # more audio = more reliable estimate = less regularisation needed (tested: 20 s / 60 s clips)
        secs = n / sr
        reg = 1e-2 if secs < 30 else (1e-3 if secs < 90 else 1e-4)
    L = int(ir_seconds * sr)
    N = sfft.next_fast_len(n + L)
    irs = []
    for c in range(dry.shape[0]):
        D = sfft.rfft(dry[c].astype(np.float64), N)
        R = sfft.rfft(wet_part[c].astype(np.float64), N)
        P = np.abs(D) ** 2
        H = R * np.conj(D) / (P + reg * P.mean() + 1e-20)
        ir = sfft.irfft(H, N)[:L]
        fade = int(0.1 * L)
        ir[-fade:] *= np.linspace(1, 0, fade)
        irs.append(ir.astype(np.float32))
    return np.stack(irs)


def apply_reverb(dry, ir):
    """dry: (2, n) or (n,) -> (2, n) reverb/echo part only (add it to the dry voice)."""
    d = np.asarray(dry, dtype=np.float32)
    if d.ndim == 1:
        d = np.stack([d, d])
    n = d.shape[-1]
    return np.stack([fftconvolve(d[c], ir[c])[:n] for c in range(ir.shape[0])]).astype(np.float32)


# ---------------------------------------------------------------- gating / stereo helpers

def activity_gain(x, sr=SR, floor_db=-45.0, win=0.02, attack=0.01, release=0.15):
    """0..1 gain following where the part actually has voice, so RVC's hiss/garbage in
    silent stretches (and on separation bleed) is muted. x: (2, n)."""
    m = np.abs(x).max(axis=0) if x.ndim == 2 else np.abs(x)
    hop = max(1, int(win * sr))
    nfr = int(np.ceil(len(m) / hop))
    mp = np.pad(m, (0, nfr * hop - len(m)))
    env = np.sqrt(np.mean(mp.reshape(nfr, hop) ** 2, axis=1) + 1e-20)
    ref = np.percentile(env, 95) + 1e-12
    db = 20 * np.log10(env / ref + 1e-12)
    g = np.clip((db - floor_db) / 6.0, 0, 1)  # soft knee over 6 dB
    out = np.empty_like(g)
    a = np.exp(-win / attack)
    r = np.exp(-win / release)
    prev = 0.0
    for i, v in enumerate(g):
        coef = a if v > prev else r
        prev = coef * prev + (1 - coef) * v
        out[i] = prev
    return np.interp(np.arange(len(m)), np.arange(nfr) * hop + hop / 2, out).astype(np.float32)


def pan_gains(x, sr=SR, win=0.05):
    """Per-channel gain envelopes (2, n) that put a mono signal back where the original
    part sat in the stereo field (follows panning that changes over time)."""
    hop = max(1, int(win * sr))
    n = x.shape[-1]
    nfr = int(np.ceil(n / hop))
    def env(sig):
        p = np.pad(sig, (0, nfr * hop - n))
        return np.sqrt(np.mean(p.reshape(nfr, hop) ** 2, axis=1) + 1e-12)
    mid = env(x.mean(axis=0))
    loud = mid > 1e-4
    out = []
    for c in range(2):
        g = np.ones(nfr)
        g[loud] = np.clip(env(x[c])[loud] / mid[loud], 0, 2)
        # keep the last known pan through quiet stretches
        idx = np.flatnonzero(loud)
        if len(idx):
            g = np.interp(np.arange(nfr), idx, g[idx])
        g = np.convolve(g, np.ones(5) / 5, mode="same")
        out.append(np.interp(np.arange(n), np.arange(nfr) * hop + hop / 2, g))
    return np.stack(out).astype(np.float32)


def is_wide(x, thresh=0.9):
    """True if the two channels differ enough (harmonies/doubles panned apart) to be
    converted separately."""
    if x.ndim != 2 or x.shape[0] != 2:
        return False
    l, r = x[0].astype(np.float64), x[1].astype(np.float64)
    if rms(l) < 1e-5 or rms(r) < 1e-5:
        return False
    c = np.dot(l, r) / (np.linalg.norm(l) * np.linalg.norm(r) + 1e-20)
    return c < thresh


# ---------------------------------------------------------------- RVC model bundles

def load_rvc_bundle(pth_path, config, index_path=""):
    """Load an RVC voice model (for a second singer / backing voice)."""
    import torch
    from infer_pack.models import SynthesizerTrnMs256NSFsid, SynthesizerTrnMs256NSFsid_nono
    from infer_pack.modelsv2 import SynthesizerTrnMs768NSFsid, SynthesizerTrnMs768NSFsid_nono
    from vc_infer_pipeline import VC
    cpt = torch.load(pth_path, map_location="cpu")
    tgt_sr = cpt["config"][-1]
    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
    if_f0 = cpt.get("f0", 1)
    version = cpt.get("version", "v1")
    if version == "v1":
        net_g = (SynthesizerTrnMs256NSFsid(*cpt["config"], is_half=config.is_half) if if_f0 == 1
                 else SynthesizerTrnMs256NSFsid_nono(*cpt["config"]))
    else:
        net_g = (SynthesizerTrnMs768NSFsid(*cpt["config"], is_half=config.is_half) if if_f0 == 1
                 else SynthesizerTrnMs768NSFsid_nono(*cpt["config"]))
    del net_g.enc_q
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval().to(config.device)
    net_g = net_g.half() if config.is_half else net_g.float()
    if not index_path:
        d = os.path.dirname(pth_path)
        idx = [f for f in os.listdir(d) if f.endswith(".index") and not f.startswith("trained")]
        stem = os.path.splitext(os.path.basename(pth_path))[0].lower()
        match = [f for f in idx if stem in f.lower()]
        if len(idx) == 1:
            index_path = os.path.join(d, idx[0])
        elif len(match) == 1:
            index_path = os.path.join(d, match[0])
    return {"net_g": net_g, "vc": VC(tgt_sr, config), "tgt_sr": tgt_sr, "if_f0": if_f0,
            "version": version, "index": index_path, "name": os.path.basename(pth_path)}


VC_SETTINGS = ("f0_min", "f0_max", "octave_fix", "index_nprobe", "protect", "rms_mix_rate",
               "crepe_batch", "auto_pitch", "target_hz", "auto_step", "formant_ratio",
               "per_phrase", "range_oct", "silence_skip", "silence_min", "silence_db")


def copy_vc_settings(src_vc, dst_vc):
    for k in VC_SETTINGS:
        if hasattr(src_vc, k):
            setattr(dst_vc, k, getattr(src_vc, k))


def rvc_convert(bundle, hubert, audio16k, s, log=print):
    """Run one mono 16 kHz signal through RVC. s = dict(pitch, method, index_rate, crepe_hop)."""
    times = [0, 0, 0]
    vc = bundle["vc"]
    out = vc.pipeline(hubert, bundle["net_g"], 0, audio16k.astype(np.float32), times, s["pitch"],
                      s["method"], bundle["index"], s["index_rate"], bundle["if_f0"],
                      bundle["version"], s["crepe_hop"], None)
    if getattr(vc, "auto_pitch", False):
        log("    auto pitch for this part: %+d semitones%s" % (
            vc.last_auto_shift,
            (", %d phrase octave switch(es)" % vc.last_phrase_switches) if vc.last_phrase_switches else ""))
    return np.asarray(out, dtype=np.float32), bundle["tgt_sr"]


# ---------------------------------------------------------------- the pipeline

SEP_DEPS = ["einops==0.8.1", "rotary_embedding_torch==0.3.5"]


def ensure_sep_deps():
    """Install the two small packages the separation models need, without touching torch."""
    try:
        import einops  # noqa: F401
        import rotary_embedding_torch  # noqa: F401
        return
    except ImportError:
        pass
    import subprocess
    import sys
    print("Installing song-mode packages once: %s" % ", ".join(SEP_DEPS))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps"] + SEP_DEPS)
    import importlib
    importlib.invalidate_caches()


def convert_song(input_path, out_path, lead_bundle, hubert, settings, device,
                 backing_mode="convert", backing_bundle=None, dereverb=True,
                 restore_reverb=True, dereverb_backing=False, write_stems=True, log=print,
                 learn_mode="off", learner=None, full_song=False, split_backing=True,
                 backing_singers=1, singer_choices=None):
    """Convert a vocal stem in song mode.

    full_song     : the input is a whole song: split off the instrumental first (Gabox flowers v10),
                    convert the vocals, and mix the instrumental back in at the end
    split_backing : False = treat all vocals as one part (no lead/backing split) - used for full
                    songs with song mode off

    settings      : dict(pitch, method, index_rate, crepe_hop) for vc.pipeline
    backing_mode  : "convert" (same model or backing_bundle), "keep" (original backing), "remove"
    backing_singers: 1 = the backing is one part (one model); 2-4 = split the backing (never the
                     lead) into that many singers; 0 = detect how many. Singers are numbered from
                     the highest voice to the lowest.
    singer_choices: per backing singer (in that order): None = backing_bundle (or the lead's model),
                    "keep" = original voice, "remove" = leave out, or an RVC bundle
    dereverb_backing: off by default - tested: the dereverb model also strips harmony voices
                      (kept only ~88% of a completely dry two-voice harmony stem), so the backing
                      is converted with its reverb instead of losing parts of the harmonies
    Writes out_path (lead + backing mix, 44.1 kHz stereo) and, if write_stems,
    a "<name>_stems" folder next to it. Returns the mix (2, n)."""
    import soundfile as sf
    import torch
    ensure_sep_deps()
    import roformer_sep as rs

    t0 = time.time()
    stems = {}
    x = load_stereo(input_path)
    n = x.shape[-1]
    log("Song mode: %.1f s of audio" % (n / SR))

    def prog(label):
        last = [0]

        def p(i, total):
            pct = int(100 * i / total)
            if pct >= last[0] + 10 or i == total:
                last[0] = pct
                log("  %s: %d%%" % (label, pct))
        return p

    # 0) full song: take the instrumental off first
    instrumental = None
    if full_song:
        if not rs.is_installed("instrumental"):
            raise RuntimeError(
                "Converting full songs needs the vocal/instrumental separation model, which is not installed. "
                "Run download_models.bat (install_requirements.bat runs it too) and answer Y to "
                "'full-song splitting'.")
        log("Splitting the song into vocals and instrumental...")
        instrumental = rs.separate("instrumental", x, device, prog("vocals/instrumental split"))["instrumental"]
        x = x - instrumental
        stems["0_instrumental"], stems["0_vocals_original"] = instrumental, x

    # 1) lead / backing
    if split_backing:
        log("Splitting lead and backing vocals...")
        sep = rs.separate("karaoke", x, device, prog("lead/backing split"))
        lead, backing = sep["lead"], sep["backing"]
        stems["1_lead_original"], stems["1_backing_original"] = lead, backing
        has_backing = rms(backing) > 0.03 * rms(x) and backing_mode != "remove"
        if not has_backing and backing_mode != "remove":
            log("  (no backing vocals worth converting found)")
    else:
        lead, backing, has_backing = x, None, False

    # 1b) split the backing (never the lead) into its singers
    parts = {"lead": {"orig": lead}}
    singer_parts = {}
    if has_backing and backing_mode == "convert" and backing_singers != 1:
        import singer_sep
        log("Splitting the backing vocals into singers (%s)..." %
            ("detecting how many" if not backing_singers else "%d singers" % backing_singers))
        try:
            import singer_detect
            key = singer_detect.file_key(input_path)
        except Exception:
            key = None
        layers, info = singer_sep.split_singers(backing, backing_singers, device, SR, log, label_key=key)
        singer_sep.unload_models()
        notes = []
        for f in info["median_hz"]:
            try:
                import librosa
                notes.append(librosa.hz_to_note(f) if f > 0 else "-")
            except Exception:
                notes.append("%d Hz" % f)
        log("  %d backing singer%s, highest to lowest voice: %s" %
            (info["count"], "" if info["count"] == 1 else "s", ", ".join(notes)))
        choices = list(singer_choices or [])
        for i, layer in enumerate(layers):
            nm = "backing %d" % (i + 1)
            stems["1_%s_original" % nm.replace(" ", "_singer")] = layer
            ch = choices[i] if i < len(choices) else None
            if ch == "remove":
                log("  %s: removed" % nm)
                continue
            if rms(layer) < 0.02 * rms(backing):
                ch = "keep"  # hardly anything there - not worth a conversion
            parts[nm] = {"orig": layer}
            singer_parts[nm] = ch
    elif has_backing:
        parts["backing"] = {"orig": backing}

    # 2) reverb / echo removal
    for name, p in parts.items():
        if dereverb and (name == "lead" or (dereverb_backing and backing_mode == "convert"
                                            and singer_parts.get(name) != "keep")):
            log("Removing reverb/echo from %s..." % name)
            dry = rs.separate("dereverb", p["orig"], device, prog("%s reverb removal" % name))["dry"]
            p["dry"] = dry
            p["wet_part"] = p["orig"] - dry
            stems["2_%s_dry" % name.replace(" ", "_singer")] = dry
            stems["2_%s_reverb_echo" % name.replace(" ", "_singer")] = p["wet_part"]
            if restore_reverb:
                p["ir"] = estimate_reverb_ir(dry, p["wet_part"])
        else:
            p["dry"] = p["orig"]
    rs.unload_sep_models()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3) convert each part (per channel when wide)
    out_parts = {}
    section_records = []
    for name, p in parts.items():
        if (name == "backing" and backing_mode == "keep") or singer_parts.get(name) == "keep":
            out_parts[name] = p["orig"]
            continue
        if isinstance(singer_parts.get(name), dict):
            bundle = singer_parts[name]
        elif name != "lead" and backing_bundle is not None:
            bundle = backing_bundle
        else:
            bundle = lead_bundle
        if bundle is not lead_bundle:
            copy_vc_settings(lead_bundle["vc"], bundle["vc"])
        src = p["dry"]
        if is_wide(src):
            log("Converting %s (left and right separately - wide/harmonies) with %s..." % (name, bundle["name"]))
            chans = [src[0], src[1]]
        else:
            log("Converting %s with %s..." % (name, bundle["name"]))
            chans = [src.mean(axis=0)]
        conv = []
        for ci, ch in enumerate(chans):
            if len(chans) > 1:
                log("  channel %s" % ("left", "right")[ci])
            if learner is not None and learn_mode != "off":
                import sectioned
                y, recs = sectioned.convert_sectioned(bundle, hubert, resample(ch, SR, 16000), settings,
                                                      learner, learn_mode,
                                                      part="lead" if name == "lead" else "backing",
                                                      channel=(ci if len(chans) > 1 else None), log=log)
                section_records.extend(recs)
                sr_t = bundle["tgt_sr"]
            else:
                y, sr_t = rvc_convert(bundle, hubert, resample(ch, SR, 16000), settings, log)
            conv.append(fit_length(resample(y, sr_t, SR), n))
        if len(conv) == 2:
            conv = np.stack(conv)
        else:
            conv = conv[0][None, :] * pan_gains(src)  # keep the original left/right placement
        # mute RVC output where the part is silent, then match the part's level
        g = activity_gain(src)
        conv = conv * g
        active = g > 0.5
        if active.any():
            conv *= rms(src[:, active]) / max(rms(conv[:, active]), 1e-9)
        stems["3_%s_converted_dry" % name.replace(" ", "_singer")] = conv
        if "ir" in p:
            wet = apply_reverb(conv, p["ir"])
            stems["4_%s_converted_reverb_echo" % name.replace(" ", "_singer")] = wet
            conv = conv + wet
        out_parts[name] = conv
        stems["5_%s_converted" % name.replace(" ", "_singer")] = conv

    mix = sum(out_parts.values())
    # where the original vocal file is flat for >= 0.4 s the result is silent too
    # (the separated parts are never perfectly flat, so this is checked on the input itself)
    lvc = lead_bundle["vc"]
    if getattr(lvc, "silence_skip", True):
        from vc_infer_pipeline import silence_gain
        g = silence_gain(np.abs(x).max(axis=0), SR, getattr(lvc, "silence_min", 0.4),
                         getattr(lvc, "silence_db", -60.0))
        if g is not None:
            mix = mix * g
            log("Silence skip: %.1f s of flat input left silent" % (float((g < 0.5).sum()) / SR))
    if instrumental is not None:
        stems["6_vocals_converted"] = mix
        mix = mix + instrumental
    peak = np.abs(mix).max()
    if peak > 0.99:
        mix = mix * (0.99 / peak)
    sf.write(out_path, mix.T, SR, subtype="PCM_16")
    if section_records:
        import sectioned
        jp = sectioned.write_sections_json(sectioned.sections_json_path(out_path), input_path, out_path,
                                           section_records, learn_mode)
        log("Sections for rating: %s" % jp)
    if write_stems:
        d = os.path.splitext(out_path)[0] + "_stems"
        os.makedirs(d, exist_ok=True)
        for k, v in stems.items():
            sf.write(os.path.join(d, k + ".wav"), np.asarray(v).T, SR, subtype="FLOAT")
        log("Stems written to %s" % d)
    log("Song mode done in %.0f s -> %s" % (time.time() - t0, out_path))
    return mix
