import numpy as np, parselmouth, torch, pdb
from time import time as ttime
import torch.nn.functional as F
import torchcrepe # Fork feature. Use the crepe f0 algorithm. New dependency (pip install torchcrepe)
import scipy.signal as signal
import pyworld, os, traceback, faiss
from scipy import signal
from torch import Tensor # Fork Feature. Used for pitch prediction for the torchcrepe f0 inference computation

bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=16000)

RMVPE_PATH = "rmvpe.pt"
RMVPE_URL = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt"


def ensure_rmvpe_model(path=RMVPE_PATH):
    """Download rmvpe.pt (~180 MB) on first use if it is not already there."""
    if os.path.isfile(path) and os.path.getsize(path) > 100 * 1024 * 1024:
        return path
    import requests
    print("rmvpe.pt not found - downloading it once from Hugging Face (~180 MB)...")
    tmp_path = path + ".part"
    with requests.get(RMVPE_URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print("\r  %d / %d MB" % (done >> 20, total >> 20), end="")
    print()
    os.replace(tmp_path, path)
    return path


# Max quality preset: (x_pad, x_query, x_center, x_max) in seconds, and index clusters searched.
# x_pad = context on each side of a chunk, x_center = chunk length, x_max = files shorter than
# this are converted in one piece. Sized for a 12 GB GPU in fp32.
MAX_QUALITY_CHUNKS = (4, 10, 90, 100)
MAX_QUALITY_NPROBE = 64

_RMVPE_CACHE = {}  # (device, is_half) -> RMVPE model, so it loads once per session
_INDEX_CACHE = {}  # index path -> (faiss index, reconstructed vectors)


def get_rmvpe(device, is_half):
    key = (str(device), bool(is_half))
    if key not in _RMVPE_CACHE:
        from rmvpe import RMVPE
        print("loading rmvpe model (%s, %s)" % (device, "fp16" if is_half else "fp32"))
        _RMVPE_CACHE.clear()  # keep only one copy in VRAM
        _RMVPE_CACHE[key] = RMVPE(ensure_rmvpe_model(), is_half=is_half, device=device)
    return _RMVPE_CACHE[key]


def load_index(path):
    if path not in _INDEX_CACHE:
        print("loading index %s" % path)
        index = faiss.read_index(path)
        big_npy = index.reconstruct_n(0, index.ntotal)
        _INDEX_CACHE.clear()
        _INDEX_CACHE[path] = (index, big_npy)
    return _INDEX_CACHE[path]


def set_nprobe(index, nprobe):
    """IVF indexes only search `nprobe` of their clusters; RVC saves them with 1 (fast, approximate)."""
    try:
        ivf = faiss.extract_index_ivf(index)
        ivf.nprobe = int(min(max(1, nprobe), ivf.nlist))
    except Exception:
        pass  # flat (non-IVF) index: always exact


def change_rms(data1, sr1, data2, sr2, rate):
    """Blend the output's loudness envelope with the input's (from upstream RVC).
    rate = 1 keeps the output envelope, 0 copies the input envelope fully."""
    import librosa
    rms1 = librosa.feature.rms(y=data1, frame_length=sr1 // 2 * 2, hop_length=sr1 // 2)
    rms2 = librosa.feature.rms(y=data2, frame_length=sr2 // 2 * 2, hop_length=sr2 // 2)
    rms1 = F.interpolate(torch.from_numpy(rms1).unsqueeze(0), size=data2.shape[0], mode="linear").squeeze()
    rms2 = F.interpolate(torch.from_numpy(rms2).unsqueeze(0), size=data2.shape[0], mode="linear").squeeze()
    rms2 = torch.max(rms2, torch.zeros_like(rms2) + 1e-6)
    data2 = data2 * (torch.pow(rms1, torch.tensor(1 - rate)) * torch.pow(rms2, torch.tensor(rate - 1))).numpy()
    return data2


def combine_f0(f0_main, f0_second, agree_cents=50):
    """Merge two pitch tracks. Voicing comes from f0_main (RMVPE). Where both agree within
    `agree_cents` they are averaged (less jitter); where they disagree, the one closer to the
    local pitch trend wins (catches octave slips in either tracker)."""
    n = len(f0_main)
    f0_second = np.asarray(f0_second, dtype=np.float64)[:n]
    if len(f0_second) < n:
        f0_second = np.pad(f0_second, (0, n - len(f0_second)))
    out = np.array(f0_main, dtype=np.float64, copy=True)
    voiced = out > 0
    if voiced.sum() < 3:
        return out
    # local trend: main track with unvoiced gaps bridged, then median-filtered (~0.2 s)
    idx = np.arange(n)
    bridged = np.interp(idx, idx[voiced], np.log2(out[voiced]))
    trend = signal.medfilt(bridged, 21)
    both = voiced & (f0_second > 0)
    lm = np.zeros(n)
    ls = np.zeros(n)
    lm[both] = np.log2(out[both])
    ls[both] = np.log2(f0_second[both])
    diff = np.abs(lm - ls) * 1200
    agree = both & (diff < agree_cents)
    out[agree] = 2 ** ((lm[agree] + ls[agree]) / 2)
    disagree = both & ~agree
    pick_second = disagree & (np.abs(ls - trend) < np.abs(lm - trend))
    out[pick_second] = f0_second[pick_second]
    return out


# Median pitch to aim for with auto pitch. With octave steps the exact value matters little;
# it only decides which octave the voice lands in.
VOICE_TARGETS = {"female": 300.0, "male": 150.0, "child": 400.0}


def median_pitch(f0):
    """Median of the voiced frames in Hz (geometric), or 0 if there is too little voice."""
    f0 = np.asarray(f0)
    v = f0[f0 > 0]
    if len(v) < 10:
        return 0.0
    return float(2 ** np.median(np.log2(v)))


def auto_transpose(f0, target_hz, step=12):
    """Semitones that move the singer's median pitch closest to target_hz.
    step=12 only moves by whole octaves, so a song stays in key with its instrumental."""
    src = median_pitch(f0)
    if not src or not target_hz:
        return 0
    semis = 12 * np.log2(target_hz / src)
    step = max(1, int(step))
    return int(np.round(semis / step) * step)


def split_phrases(f0, max_gap=25):
    """Voiced runs of a 100 fps pitch track, joined across gaps shorter than max_gap frames.
    Returns a list of (start, end) frame ranges."""
    voiced = np.asarray(f0) > 0
    idx = np.flatnonzero(voiced)
    if len(idx) == 0:
        return []
    phrases, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > max_gap:
            phrases.append((start, prev + 1))
            start = i
        prev = i
    phrases.append((start, prev + 1))
    return phrases


def plan_phrase_octaves(f0, target_hz, base_shift, range_oct=0.5, switch_cost=0.5, max_gap=25):
    """Choose, per phrase, base_shift or one octave less/more, so each phrase lands inside
    target_hz +- range_oct octaves. Dynamic programming over the phrases: a phrase pays for
    the time it spends outside the range, and every octave switch costs `switch_cost`
    (in "seconds a full octave off"), so short excursions or single notes don't flip-flop.
    Returns (per-frame octave offsets as an int array, number of switches)."""
    f0 = np.asarray(f0, dtype=np.float64)
    out = np.zeros(len(f0), dtype=np.int64)
    phrases = split_phrases(f0, max_gap)
    if not phrases or not target_hz:
        return out, 0
    t = np.log2(target_hz)
    cands = np.array([-1, 0, 1])
    costs = []
    for s, e in phrases:
        v = f0[s:e]
        v = v[v > 0]
        m = np.median(np.log2(v)) + base_shift / 12.0
        dur = len(v) / 100.0
        dev = m + cands - t
        over = np.maximum(0.0, np.abs(dev) - range_oct)
        costs.append(dur * (4.0 * over ** 2 + 0.05 * dev ** 2))
    costs = np.array(costs)  # (n_phrases, 3)
    n = len(phrases)
    # starting away from the base shift also counts as a switch
    acc = costs[0] + switch_cost * (cands != 0)
    back = np.zeros((n, 3), dtype=np.int64)
    for p in range(1, n):
        trans = acc[:, None] + switch_cost * (cands[:, None] != cands[None, :])
        back[p] = trans.argmin(0)
        acc = trans.min(0) + costs[p]
    choice = np.zeros(n, dtype=np.int64)
    choice[-1] = acc.argmin()
    for p in range(n - 1, 0, -1):
        choice[p - 1] = back[p, choice[p]]
    octs = cands[choice]
    # apply per phrase; unvoiced frames between phrases take the following phrase's value
    for (s, e), o in zip(phrases, octs):
        out[s:e] = o
    for i in range(len(phrases) - 1):
        out[phrases[i][1]:phrases[i + 1][0]] = octs[i + 1]
    switches = int(np.sum(octs[1:] != octs[:-1]) + (octs[0] != 0))
    return out, switches


def silence_gain(audio, sr, min_len=0.4, thresh_db=-60.0, frame=0.005, fade=0.01):
    """Gain curve (same length as audio): 0 inside stretches where the input stays below
    thresh_db (peak) for at least min_len seconds, 1 elsewhere. The 10 ms fades sit inside
    the silent stretch, so no part of the actual voice is touched.
    Returns None when nothing qualifies."""
    a = np.abs(np.asarray(audio, dtype=np.float64))
    n = len(a)
    hop = max(1, int(frame * sr))
    nfr = n // hop
    if nfr == 0:
        return None
    peaks = a[:nfr * hop].reshape(nfr, hop).max(axis=1)
    quiet = peaks < 10 ** (thresh_db / 20.0)
    # a gap of exactly min_len may cover one partial frame at each edge, so allow for that
    min_fr = max(1, int(np.floor(min_len / frame + 1e-9)) - 1)
    gain = np.ones(n, dtype=np.float32)
    found = False
    i = 0
    while i < nfr:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < nfr and quiet[j]:
            j += 1
        if j - i >= min_fr:
            s0, e0 = i * hop, (n if j == nfr else j * hop)
            f = min(int(fade * sr), (e0 - s0) // 4)
            seg = np.zeros(e0 - s0, dtype=np.float32)
            if f > 0:
                if s0 > 0:
                    seg[:f] = np.linspace(1, 0, f)
                if e0 < n:
                    seg[-f:] = np.linspace(0, 1, f)
            gain[s0:e0] = seg
            found = True
        i = j
    return gain if found else None


def shift_formants(audio16k, ratio, pitch_floor=60, pitch_ceiling=1000):
    """Shift the formants (vocal tract 'size') by `ratio` without changing pitch or timing,
    using Praat's Change Gender. >1 = smaller/higher (more female), <1 = larger (more male)."""
    import parselmouth
    from parselmouth.praat import call
    snd = parselmouth.Sound(np.asarray(audio16k, dtype=np.float64), sampling_frequency=16000)
    out = call(snd, "Change gender", pitch_floor, pitch_ceiling, float(ratio), 0, 1, 1)
    y = out.values[0]
    n = len(audio16k)
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y[:n].astype(np.asarray(audio16k).dtype)


def fix_octave_errors(f0, mode="down", jump=0.5, threshold=0.7):
    """Repair stretches where the pitch tracker locked onto half (or double) the real pitch.

    f0 is in Hz with 0 = unvoiced, 100 frames per second.
    The track is cut into pieces at unvoiced gaps and at abrupt jumps (> `jump` octaves
    between neighbouring frames). Any piece whose median sits more than `threshold`
    octaves below the median of the whole line is shifted up by whole octaves
    (mode "down"); mode "both" also pulls pieces that are too high back down.
    Returns (fixed_f0, number_of_frames_changed).
    """
    if mode in (None, "", "off"):
        return f0, 0
    f0 = np.array(f0, dtype=np.float64, copy=True)
    voiced = f0 > 0
    if voiced.sum() < 10:
        return f0, 0
    lf = np.zeros_like(f0)
    lf[voiced] = np.log2(f0[voiced])
    ref = np.median(lf[voiced])

    segments, start = [], None
    for i in range(len(f0)):
        if not voiced[i]:
            if start is not None:
                segments.append((start, i))
                start = None
            continue
        if start is None:
            start = i
        elif abs(lf[i] - lf[i - 1]) > jump:
            segments.append((start, i))
            start = i
    if start is not None:
        segments.append((start, len(f0)))

    changed = 0
    for s, e in segments:
        dev = np.median(lf[s:e]) - ref
        shift = 0
        if dev < -threshold:
            shift = int(np.round(-dev))  # move up this many octaves
        elif mode == "both" and dev > threshold:
            shift = -int(np.round(dev))  # move down
        if shift != 0:
            f0[s:e] *= 2.0 ** shift
            changed += e - s
    return f0, changed

class VC(object):
    def __init__(self, tgt_sr, config):
        self.x_pad, self.x_query, self.x_center, self.x_max, self.is_half = (
            config.x_pad,
            config.x_query,
            config.x_center,
            config.x_max,
            config.is_half,
        )
        self.tgt_sr = tgt_sr
        self.sr = 16000  # hubert输入采样率
        self.window = 160  # 每帧点数
        self.t_pad = self.sr * self.x_pad  # 每条前后pad时间
        self.t_pad_tgt = tgt_sr * self.x_pad
        self.t_pad2 = self.t_pad * 2
        self.t_query = self.sr * self.x_query  # 查询切点前后查询时间
        self.t_center = self.sr * self.x_center  # 查询切点位置
        self.t_max = self.sr * self.x_max  # 免查询时长阈值
        self.device = config.device
        # Pitch-tracking settings (can be changed from the GUI / batch script)
        self.f0_min = 50
        self.f0_max = 1100
        self.octave_fix = "down"  # "off", "down" or "both"
        self.last_octave_fixes = 0
        # Quality settings
        self.index_nprobe = 1      # clusters searched in the .index (1 = RVC default, fast)
        self.protect = 0.33        # <0.5: keep breaths/consonants from the source (upstream default 0.33)
        self.rms_mix_rate = 1.0    # 1 = output loudness envelope (off); lower = follow the input's dynamics
        self.crepe_batch = 512
        # Voice-type matching (e.g. baritone -> female)
        self.auto_pitch = False    # pick the transpose from the singer's measured pitch
        self.target_hz = 300.0     # median pitch to aim for (VOICE_TARGETS)
        self.auto_step = 12        # 12 = whole octaves (keeps songs in key), 1 = any semitone
        self.formant_ratio = 1.0   # >1 shifts the input's formants up before the model reads it
        self.per_phrase = True     # with auto pitch: switch octaves per phrase for register changes
        self.range_oct = 0.5       # +- octaves around the target that count as comfortable
        self.silence_skip = True     # flat input stretches >= silence_min come out silent
        self.silence_min = 0.4       # seconds; shorter gaps (breaths) are left alone
        self.silence_db = -60.0      # input peak below this counts as flat
        self.last_silence_skipped = 0.0
        self.last_auto_shift = 0
        self.last_phrase_switches = 0

    def get_f0_rmvpe(self, x, f0_min, f0_max, p_len):
        model = get_rmvpe(self.device, self.is_half)
        f0 = model.infer_from_audio(x.astype(np.float32), thred=0.03)
        f0[(f0 < f0_min) | (f0 > f0_max)] = 0
        if len(f0) < p_len:
            f0 = np.pad(f0, (0, p_len - len(f0)))
        return f0[:p_len] if len(f0) > p_len else f0

    #region f0 Overhaul Region
    # Fork Feature: Get the best torch device to use for f0 algorithms that require a torch device. Will return the type (torch.device)
    def get_optimal_torch_device(self, index: int = 0) -> torch.device:
        # Get cuda device
        if torch.cuda.is_available():
            return torch.device(f"cuda:{index % torch.cuda.device_count()}") # Very fast
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        # Insert an else here to grab "xla" devices if available. TO DO later. Requires the torch_xla.core.xla_model library
        # Else wise return the "cpu" as a torch device, 
        return torch.device("cpu")

    # Get the f0 via parselmouth computation
    def get_f0_pm_computation(self, x, time_step, f0_min, f0_max, p_len):
        f0 = (
            parselmouth.Sound(x, self.sr)
            .to_pitch_ac(
                time_step=time_step / 1000,
                voicing_threshold=0.6,
                pitch_floor=f0_min,
                pitch_ceiling=f0_max,
            )
            .selected_array["frequency"]
        )
        pad_size = (p_len - len(f0) + 1) // 2
        if pad_size > 0 or p_len - len(f0) - pad_size > 0:
            f0 = np.pad(
                f0, [[pad_size, p_len - len(f0) - pad_size]], mode="constant"
            )
        return f0

    # Get the f0 via the pyworld computation. Fork Feature +dio along with harvest
    def get_f0_pyworld_computation(self, x, f0_min, f0_max, f0_type):
        if f0_type == "harvest":
            f0, t = pyworld.harvest(
                x.astype(np.double),
                fs=self.sr,
                f0_ceil=f0_max,
                f0_floor=f0_min,
                frame_period=10,
            )
        elif f0_type == "dio":
            f0, t = pyworld.dio(
                x.astype(np.double),
                fs=self.sr,
                f0_ceil=f0_max,
                f0_floor=f0_min,
                frame_period=10,
            )
        f0 = pyworld.stonemask(x.astype(np.double), f0, t, self.sr)
        f0 = signal.medfilt(f0, 3) 
        return f0
    
    # Fork Feature: Get the f0 via the crepe algorithm from torchcrepe
    def get_f0_crepe_computation(
            self, 
            x, 
            f0_min,
            f0_max,
            p_len,
            hop_length=128, # 512 before. Hop length changes the speed that the voice jumps to a different dramatic pitch. Lower hop lengths means more pitch accuracy but longer inference time.
            model="full", # Either use crepe-tiny "tiny" or crepe "full". Default is full
    ):
        x = x.astype(np.float32) # fixes the F.conv2D exception. We needed to convert double to float.
        x /= np.quantile(np.abs(x), 0.999)
        torch_device = self.get_optimal_torch_device()
        audio = torch.from_numpy(x).to(torch_device, copy=True)
        audio = torch.unsqueeze(audio, dim=0)
        if audio.ndim == 2 and audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True).detach()
        audio = audio.detach()
        print("Initiating prediction with a crepe_hop_length of: " + str(hop_length))
        pitch: Tensor = torchcrepe.predict(
            audio,
            self.sr,
            hop_length,
            f0_min,
            f0_max,
            model,
            batch_size=max(hop_length * 2, self.crepe_batch),
            device=torch_device,
            pad=True
        )
        p_len = p_len or x.shape[0] // hop_length
        # Resize the pitch for final f0
        source = np.array(pitch.squeeze(0).cpu().float().numpy())
        source[source < 0.001] = np.nan
        target = np.interp(
            np.arange(0, len(source) * p_len, len(source)) / p_len,
            np.arange(0, len(source)),
            source
        )
        f0 = np.nan_to_num(target)
        return f0 # Resized f0
    
    #endregion

    def get_f0(self, x, p_len, f0_up_key, f0_method, crepe_hop_length, inp_f0=None):
        time_step = self.window / self.sr * 1000
        # Tracker search range comes from the settings; the mel scaling below must stay
        # at the fixed 50-1100 Hz range the models were trained with.
        f0_min = self.f0_min
        f0_max = self.f0_max
        f0_mel_min = 1127 * np.log(1 + 50 / 700)
        f0_mel_max = 1127 * np.log(1 + 1100 / 700)
        if f0_method == "rmvpe":
            f0 = self.get_f0_rmvpe(x, f0_min, f0_max, p_len)
        elif f0_method == "hybrid":  # RMVPE + crepe-full (fine hop), merged
            f0_r = self.get_f0_rmvpe(x, f0_min, f0_max, p_len)
            f0_c = self.get_f0_crepe_computation(x, f0_min, f0_max, p_len, 64, "full")
            f0 = combine_f0(f0_r, f0_c)
        elif f0_method == "pm":
            f0 = self.get_f0_pm_computation(x, time_step, f0_min, f0_max, p_len)
        elif f0_method == "harvest":
            f0 = self.get_f0_pyworld_computation(x, f0_min, f0_max, "harvest")
        elif f0_method == "dio": # Fork Feature
            f0 = self.get_f0_pyworld_computation(x, f0_min, f0_max, "dio")
        elif f0_method == "crepe": # Fork Feature: Adding a new f0 algorithm called crepe
            f0 = self.get_f0_crepe_computation(x, f0_min, f0_max, p_len, crepe_hop_length)
        elif f0_method == "crepe-tiny": # For Feature add crepe-tiny model
            f0 = self.get_f0_crepe_computation(x, f0_min, f0_max, p_len, crepe_hop_length, "tiny")

        print("Using the following f0 method: " + f0_method)
        f0, self.last_octave_fixes = fix_octave_errors(f0, self.octave_fix)
        if self.last_octave_fixes:
            print(
                "Octave guard: corrected %d pitch frames (%.2f s) that had dropped/jumped an octave"
                % (self.last_octave_fixes, self.last_octave_fixes / 100.0)
            )
        self.last_auto_shift = 0
        self.last_phrase_switches = 0
        shift = f0_up_key
        if self.auto_pitch:
            auto = auto_transpose(f0, self.target_hz, self.auto_step)
            src = median_pitch(f0)
            if src:
                print("Auto pitch: singer median %.0f Hz, target %.0f Hz -> %+d semitones (plus %+d manual)"
                      % (src, self.target_hz, auto, f0_up_key))
            self.last_auto_shift = auto
            shift = f0_up_key + auto
            if self.per_phrase:
                # whole-octave corrections per phrase, so register changes stay inside the voice's range
                octs, n_sw = plan_phrase_octaves(f0, self.target_hz, shift, self.range_oct)
                self.last_phrase_switches = n_sw
                if n_sw:
                    moved = (octs != 0) & (f0 > 0)
                    print("Per-phrase octaves: %d switch(es), %.1f s sung an octave %s"
                          % (n_sw, moved.sum() / 100.0,
                             "lower/higher" if (octs > 0).any() and (octs < 0).any()
                             else ("lower" if (octs < 0).any() else "higher")))
                shift = shift + 12 * octs
        f0 *= np.power(2.0, np.asarray(shift, dtype=np.float64) / 12)
        # with open("test.txt","w")as f:f.write("\n".join([str(i)for i in f0.tolist()]))
        tf0 = self.sr // self.window  # 每秒f0点数
        if inp_f0 is not None:
            delta_t = np.round(
                (inp_f0[:, 0].max() - inp_f0[:, 0].min()) * tf0 + 1
            ).astype("int16")
            replace_f0 = np.interp(
                list(range(delta_t)), inp_f0[:, 0] * 100, inp_f0[:, 1]
            )
            shape = f0[self.x_pad * tf0 : self.x_pad * tf0 + len(replace_f0)].shape[0]
            f0[self.x_pad * tf0 : self.x_pad * tf0 + len(replace_f0)] = replace_f0[
                :shape
            ]
        # with open("test_opt.txt","w")as f:f.write("\n".join([str(i)for i in f0.tolist()]))
        f0bak = f0.copy()
        f0_mel = 1127 * np.log(1 + f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (
            f0_mel_max - f0_mel_min
        ) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        f0_coarse = np.rint(f0_mel).astype(int)

        return f0_coarse, f0bak  # 1-0

    def vc(
        self,
        model,
        net_g,
        sid,
        audio0,
        pitch,
        pitchf,
        times,
        index,
        big_npy,
        index_rate,
        version,
    ):  # ,file_index,file_big_npy
        feats = torch.from_numpy(audio0)
        if self.is_half:
            feats = feats.half()
        else:
            feats = feats.float()
        if feats.dim() == 2:  # double channels
            feats = feats.mean(-1)
        assert feats.dim() == 1, feats.dim()
        feats = feats.view(1, -1)
        padding_mask = torch.BoolTensor(feats.shape).to(self.device).fill_(False)

        inputs = {
            "source": feats.to(self.device),
            "padding_mask": padding_mask,
            "output_layer": 9 if version == "v1" else 12,
        }
        t0 = ttime()
        with torch.no_grad():
            logits = model.extract_features(**inputs)
            feats = model.final_proj(logits[0]) if version == "v1" else logits[0]
        use_protect = self.protect < 0.5 and pitch is not None and pitchf is not None
        if use_protect:
            feats0 = feats.clone()  # unindexed source features, used for breaths/consonants

        if (
            isinstance(index, type(None)) == False
            and isinstance(big_npy, type(None)) == False
            and index_rate != 0
        ):
            npy = feats[0].cpu().numpy()
            if self.is_half:
                npy = npy.astype("float32")

            # _, I = index.search(npy, 1)
            # npy = big_npy[I.squeeze()]

            score, ix = index.search(npy, k=8)
            weight = np.square(1 / score)
            weight /= weight.sum(axis=1, keepdims=True)
            npy = np.sum(big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)

            if self.is_half:
                npy = npy.astype("float16")
            feats = (
                torch.from_numpy(npy).unsqueeze(0).to(self.device) * index_rate
                + (1 - index_rate) * feats
            )

        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        if use_protect:
            feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        t1 = ttime()
        p_len = audio0.shape[0] // self.window
        if feats.shape[1] < p_len:
            p_len = feats.shape[1]
            if pitch != None and pitchf != None:
                pitch = pitch[:, :p_len]
                pitchf = pitchf[:, :p_len]
        if use_protect:
            # voiced frames use the converted features; unvoiced frames (breaths,
            # s/t/k sounds) lean towards the source features so they don't turn metallic
            pitchff = pitchf.clone()
            pitchff[pitchf > 0] = 1
            pitchff[pitchf < 1] = self.protect
            pitchff = pitchff.unsqueeze(-1)
            feats = feats * pitchff + feats0 * (1 - pitchff)
            feats = feats.to(feats0.dtype)
        p_len = torch.tensor([p_len], device=self.device).long()
        with torch.no_grad():
            if pitch != None and pitchf != None:
                audio1 = (
                    (net_g.infer(feats, p_len, pitch, pitchf, sid)[0][0, 0])
                    .data.cpu()
                    .float()
                    .numpy()
                )
            else:
                audio1 = (
                    (net_g.infer(feats, p_len, sid)[0][0, 0]).data.cpu().float().numpy()
                )
        del feats, p_len, padding_mask
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t2 = ttime()
        times[0] += t1 - t0
        times[2] += t2 - t1
        return audio1

    def _vc_safe(self, model, net_g, sid, seg, pitch, pitchf, times, index, big_npy, index_rate, version, depth=0):
        """self.vc on one piece, trimmed of its padding. If the GPU runs out of room (cuDNN often
        reports that as CUDNN_STATUS_INTERNAL_ERROR rather than "out of memory"), the piece is
        converted in two halves instead, cut at its quietest moment near the middle - the same kind
        of cut RVC makes in long files anyway - and again if a half is still too big."""
        try:
            return self.vc(model, net_g, sid, seg, pitch, pitchf, times, index, big_npy, index_rate,
                           version)[self.t_pad_tgt : -self.t_pad_tgt]
        except RuntimeError as e:
            msg = str(e)
            if not any(k in msg for k in ("out of memory", "CUDNN_STATUS", "cuDNN error", "CUBLAS_STATUS")):
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            inner = len(seg) - self.t_pad2          # audio this piece covers (without its padding)
            if inner < 2 * self.sr or depth >= 8:
                raise RuntimeError(
                    "The GPU could not convert even a %.1f s piece (%s). Close other programs that use "
                    "the GPU, or switch Max quality off." % (inner / float(self.sr), msg))
            w = self.window
            a0, a1 = inner // 3, 2 * inner // 3
            part = np.abs(seg[self.t_pad + a0 : self.t_pad + a1])
            n = len(part) // w
            m = a0 + int(np.argmin(part[: n * w].reshape(n, w).sum(axis=1))) * w
            m = m // w * w
            print("GPU ran out of room for a %.0f s piece - converting it in two parts (cut at %.1f s)"
                  % (inner / float(self.sr), m / float(self.sr)))
            left = self._vc_safe(model, net_g, sid, seg[: m + self.t_pad2 + w],
                                 None if pitch is None else pitch[:, : (m + self.t_pad2) // w],
                                 None if pitchf is None else pitchf[:, : (m + self.t_pad2) // w],
                                 times, index, big_npy, index_rate, version, depth + 1)
            right = self._vc_safe(model, net_g, sid, seg[m:],
                                  None if pitch is None else pitch[:, m // w :],
                                  None if pitchf is None else pitchf[:, m // w :],
                                  times, index, big_npy, index_rate, version, depth + 1)
            # the left part runs one analysis window past the cut, the right part starts at the cut
            w_tgt = int(round(w * self.t_pad_tgt / float(self.t_pad)))
            return np.concatenate([left[: len(left) - w_tgt], right])

    def pipeline(
        self,
        model,
        net_g,
        sid,
        audio,
        times,
        f0_up_key,
        f0_method,
        file_index,
        # file_big_npy,
        index_rate,
        if_f0,
        version,
        crepe_hop_length,
        f0_file=None,
    ):
        audio_in = np.asarray(audio)  # untouched input, used to find silent stretches
        if (
            file_index != ""
            # and file_big_npy != ""
            # and os.path.exists(file_big_npy) == True
            and os.path.exists(file_index) == True
            and index_rate != 0
        ):
            try:
                index, big_npy = load_index(file_index)
                set_nprobe(index, self.index_nprobe)
            except:
                traceback.print_exc()
                index = big_npy = None
        else:
            index = big_npy = None
        audio = signal.filtfilt(bh, ah, audio)
        audio_pad = np.pad(audio, (self.window // 2, self.window // 2), mode="reflect")
        opt_ts = []
        if audio_pad.shape[0] > self.t_max:
            audio_sum = np.zeros_like(audio)
            for i in range(self.window):
                audio_sum += audio_pad[i : i - self.window]
            for t in range(self.t_center, audio.shape[0], self.t_center):
                opt_ts.append(
                    t
                    - self.t_query
                    + np.where(
                        np.abs(audio_sum[t - self.t_query : t + self.t_query])
                        == np.abs(audio_sum[t - self.t_query : t + self.t_query]).min()
                    )[0][0]
                )
        s = 0
        audio_opt = []
        t = None
        t1 = ttime()
        audio_pad = np.pad(audio, (self.t_pad, self.t_pad), mode="reflect")
        p_len = audio_pad.shape[0] // self.window
        inp_f0 = None
        if hasattr(f0_file, "name") == True:
            try:
                with open(f0_file.name, "r") as f:
                    lines = f.read().strip("\n").split("\n")
                inp_f0 = []
                for line in lines:
                    inp_f0.append([float(i) for i in line.split(",")])
                inp_f0 = np.array(inp_f0, dtype="float32")
            except:
                traceback.print_exc()
        sid = torch.tensor(sid, device=self.device).unsqueeze(0).long()
        pitch, pitchf = None, None
        if if_f0 == 1:
            pitch, pitchf = self.get_f0(audio_pad, p_len, f0_up_key, f0_method, crepe_hop_length, inp_f0)
            pitch = pitch[:p_len]
            pitchf = pitchf[:p_len]
            pitch = torch.tensor(pitch, device=self.device).unsqueeze(0).long()
            pitchf = torch.tensor(pitchf, device=self.device, dtype=torch.float32).unsqueeze(0).float()
        # Formant pre-shift: the model reads its content features from a formant-shifted copy,
        # while the pitch above came from the original audio.
        if abs(self.formant_ratio - 1.0) > 0.005:
            print("Formant pre-shift: x%.2f" % self.formant_ratio)
            audio_feat = shift_formants(audio, self.formant_ratio)
            audio_pad = np.pad(audio_feat, (self.t_pad, self.t_pad), mode="reflect")
        t2 = ttime()
        times[1] += t2 - t1
        for t in opt_ts:
            t = t // self.window * self.window
            if if_f0 == 1:
                audio_opt.append(
                    self._vc_safe(
                        model,
                        net_g,
                        sid,
                        audio_pad[s : t + self.t_pad2 + self.window],
                        pitch[:, s // self.window : (t + self.t_pad2) // self.window],
                        pitchf[:, s // self.window : (t + self.t_pad2) // self.window],
                        times,
                        index,
                        big_npy,
                        index_rate,
                        version,
                    )
                )
            else:
                audio_opt.append(
                    self._vc_safe(
                        model,
                        net_g,
                        sid,
                        audio_pad[s : t + self.t_pad2 + self.window],
                        None,
                        None,
                        times,
                        index,
                        big_npy,
                        index_rate,
                         version,
                    )
                )
            s = t
        if if_f0 == 1:
            audio_opt.append(
                self._vc_safe(
                    model,
                    net_g,
                    sid,
                    audio_pad[t:],
                    pitch[:, t // self.window :] if t is not None else pitch,
                    pitchf[:, t // self.window :] if t is not None else pitchf,
                    times,
                    index,
                    big_npy,
                    index_rate,
                     version,
                )
            )
        else:
            audio_opt.append(
                self._vc_safe(
                    model,
                    net_g,
                    sid,
                    audio_pad[t:],
                    None,
                    None,
                    times,
                    index,
                    big_npy,
                    index_rate,
                     version,
                )
            )
        audio_opt = np.concatenate(audio_opt)
        if self.rms_mix_rate < 1:
            audio_opt = change_rms(audio, 16000, audio_opt, self.tgt_sr, self.rms_mix_rate)
        self.last_silence_skipped = 0.0
        if self.silence_skip:
            # stretches where the input is flat for >= silence_min seconds come out as true silence
            # (RVC otherwise sometimes invents noise there); shorter gaps such as breaths are kept
            gain = silence_gain(audio_in, 16000, self.silence_min, self.silence_db)
            if gain is not None:
                self.last_silence_skipped = float((gain < 0.5).sum()) / 16000.0
                g = np.interp(np.arange(len(audio_opt)) * (16000.0 / self.tgt_sr),
                              np.arange(len(gain)), gain)
                audio_opt = (audio_opt * g).astype(audio_opt.dtype)
                print("Silence skip: %.1f s of flat input left silent" % self.last_silence_skipped)
        # avoid hard clipping when the file is written as 16-bit
        peak = np.abs(audio_opt).max() if len(audio_opt) else 0
        if peak > 0.99:
            audio_opt = audio_opt * (0.99 / peak)
        del pitch, pitchf, sid
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return audio_opt