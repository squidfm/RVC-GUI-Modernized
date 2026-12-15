"""Separate individual singers inside a backing-vocal stem.

The karaoke model (roformer_sep) splits the song's vocals into the lead and "everything else".
When "everything else" holds several backing singers, this module splits it further so each
singer can get their own voice model. The lead is never touched here.

Two ways to decide which voice is which singer:
  - automatic (auto_split_chunks): voices matched chunk to chunk by fingerprint and by how well
    neighbouring chunks line up; good for singers who sing together or take clear turns, not
    reliable yet for singers who come and go, jump octaves and hand over without a pause,
  - your labels from the Singer Trainer (singer_trainer.py): the backing is cut into pieces of
    singing (analyze), you say who sings each, and that song is then split exactly that way
    (labels_from_user + build_layers). The trainer also trains the detector (singer_detect.py).

Networks: the MedleyVox multi-singer separation models (Jeon et al., "MedleyVox: An Evaluation
Dataset for Multiple Singing Voices Separation", ICASSP 2023), as retrained and published by
Carson Evans (Cyru5/MedleyVox on Hugging Face, CC BY 4.0):
  duet : singing_librispeech_ft_iSRNet - two voices in, two voices out (Conv-TasNet + iSRNet),
         mono 24 kHz. More than two singers are found by splitting again (split_chunk).
(The same repo's "main vs rest" model was tried on the test clips too and did not do better.)

The network code below is an inference-only re-implementation of the parts of asteroid
(MIT, (c) 2019 Pariente Manuel) and asteroid-filterbanks (MIT) the checkpoints use: the STFT
encoder/decoder with the stored filters, TDConvNet with gLN, mixture consistency and the
SFSRNet-ConvNeXt super-resolution head from MedleyVox. Parameter names match the checkpoints
so they load as-is.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
SEP_DIR = os.path.join(HERE, "models_sep")
MODEL_SR = 24000

SINGER_MODELS = {
    "duet": {
        "url": "https://huggingface.co/Cyru5/MedleyVox/resolve/main/singing_librispeech_ft_iSRNet/vocals.pth",
        "file": "medleyvox_duet_isrnet.pth",
        "size": 234342355,
        "srnet": True,
        "above_freq": 3000.0,
    },
}
NFFT, HOP = 2048, 512
CHUNK_S = 4.0        # seconds per network pass (trained on 3 s clips; 4 s tested best: 3 s swaps more, 6-8 s separates worse)


# ---------------------------------------------------------------- network

class GlobLN(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(ch))
        self.beta = nn.Parameter(torch.zeros(ch))

    def forward(self, x):
        dims = list(range(1, x.dim()))
        mean = x.mean(dim=dims, keepdim=True)
        var = torch.var(x, dim=dims, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + 1e-8)
        return (self.gamma * x.transpose(1, -1) + self.beta).transpose(1, -1)


class Conv1DBlock(nn.Module):
    def __init__(self, ch, hid, skip, dilation):
        super().__init__()
        self.shared_block = nn.Sequential(
            nn.Conv1d(ch, hid, 1), nn.PReLU(), GlobLN(hid),
            nn.Conv1d(hid, hid, 3, padding=dilation, dilation=dilation, groups=hid),
            nn.PReLU(), GlobLN(hid))
        self.res_conv = nn.Conv1d(hid, ch, 1)
        self.skip_conv = nn.Conv1d(hid, skip, 1)

    def forward(self, x):
        s = self.shared_block(x)
        return self.res_conv(s), self.skip_conv(s)


class TDConvNet(nn.Module):
    def __init__(self, in_chan=2050, n_src=2, n_blocks=6, n_repeats=4, bn_chan=256, hid_chan=1024,
                 skip_chan=256):
        super().__init__()
        self.n_src, self.out_chan = n_src, in_chan
        self.bottleneck = nn.Sequential(GlobLN(in_chan), nn.Conv1d(in_chan, bn_chan, 1))
        self.TCN = nn.ModuleList([Conv1DBlock(bn_chan, hid_chan, skip_chan, 2 ** x)
                                  for _ in range(n_repeats) for x in range(n_blocks)])
        self.mask_net = nn.Sequential(nn.PReLU(), nn.Conv1d(skip_chan, n_src * in_chan, 1))

    def forward(self, w):
        b, _, t = w.shape
        out = self.bottleneck(w)
        skip = 0.0
        for layer in self.TCN:
            res, s = layer(out)
            skip = skip + s
            out = out + res
        return self.mask_net(skip).view(b, self.n_src, self.out_chan, t)  # linear mask activation


class STFTFB(nn.Module):
    """asteroid TorchSTFTFB with its stored, windowed DFT filters (2050 = re 1025 + im 1025)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("_filters", torch.zeros(2 * (NFFT // 2 + 1), 1, NFFT))
        self.register_buffer("torch_window", torch.zeros(NFFT))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.filterbank = STFTFB()

    def forward(self, wav):  # (b, 1, t) -> (b, 2050, frames)
        wav = F.pad(wav, (NFFT // 2, NFFT // 2), mode="reflect")
        spec = F.conv1d(wav, self.filterbank._filters, stride=HOP)
        spec = spec.clone()
        spec[..., 0, :] *= 2 ** 0.5
        spec[..., NFFT // 2, :] *= 2 ** 0.5
        return spec * 0.5 * (NFFT * NFFT / HOP) ** 0.5


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.filterbank = STFTFB()

    def forward(self, spec):  # (b, s, 2050, frames) -> (b, s, t)
        spec = spec.clone()
        spec[..., 0, :] /= 2 ** 0.5
        spec[..., NFFT // 2, :] /= 2 ** 0.5
        spec = spec / ((HOP * NFFT / NFFT) ** 0.5)
        b, s, f, fr = spec.shape
        wav = F.conv_transpose1d(spec.reshape(b * s, f, fr), self.filterbank._filters, stride=HOP)
        wav = wav.reshape(b, s, -1)
        # divide by the overlap-added squared window, drop the centre padding at the start
        n_frame = fr
        wsq = self.filterbank.torch_window.pow(2).view(1, -1, 1).repeat(1, 1, n_frame)
        ola = F.fold(wsq, (1, (n_frame - 1) * HOP + NFFT), (1, NFFT), stride=(1, HOP)).reshape(-1)
        wav = wav[..., NFFT // 2:]
        ola = ola[NFFT // 2:].expand_as(wav)
        ok = ola.abs() >= 1e-11
        wav = torch.where(ok, wav / torch.where(ok, ola, torch.ones_like(ola)), wav)
        return wav


def _mag(x):  # x (..., 2050, t) -> magnitude (..., 1025, t)
    re, im = torch.chunk(x, 2, dim=-2)
    return (re.pow(2) + im.pow(2) + 1e-8).pow(0.5)


class SFSRNetConvNext(nn.Module):
    def __init__(self, n_src=2):
        super().__init__()
        cin = 1 + n_src * 2
        self.conv_0 = nn.Conv2d(cin, 96, 5, padding=2)
        self.conv_1 = nn.Conv2d(96, 96, 7, padding=3, groups=96)
        self.ln_1 = GlobLN(96)
        self.conv_2 = nn.Conv2d(96, 384, 1)
        self.conv_3 = nn.Conv2d(384, 96, 1)
        self.conv_4 = nn.Conv2d(96, 96, 1, groups=96)
        self.ln_4 = GlobLN(96)
        self.conv_5 = nn.Conv2d(96, 384, 1)
        self.conv_6 = nn.Conv2d(384, 96, 1)
        self.conv_out = nn.Conv2d(96, n_src, 1)
        self.ln_out = GlobLN(n_src)

    def forward(self, mix_mag, est_mag, heur):
        x = torch.cat([mix_mag, est_mag, heur], dim=1)
        out = F.gelu(self.conv_0(x))
        o1 = self.conv_3(F.gelu(self.conv_2(self.ln_1(self.conv_1(out)))))
        o2 = self.conv_6(F.gelu(self.conv_5(self.ln_4(self.conv_4(out + o1)))))
        return F.relu(self.ln_out(self.conv_out(o1 + o2)))


class MedleyVoxNet(nn.Module):
    def __init__(self, srnet=False, above_freq=3000.0):
        super().__init__()
        self.encoder, self.decoder = Encoder(), Decoder()
        self.masker = TDConvNet()
        self.sr_net = SFSRNetConvNext() if srnet else None
        bins = np.arange(NFFT // 2 + 1) * MODEL_SR / NFFT
        self.over = int(np.where(bins >= above_freq)[0][0])

    def _pre(self, wav):  # wav (b, 1, t)
        tf = self.encoder(wav)
        masked = self.masker(tf) * tf.unsqueeze(1)
        rec = self.decoder(masked)
        t = wav.shape[-1]
        rec = F.pad(rec, (0, t - rec.shape[-1])) if rec.shape[-1] < t else rec[..., :t]
        return rec + (wav - rec.sum(dim=1, keepdim=True)) / rec.shape[1]  # mixture consistency

    def forward(self, wav):
        rec = self._pre(wav)
        if self.sr_net is None:
            return rec
        b, s, t = rec.shape
        mix_mag = _mag(self.encoder(wav)).unsqueeze(1)                       # (b,1,1025,fr)
        est = self.encoder(rec.reshape(b * s, 1, t)).reshape(b, s, 2 * (NFFT // 2 + 1), -1)
        est_mag = _mag(est)
        re, im = torch.chunk(est, 2, dim=-2)
        phase = torch.atan2(im, re)
        o = self.over
        ratio = mix_mag[..., :o, :].sum(-2, keepdim=True) / (est_mag[..., :o, :].sum(-2, keepdim=True) + 1e-5)
        high = mix_mag[..., o:, :] * ratio
        heur = torch.cat([torch.zeros(high.shape[:2] + (o, high.shape[-1]), device=high.device), high], dim=-2)
        sr = self.sr_net(mix_mag, est_mag, heur)
        out = self.decoder(torch.cat([sr * torch.cos(phase), sr * torch.sin(phase)], dim=-2))
        return F.pad(out, (0, t - out.shape[-1])) if out.shape[-1] < t else out[..., :t]


# ---------------------------------------------------------------- loading

def model_path(name):
    return os.path.join(SEP_DIR, SINGER_MODELS[name]["file"])


def is_installed(name):
    p = model_path(name)
    return os.path.isfile(p) and os.path.getsize(p) == SINGER_MODELS[name]["size"]


def ensure_model(name, log=print):
    """Download the model the first time it is needed (like the song-mode models)."""
    info = SINGER_MODELS[name]
    path = model_path(name)
    if is_installed(name):
        return path
    import requests
    os.makedirs(SEP_DIR, exist_ok=True)
    log("Downloading the singer separation model (%d MB, once)..." % (info["size"] >> 20))
    tmp = path + ".part"
    with requests.get(info["url"], stream=True, timeout=60) as r:
        r.raise_for_status()
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 << 20):
                f.write(chunk)
                done += len(chunk)
                print("\r  %d / %d MB" % (done >> 20, info["size"] >> 20), end="")
    print()
    if os.path.getsize(tmp) != info["size"]:
        os.remove(tmp)
        raise RuntimeError("Download of %s was incomplete - please run again." % info["file"])
    os.replace(tmp, path)
    return path


_LOADED = {}


def load_model(name, device, log=print):
    key = (name, str(device))
    if key in _LOADED:
        return _LOADED[key]
    info = SINGER_MODELS[name]
    ck = torch.load(ensure_model(name, log), map_location="cpu")
    pre = "ema_model.module."  # the checkpoints hold the training (online) and averaged (EMA)
    sd = {k[len(pre):]: v for k, v in ck.items() if k.startswith(pre)}  # weights; MedleyVox infers with EMA
    net = MedleyVoxNet(srnet=info["srnet"], above_freq=info["above_freq"])
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError("Unexpected checkpoint layout for %s: missing %s, unexpected %s"
                           % (name, missing[:5], unexpected[:5]))
    net.eval().to(device)
    _LOADED[key] = net
    return net


def unload_models():
    _LOADED.clear()


# ---------------------------------------------------------------- inference

CHUNK = int(CHUNK_S * MODEL_SR)
HOP_C = CHUNK // 2            # chunks overlap by half
MIN_SHARE = 0.12              # a split counts only if the quieter half has >= 12% of the energy
                              # (tested: one voice splits at <= 0.016, two or more at >= 0.19)
MAX_SINGERS = 4


def _net_split(net, seg, device):
    with torch.no_grad():
        y = net(torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32))[None, None].to(device))
    return y[0].float().cpu().numpy()[:, :len(seg)]


def _energy(x):
    return float(np.sum(x.astype(np.float64) ** 2))


def split_chunk(net, seg, k_max, device):
    """Split one chunk into up to k_max voices by repeatedly splitting the stream that splits
    most evenly in two. A stream holding one voice splits into "everything + nothing", so the
    loop stops by itself when no more voices are left (that gives the voice count).
    Returns a list of streams (each len(seg))."""
    total = _energy(seg) + 1e-12
    streams = [seg]
    tried = {}
    while len(streams) < k_max:
        best = None
        for i, st in enumerate(streams):
            if _energy(st) < 0.03 * total:
                continue
            key = id(st)
            if key not in tried:
                tried[key] = _net_split(net, st, device)
            a, b = tried[key]
            share = min(_energy(a), _energy(b)) / (_energy(a) + _energy(b) + 1e-12)
            if best is None or share > best[0]:
                best = (share, i, a, b)
        if best is None or best[0] < MIN_SHARE:
            break
        _, i, a, b = best
        streams = streams[:i] + [a, b] + streams[i + 1:]
    return streams


def _act(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def _median_f0(y, sr=MODEL_SR):
    import librosa
    if _energy(y) < 1e-8:
        return 0.0
    f0 = librosa.yin(y, fmin=70, fmax=1100, sr=sr, frame_length=2048, hop_length=480)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=480)[0][:len(f0)]
    v = f0[:len(rms)][rms > 0.2 * rms.max()]
    return float(np.median(v)) if len(v) else 0.0


FR = MODEL_SR // 50          # 20 ms analysis frames
FADE = MODEL_SR // 20        # 50 ms cross-fade where one chunk hands over to the next
PAUSE_FR = 8                 # >= 160 ms quiet ends a piece of singing
MIN_PIECE_FR = 12            # pieces shorter than 0.24 s are too short to recognise


class Analysis:
    """Everything the singer split knows about one backing stem (also used by the trainer).
    pieces: list of dict(c=chunk, i=stream, f0=first frame, f1=end frame (global 20 ms frames),
            raw=detector features or None, emb=embedding or None, track=track id)."""
    pass


def _frames_rms(x):
    n = len(x) // FR
    if n == 0:
        return np.zeros(0)
    return np.sqrt(np.mean(np.square(x[:n * FR].reshape(n, FR), dtype=np.float64), axis=1))


def _ownership(starts, n24, clen):
    """Each chunk is used for the stretch closest to its centre (away from its edges)."""
    centres = [s + clen / 2.0 for s in starts]
    own = []
    for c in range(len(starts)):
        o0 = 0 if c == 0 else int((centres[c - 1] + centres[c]) / 2)
        o1 = n24 if c == len(starts) - 1 else int((centres[c] + centres[c + 1]) / 2)
        own.append((o0 // FR * FR, o1 // FR * FR if c < len(starts) - 1 else n24))
    return own


def _cut_pieces(rms_streams, share_floor=0.15, rel_floor=0.08):
    """Find where each stream sings inside one chunk, and cut those stretches at pauses and at
    clear dips in loudness (a new note or a new singer usually starts after one).
    rms_streams: (k, frames). Returns list of (stream, f0, f1) in chunk-local frames."""
    k, n = rms_streams.shape
    if n == 0:
        return []
    tot = np.sqrt(np.sum(rms_streams ** 2, axis=0)) + 1e-12
    peak = rms_streams.max() + 1e-12
    out = []
    for i in range(k):
        r = rms_streams[i]
        act = (r / tot > share_floor) & (r > rel_floor * peak)
        # close short gaps
        j = 0
        runs = []
        while j < n:
            if act[j]:
                e = j
                while e < n and act[e]:
                    e += 1
                runs.append([j, e])
                j = e
            else:
                j += 1
        merged = []
        for r0, r1 in runs:
            if merged and r0 - merged[-1][1] < PAUSE_FR:
                merged[-1][1] = r1
            else:
                merged.append([r0, r1])
        for r0, r1 in merged:
            # cut at loudness dips: a local minimum well below the loudest part on both sides
            cuts = [r0]
            seg = r[r0:r1]
            for t in range(3, len(seg) - 3):
                if seg[t] <= seg[t - 1] and seg[t] <= seg[t + 1]:
                    left = seg[max(0, t - 15):t].max()
                    right = seg[t + 1:t + 16].max()
                    if seg[t] < 0.35 * min(left, right) and t + r0 - cuts[-1] >= MIN_PIECE_FR:
                        cuts.append(r0 + t)
            cuts.append(r1)
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b - a >= 3:
                    out.append((i, a, b))
    return out


def analyze(backing, n_singers, device, sr=44100, log=print, detector=None, pieces=True, chunk_feats=False):
    """Separation + voice pieces + their fingerprints (no grouping yet). pieces=False: separation only."""
    import librosa
    import singer_detect
    det = detector or singer_detect.Detector()
    net = load_model("duet", device, log)
    mono = librosa.resample(backing.mean(axis=0), orig_sr=sr, target_sr=MODEL_SR)
    n24 = len(mono) // FR * FR
    mono = mono[:n24]
    scale = max(float(np.sqrt(np.mean(mono ** 2))), 1e-6)
    x = mono / scale * 0.05
    k_max = n_singers if n_singers else MAX_SINGERS
    if n24 <= CHUNK:
        starts = [0]
    else:
        starts = list(range(0, n24 - CHUNK, HOP_C)) + [n24 - CHUNK]
    chunks, counts = [], []
    for ci, s in enumerate(starts):
        seg = x[s:s + CHUNK]
        st = split_chunk(net, seg, k_max, device)
        counts.append(sum(_energy(v) > 0.03 * (_energy(seg) + 1e-12) for v in st))
        st = sorted(st, key=_energy, reverse=True)
        while len(st) < k_max:
            st.append(np.zeros_like(st[0]))
        chunks.append(st)
        if ci % max(1, len(starts) // 10) == 0 or ci == len(starts) - 1:
            log("  separating voices: %d%%" % int(100 * (ci + 1) / len(starts)))
    unload_models()
    clen = len(chunks[0][0])
    own = _ownership(starts, n24, clen)
    want_pieces = pieces
    pieces = []
    for c, (s, (o0, o1)) in enumerate(zip(starts, own)):
        if not want_pieces:
            break
        R = np.array([_frames_rms(v[o0 - s:o1 - s]) for v in chunks[c]])
        for i, a, b in _cut_pieces(R):
            pieces.append(dict(c=c, i=i, f0=o0 // FR + a, f1=o0 // FR + b, raw=None, emb=None, mfcc=None, track=None))
    log("  %d pieces of singing found, measuring voices..." % len(pieces))
    for n_done, p in enumerate(pieces):
        if p["f1"] - p["f0"] >= MIN_PIECE_FR:
            a = chunks[p["c"]][p["i"]][p["f0"] * FR - starts[p["c"]]:p["f1"] * FR - starts[p["c"]]]
            p["raw"] = singer_detect.raw_features(a, MODEL_SR, device, log)
            if p["raw"] is not None:
                p["emb"] = det.embed(p["raw"])
            p["mfcc"] = _embed_mfcc(a)
        if n_done % max(1, len(pieces) // 10) == 0:
            log("  measuring voices: %d%%" % int(100 * (n_done + 1) / len(pieces)))
    simult = 1
    for v in sorted(set(counts), reverse=True):
        if sum(c >= v for c in counts) >= min(2, len(counts)):
            simult = v
            break
    an = Analysis()
    an.chunk_raw = an.chunk_mfcc = an.links = None
    if chunk_feats:
        # what the automatic tracker sees, kept so the trainer can replay it on your labels
        log("  measuring the voices for the tracker test...")
        an.chunk_raw = np.full((len(chunks), k_max, singer_detect.RAW_DIM), np.nan, np.float32)
        an.chunk_mfcc = np.full((len(chunks), k_max, singer_detect.MFCC_DIM), np.nan, np.float32)
        for c, st in enumerate(chunks):
            for i, v in enumerate(st):
                r = singer_detect.raw_features(v, MODEL_SR, device, log)
                if r is not None:
                    an.chunk_raw[c, i] = r
                m = _embed_mfcc(v)
                if m is not None:
                    an.chunk_mfcc[c, i] = m
        ov = min(CHUNK, n24) - HOP_C if len(starts) > 1 else 1
        an.links = np.array([np.zeros((k_max, k_max))] + chunk_links(chunks, k_max, max(1, ov))[1:])
    an.x, an.scale, an.starts, an.chunks, an.own, an.pieces = x, scale, starts, chunks, own, pieces
    an.n24, an.k_max, an.simult, an.det = n24, k_max, simult, det
    return an


def piece_audio(an, p):
    s = an.starts[p["c"]]
    return an.chunks[p["c"]][p["i"]][p["f0"] * FR - s:p["f1"] * FR - s]


def _build_tracks(an):
    """Join pieces that continue each other into tracks: the same network output going on without
    a pause (inside a chunk), or matching outputs across a chunk boundary - but only where the
    detector agrees it is still the same voice (a hand-over without a pause breaks the track)."""
    P = an.pieces
    th = float(an.det.info.get("join_threshold", 0.2)) if an.det.trained else 0.2
    by_start = {}
    for idx, p in enumerate(P):
        by_start.setdefault(p["f0"], []).append(idx)
    nxt = {}
    # cross-chunk matches at each ownership boundary
    match = {}
    for c in range(1, len(an.starts)):
        bnd = an.own[c][0]
        a0 = max(an.starts[c - 1], an.starts[c], bnd - MODEL_SR // 2)
        a1 = min(an.starts[c - 1] + len(an.chunks[c - 1][0]), an.starts[c] + len(an.chunks[c][0]), bnd + MODEL_SR // 2)
        if a1 - a0 <= FADE:
            continue
        k = len(an.chunks[c])
        M = np.zeros((k, k))
        for i in range(k):
            xa = an.chunks[c - 1][i][a0 - an.starts[c - 1]:a1 - an.starts[c - 1]]
            for j in range(k):
                ya = an.chunks[c][j][a0 - an.starts[c]:a1 - an.starts[c]]
                M[i, j] = float(np.dot(xa, ya)) / (np.sqrt(_energy(xa) * _energy(ya)) + 1e-9)
        for i in range(k):
            j = int(np.argmax(M[i]))
            if M[i, j] > 0.5 and int(np.argmax(M[:, j])) == i:
                match[(c - 1, i)] = j
    for idx, p in enumerate(P):
        for q_idx in [q for f in range(p["f1"], p["f1"] + 3) for q in by_start.get(f, [])]:
            q = P[q_idx]
            same_out = (q["c"] == p["c"] and q["i"] == p["i"]) or \
                       (q["c"] == p["c"] + 1 and match.get((p["c"], p["i"])) == q["i"])
            if not same_out:
                continue
            if p["emb"] is not None and q["emb"] is not None and float(p["emb"] @ q["emb"]) < th:
                continue  # sounds like a different singer: no link
            if idx not in nxt:
                nxt[idx] = q_idx
    has_prev = set(nxt.values())
    tracks = []
    for idx in range(len(P)):
        if idx in has_prev:
            continue
        t = [idx]
        while t[-1] in nxt and nxt[t[-1]] not in t:
            t.append(nxt[t[-1]])
        tracks.append(t)
    for tid, t in enumerate(tracks):
        for idx in t:
            P[idx]["track"] = tid
    return tracks


def group_singers(an, n_singers, log=print):
    """Group the tracks into singers. Tracks that sound at the same time are always different
    singers; otherwise the two groups that sound most alike are joined, again and again, until
    n_singers groups are left (or, with n_singers = 0, until no two groups sound alike).
    Returns (label per piece, number of singers)."""
    P = an.pieces
    tracks = _build_tracks(an)
    nF = an.n24 // FR + 1
    T = []
    for t in tracks:
        occ = np.zeros(nF, bool)
        embs, w = [], []
        for idx in t:
            occ[P[idx]["f0"]:P[idx]["f1"]] = True
            if P[idx]["emb"] is not None:
                embs.append(P[idx]["emb"] * (P[idx]["f1"] - P[idx]["f0"]))
                w.append(P[idx]["f1"] - P[idx]["f0"])
        T.append(dict(occ=occ, sum=np.sum(embs, axis=0) if embs else None, dur=int(occ.sum()), reliable=sum(w)))
    big = [ti for ti, t in enumerate(T) if t["sum"] is not None and t["reliable"] >= 2 * MIN_PIECE_FR]
    small = [ti for ti in range(len(T)) if ti not in big]
    clusters = [dict(members=[ti], occ=T[ti]["occ"].copy(), sum=T[ti]["sum"].copy()) for ti in big]
    th = float(an.det.info.get("group_threshold", 0.3)) if an.det.trained else 0.3
    target = n_singers if n_singers else 1

    def sim(a, b):
        ea = a["sum"] / (np.linalg.norm(a["sum"]) + 1e-9)
        eb = b["sum"] / (np.linalg.norm(b["sum"]) + 1e-9)
        return float(ea @ eb)

    while len(clusters) > target:
        best = None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                overlap = int(np.sum(clusters[a]["occ"] & clusters[b]["occ"]))
                if overlap > 5:          # sing together for > 0.1 s: different singers
                    continue
                s_ab = sim(clusters[a], clusters[b])
                if best is None or s_ab > best[0]:
                    best = (s_ab, a, b)
        if best is None:
            if not n_singers:
                break
            # more voices at once than singers asked for: join the most alike anyway
            best = max(((sim(clusters[a], clusters[b]), a, b) for a in range(len(clusters))
                        for b in range(a + 1, len(clusters))), key=lambda v: v[0])
        if not n_singers and best[0] < th:
            break
        _, a, b = best
        clusters[a]["members"] += clusters[b]["members"]
        clusters[a]["occ"] |= clusters[b]["occ"]
        clusters[a]["sum"] = clusters[a]["sum"] + clusters[b]["sum"]
        del clusters[b]
    if not clusters:
        clusters = [dict(members=[], occ=np.zeros(nF, bool), sum=np.zeros(singer_detect_dim(an)))]
    k = len(clusters)
    if n_singers and k < n_singers:
        k = n_singers
    tlabel = {}
    for ci, cl in enumerate(clusters):
        for ti in cl["members"]:
            tlabel[ti] = ci
    # short / unmeasurable tracks: the most alike group they don't clash with (else the same output's group)
    for ti in small:
        cand = []
        for ci, cl in enumerate(clusters):
            clash = int(np.sum(cl["occ"] & T[ti]["occ"]))
            s_ = sim(cl, dict(sum=T[ti]["sum"])) if T[ti]["sum"] is not None else 0.0
            cand.append((clash > 2, -s_, ci))
        tlabel[ti] = min(cand)[2] if cand else 0
    labels = [tlabel.get(p["track"], 0) for p in P]
    return labels, k


def singer_detect_dim(an):
    p = next((p for p in an.pieces if p["emb"] is not None), None)
    return len(p["emb"]) if p is not None else 64


def build_layers(an, labels, k):
    """Each singer's layer: every piece of singing goes to its singer; the quiet in-between of a
    network output goes to the singer of the nearest piece on that output. Chunks hand over with
    50 ms cross-fades. Returns k mono 24 kHz layers (scaled back to the input level)."""
    out = np.zeros((k, an.n24), np.float32)
    nfr = an.n24 // FR
    for c, (s, (o0, o1)) in enumerate(zip(an.starts, an.own)):
        e0 = max(s, o0 - FADE)
        e1 = min(s + len(an.chunks[c][0]), o1 + FADE, an.n24)
        w = np.ones(e1 - e0, np.float32)
        if c > 0 and e0 < o0:
            w[:2 * (o0 - e0)] = np.minimum(w[:2 * (o0 - e0)], np.linspace(0, 1, 2 * (o0 - e0)))
        if c < len(an.starts) - 1 and e1 > o1:
            w[-2 * (e1 - o1):] = np.minimum(w[-2 * (e1 - o1):], np.linspace(1, 0, 2 * (e1 - o1)))
        f_lo, f_hi = e0 // FR, min(nfr, (e1 + FR - 1) // FR)
        for i in range(len(an.chunks[c])):
            mine = [(p["f0"], p["f1"], labels[j]) for j, p in enumerate(an.pieces) if p["c"] == c and p["i"] == i]
            lab = np.zeros(f_hi - f_lo, np.int64)
            if mine:
                centres = np.array([(a + b) / 2.0 for a, b, _ in mine])
                for fi in range(f_lo, f_hi):
                    inside = [l for a, b, l in mine if a <= fi < b]
                    lab[fi - f_lo] = inside[0] if inside else mine[int(np.argmin(np.abs(centres - fi)))][2]
            else:
                lab[:] = min(i, k - 1)
            onehot = np.zeros((k, len(lab)), np.float32)
            onehot[np.minimum(lab, k - 1), np.arange(len(lab))] = 1
            t = np.arange(e0, e1)
            pos = (t - f_lo * FR) / FR - 0.5
            for sl in range(k):
                m = np.interp(pos, np.arange(len(lab)), onehot[sl])
                out[sl, e0:e1] += an.chunks[c][i][e0 - s:e1 - s] * w * m
    return [v * an.scale / 0.05 for v in out]


def _embed_mfcc(y, sr=MODEL_SR):
    """Voice "fingerprint" of one stream: statistics of its MFCCs over the frames where it sings
    (timbre + register). None when the stream is (nearly) silent."""
    import librosa
    if len(y) < 4096:
        return None
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=240)[0]
    act = rms > max(0.1 * rms.max(), 1e-4)
    if act.sum() < 25:
        return None
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=25, n_fft=1024, hop_length=240)[1:, :len(act)][:, act]
    return np.concatenate([m.mean(1), m.std(1)])


def chunk_links(chunks, k, overlap):
    """link[c][i][j] = normalized correlation between stream i of chunk c-1 and stream j of chunk c
    over the samples the two chunks share."""
    link = [None]
    for c in range(1, len(chunks)):
        p, q = chunks[c - 1], chunks[c]
        M = np.zeros((k, k))
        for i in range(k):
            a = p[i][-overlap:]
            for j in range(k):
                b = q[j][:overlap]
                den = np.sqrt(_energy(a) * _energy(b)) + 1e-9
                M[i, j] = float(np.dot(a, b)) / den
        link.append(M)
    return link


def _assign_chunks(chunks, embs, k, overlap, iters=5, w_link=1.0, link=None):
    """Give every stream of every chunk a singer slot so each singer keeps their slot all song long.
    Two kinds of evidence: how much a stream's fingerprint matches each singer's average
    fingerprint, and how well it lines up with the neighbouring chunk's slot over their overlap.
    Solved exactly per pass with Viterbi over the slot permutations of each chunk."""
    import itertools
    perms = list(itertools.permutations(range(k)))
    n_ch = len(chunks)
    act = [v for e in embs for v in e if v is not None]
    if not act:
        return [tuple(range(k))] * n_ch
    A = np.array(act)
    mu, sd = A.mean(0), A.std(0) + 1e-6

    def nz(v):
        if v is None:
            return None
        v = (v - mu) / sd
        return v / (np.linalg.norm(v) + 1e-9)
    E = [[nz(v) for v in e] for e in embs]

    # pairwise evidence from the overlap between neighbouring chunks
    if link is None:
        link = chunk_links(chunks, k, overlap)

    # start: centroids from the chunk with the most distinct voices
    start = max(range(n_ch), key=lambda c: sum(v is not None for v in E[c]))
    cent = [E[start][i] if E[start][i] is not None else None for i in range(k)]
    order = None
    for _ in range(iters):
        def unary(c, perm):  # perm[i] = slot of stream i
            s = 0.0
            for i, slot in enumerate(perm):
                if E[c][i] is not None and cent[slot] is not None:
                    s += float(E[c][i] @ cent[slot])
            return s
        score = [unary(0, p) for p in perms]
        back = []
        for c in range(1, n_ch):
            M = link[c]
            new, bk = [], []
            for p in perms:
                u = unary(c, p)
                best, arg = -1e18, 0
                for pi, pp in enumerate(perms):
                    # streams i (prev) and j (cur) in the same slot should line up
                    inv = {slot: i for i, slot in enumerate(pp)}
                    l = sum(M[inv[p[j]], j] for j in range(k))
                    v = score[pi] + w_link * l
                    if v > best:
                        best, arg = v, pi
                new.append(best + u)
                bk.append(arg)
            score, back = new, back + [bk]
        idx = int(np.argmax(score))
        path = [idx]
        for bk in reversed(back):
            idx = bk[idx]
            path.append(idx)
        order = [perms[i] for i in reversed(path)]
        # update centroids
        newc = []
        for slot in range(k):
            vs = [E[c][i] for c in range(n_ch) for i, s in enumerate(order[c]) if s == slot and E[c][i] is not None]
            if vs:
                m = np.mean(vs, axis=0)
                newc.append(m / (np.linalg.norm(m) + 1e-9))
            else:
                newc.append(cent[slot])
        cent = newc
    return order


def _count_singers(embs, simult):
    """Auto mode: at least as many singers as ever sing at once; one more only when the
    fingerprints clearly fall into more groups (e.g. a male and a female backing singer taking turns)."""
    k = max(1, simult)
    vs = [v for e in embs for v in e if v is not None]
    if len(vs) < 4 or k >= MAX_SINGERS:
        return k
    A = np.array(vs)
    A = (A - A.mean(0)) / (A.std(0) + 1e-6)
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    best = k
    for kk in range(max(2, k), MAX_SINGERS + 1):
        if kk > len(A) - 1:
            break
        lab = KMeans(kk, n_init=10, random_state=0).fit_predict(A)
        if min(np.bincount(lab)) < max(2, 0.1 * len(A)):
            break
        if silhouette_score(A, lab, metric="cosine") > 0.30 and kk > best:
            best = kk
        else:
            break
    return best




AUTO_FINGERPRINT = None     # tests only: force "mfcc" or "detector"
# Without your labels the built-in MFCC fingerprint is used: on the VocalSet tests it tracked better
# than the detector pre-trained on VocalSet. The trainer switches this to the detector only once a
# detector trained on your songs tells singers apart better than the MFCC fingerprint on songs it
# did not train on (det.info["use_for_auto"]).


def _fingerprint_fn(kind, device, det):
    if kind == "detector":
        import singer_detect

        def fp(y):
            r = singer_detect.raw_features(y, MODEL_SR, device)
            return None if r is None else det.embed(r)
        return fp
    return _embed_mfcc


def auto_split_chunks(an, n_singers, device, fingerprint=None):
    """Automatic singer tracking without your labels: each chunk's voices are matched to singer
    slots by fingerprint plus how well neighbouring chunks line up over their overlap (Viterbi)."""
    kind = fingerprint or AUTO_FINGERPRINT or (
        "detector" if an.det.trained and bool(an.det.info.get("use_for_auto", False)) else "mfcc")
    fp = _fingerprint_fn(kind, device, an.det)
    chunks = [list(st) for st in an.chunks]
    starts, n24, x = an.starts, an.n24, an.x
    embs = [[fp(v) for v in st] for st in chunks]
    k = n_singers if n_singers else _count_singers(embs, an.simult)
    k = max(1, min(k, MAX_SINGERS))
    for c, st in enumerate(chunks):
        st = sorted(st, key=_energy, reverse=True)
        while len(st) > k:                      # merge the quietest into the closest-sounding one
            q = st.pop()
            eq = fp(q)
            j = len(st) - 1
            if eq is not None:
                sims = []
                for v in st:
                    ev = fp(v)
                    sims.append(-1e9 if ev is None else float(np.dot(eq, ev) / (np.linalg.norm(eq) * np.linalg.norm(ev) + 1e-9)))
                j = int(np.argmax(sims))
            st[j] = st[j] + q
        while len(st) < k:
            st.append(np.zeros_like(st[0]))
        chunks[c] = st
        embs[c] = [fp(v) for v in st]
    if k == 1:
        return [x * an.scale / 0.05], 1
    ov = min(CHUNK, n24) - HOP_C if len(starts) > 1 else 1
    order = _assign_chunks(chunks, embs, k, max(1, ov))
    layers24 = np.zeros((k, n24), np.float32)
    wsum = np.zeros(n24, np.float32)
    win = np.hanning(min(CHUNK, n24) + 2)[1:-1].astype(np.float32) + 1e-3
    for c, s0 in enumerate(starts):
        ln = min(len(chunks[c][0]), n24 - s0)
        for i, slot in enumerate(order[c]):
            layers24[slot, s0:s0 + ln] += chunks[c][i][:ln] * win[:ln]
        wsum[s0:s0 + ln] += win[:ln]
    layers24 /= np.maximum(wsum, 1e-8)
    return [v * an.scale / 0.05 for v in layers24], k


def tracking_score(song, kind, det=None):
    """Replay the automatic tracker on a labelled song (from its saved chunk features) and measure
    how much of your checked singing lands on the right singer (best match of singer numbers).
    kind: "mfcc" (built-in fingerprint) or "detector" (det). None when the song has no chunk data."""
    import itertools
    if "chunk_mfcc" not in song or song["chunk_mfcc"].ndim != 3:
        return None
    C, k, _ = song["chunk_mfcc"].shape
    if kind == "detector":
        embs = [[None if np.isnan(song["chunk_raw"][c, i]).any() else det.embed(song["chunk_raw"][c, i])
                 for i in range(k)] for c in range(C)]
    else:
        embs = [[None if np.isnan(song["chunk_mfcc"][c, i]).any() else song["chunk_mfcc"][c, i]
                 for i in range(k)] for c in range(C)]
    link = [None] + [song["links"][c] for c in range(1, C)]
    order = _assign_chunks([None] * C, embs, k, 1, link=link)
    ok = song["checked"] & (song["labels"] >= 0)
    if not ok.any():
        return None
    dur = (song["f1"] - song["f0"])[ok]
    slot = np.array([order[c][i] for c, i in zip(song["c"][ok], song["i"][ok])])
    lab = song["labels"][ok]
    nl = int(lab.max()) + 1
    best = 0.0
    for perm in itertools.permutations(range(max(k, nl)), nl):
        hit = sum(d for d, s_, l in zip(dur, slot, lab) if s_ == perm[l])
        best = max(best, hit)
    return best / float(dur.sum())


ORACLE = None   # tests only: function(an, k) -> labels per piece, to measure the best possible


def labels_from_user(an, saved):
    """Your labels from the trainer for this exact song: each piece takes the label of the saved
    piece it overlaps most (same separation, so the pieces normally match one to one). Pieces
    you marked "not sure", or that match nothing, go to the singer they sound most like."""
    P = an.pieces
    f0s, f1s, labs = saved["f0"], saved["f1"], saved["labels"]
    labels = [None] * len(P)
    for j, p in enumerate(P):
        ov = np.minimum(f1s, p["f1"]) - np.maximum(f0s, p["f0"])
        same_out = (saved["c"] == p["c"]) & (saved["i"] == p["i"])
        score = ov + 1000 * same_out * (ov > 0)
        m = int(np.argmax(score))
        if ov[m] > 0.5 * (p["f1"] - p["f0"]) and labs[m] >= 0:
            labels[j] = int(labs[m])
    used = sorted(set(l for l in labels if l is not None))
    remap = {l: n for n, l in enumerate(used)}
    labels = [remap[l] if l is not None else None for l in labels]
    k = max(1, len(used))
    cents = []
    for sl in range(k):
        vs = [P[j]["emb"] for j in range(len(P)) if labels[j] == sl and P[j]["emb"] is not None]
        cents.append(np.mean(vs, axis=0) if vs else None)
    for j, p in enumerate(P):
        if labels[j] is None:
            sims = [(-1e9 if c is None or p["emb"] is None else float(p["emb"] @ c), sl) for sl, c in enumerate(cents)]
            labels[j] = max(sims)[1] if sims else 0
    return labels, k


def split_singers(backing, n_singers, device, sr=44100, log=print, label_key=None):
    """Split a backing-vocal stem into one layer per singer.

    backing   : (2, n) float32 at sr (stereo backing stem from the karaoke split)
    n_singers : how many backing singers there are, or 0 = detect
    Returns (layers, info): layers is a list of (2, n) stereo layers at sr that add up exactly to
    `backing` (each keeps its original left/right placement and full bandwidth), ordered from the
    highest voice to the lowest; info has the median pitch of each layer and the count found."""
    import singer_detect
    saved = singer_detect.find_song_labels(label_key) if label_key else None
    if saved is not None and int(saved["n_singers"]) != int(n_singers):
        saved = None if n_singers else saved   # labels were made for another singer count
    use_pieces = saved is not None or ORACLE is not None
    an = analyze(backing, int(saved["n_singers"]) if saved is not None else n_singers, device, sr, log,
                 pieces=use_pieces)
    if saved is not None:
        log("  using your singer labels for this song (from the singer trainer)")
        labels, k = labels_from_user(an, saved)
        k = max(1, min(k, MAX_SINGERS))
        layers24 = build_layers(an, labels, k)
    elif ORACLE is not None:
        k = n_singers
        layers24 = build_layers(an, ORACLE(an, n_singers), k)
    else:
        log("  following each singer through the song...")
        layers24, k = auto_split_chunks(an, n_singers, device)
    f0s = [_median_f0(v / (an.scale / 0.05)) for v in layers24]
    idx = sorted(range(k), key=lambda i: -f0s[i])
    layers24 = [layers24[i] for i in idx]
    f0s = [f0s[i] for i in idx]
    singer_detect.unload()
    layers = soft_masks_apply(backing, layers24, sr)
    return layers, {"count": k, "median_hz": f0s, "max_simultaneous": an.simult}


def soft_masks_apply(backing, layers24, sr):
    """Turn the 24 kHz mono singer estimates into full-band stereo layers of the original backing:
    each time-frequency point of the original is shared between the singers in proportion to
    their estimated power (above 12 kHz, where the estimates have no content, each frame uses the
    shares of the 4-12 kHz band). The layers add up to the original exactly."""
    import librosa
    k = len(layers24)
    if k == 1:
        return [backing.copy()]
    n = backing.shape[-1]
    nfft, hop = 2048, 512
    P = []
    for v in layers24:
        u = librosa.resample(np.asarray(v, np.float32), orig_sr=MODEL_SR, target_sr=sr)
        u = np.pad(u, (0, max(0, n - len(u))))[:n]
        S = librosa.stft(u, n_fft=nfft, hop_length=hop)
        P.append(np.abs(S) ** 2)
    P = np.array(P) + 1e-10
    freqs = librosa.fft_frequencies(sr=sr, n_fft=nfft)
    band = (freqs >= 4000) & (freqs < 11500)
    hi = freqs >= 11500
    Pb = P[:, band, :].sum(axis=1, keepdims=True)
    P[:, hi, :] = Pb
    M = P / P.sum(axis=0, keepdims=True)
    out = [np.zeros_like(backing) for _ in range(k)]
    for ch in range(backing.shape[0]):
        X = librosa.stft(backing[ch], n_fft=nfft, hop_length=hop)
        T = min(X.shape[1], M.shape[2])
        for i in range(k):
            Y = X.copy()
            Y[:, :T] *= M[i][:, :T]
            out[i][ch] = librosa.istft(Y, hop_length=hop, length=n)
    # make the layers add up to the original exactly (istft rounding)
    resid = backing - sum(out)
    out[0] = out[0] + resid
    return [o.astype(np.float32) for o in out]
