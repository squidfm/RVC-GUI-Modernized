"""Separate individual singers inside a backing-vocal stem.

The karaoke model (roformer_sep) splits the song's vocals into the lead and "everything else".
When "everything else" holds several backing singers, this module splits it further so each
singer can get their own voice model. The lead is never touched here.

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


def _embed(y, sr=MODEL_SR):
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


def _median_f0(y, sr=MODEL_SR):
    import librosa
    if _energy(y) < 1e-8:
        return 0.0
    f0 = librosa.yin(y, fmin=70, fmax=1100, sr=sr, frame_length=2048, hop_length=480)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=480)[0][:len(f0)]
    v = f0[:len(rms)][rms > 0.2 * rms.max()]
    return float(np.median(v)) if len(v) else 0.0


def _assign(chunks, embs, k, overlap, iters=5, w_link=1.0):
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

    # pairwise evidence from the overlap: corr[c][i][j] = normalized correlation between
    # stream i of chunk c-1 and stream j of chunk c over their shared samples
    link = [None]
    for c in range(1, n_ch):
        p, q = chunks[c - 1], chunks[c]
        M = np.zeros((k, k))
        for i in range(k):
            a = p[i][-overlap:]
            for j in range(k):
                b = q[j][:overlap]
                den = np.sqrt(_energy(a) * _energy(b)) + 1e-9
                M[i, j] = float(np.dot(a, b)) / den
        link.append(M)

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


def split_singers(backing, n_singers, device, sr=44100, log=print):
    """Split a backing-vocal stem into one layer per singer.

    backing   : (2, n) float32 at sr (stereo backing stem from the karaoke split)
    n_singers : how many backing singers there are, or 0 = detect
    Returns (layers, info): layers is a list of (2, n) stereo layers at sr that add up exactly to
    `backing` (each keeps its original left/right placement and full bandwidth), ordered from the
    highest voice to the lowest; info has the median pitch of each layer and the count found."""
    import librosa
    net = load_model("duet", device, log)
    mono = librosa.resample(backing.mean(axis=0), orig_sr=sr, target_sr=MODEL_SR)
    n24 = len(mono)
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
        chunks.append(st)
        if ci % max(1, len(starts) // 10) == 0 or ci == len(starts) - 1:
            log("  finding singers: %d%%" % int(100 * (ci + 1) / len(starts)))
    # most voices heard at once - in at least two chunks (or the only chunk), so a single
    # odd split doesn't add a singer
    simult = 1
    for v in sorted(set(counts), reverse=True):
        if sum(c >= v for c in counts) >= min(2, len(counts)):
            simult = v
            break
    embs = [[_embed(v) for v in st] for st in chunks]
    k = n_singers if n_singers else _count_singers(embs, simult)
    k = max(1, min(k, MAX_SINGERS))
    # every chunk gets exactly k streams (quiet ones are padded with silence / merged)
    for c, st in enumerate(chunks):
        st = sorted(st, key=_energy, reverse=True)
        while len(st) > k:                      # merge the quietest into the closest-sounding one
            q = st.pop()
            eq = _embed(q)
            j = len(st) - 1
            if eq is not None:
                sims = []
                for v in st:
                    ev = _embed(v)
                    sims.append(-1e9 if ev is None else float(np.dot(eq, ev) / (np.linalg.norm(eq) * np.linalg.norm(ev) + 1e-9)))
                j = int(np.argmax(sims))
            st[j] = st[j] + q
        while len(st) < k:
            st.append(np.zeros_like(st[0]))
        chunks[c] = st
        embs[c] = [_embed(v) for v in st]
    if k == 1:
        layers24 = [x]
    else:
        ov = min(CHUNK, n24) - HOP_C if len(starts) > 1 else 1
        order = _assign(chunks, embs, k, max(1, ov))
        layers24 = np.zeros((k, n24), np.float32)
        wsum = np.zeros(n24, np.float32)
        win = np.hanning(min(CHUNK, n24) + 2)[1:-1].astype(np.float32) + 1e-3
        for c, s in enumerate(starts):
            ln = len(chunks[c][0])
            for i, slot in enumerate(order[c]):
                layers24[slot, s:s + ln] += chunks[c][i] * win[:ln]
            wsum[s:s + ln] += win[:ln]
        layers24 /= np.maximum(wsum, 1e-8)
        layers24 = list(layers24)
    # highest voice first
    f0s = [_median_f0(v) for v in layers24]
    idx = sorted(range(k), key=lambda i: -f0s[i])
    layers24 = [layers24[i] for i in idx]
    f0s = [f0s[i] for i in idx]
    layers = soft_masks_apply(backing, [v * scale / 0.05 for v in layers24], sr)
    return layers, {"count": k, "median_hz": f0s, "max_simultaneous": simult}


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
