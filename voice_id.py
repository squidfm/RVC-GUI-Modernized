"""Voice fingerprints for telling backing singers apart: a speaker-recognition network.

Uses SpeechBrain's ECAPA-TDNN speaker embedding (speechbrain/spkrec-ecapa-voxceleb on Hugging Face,
Apache 2.0, trained to recognise speakers whatever they say). The network and its filterbank
front end are an inference-only re-implementation of speechbrain.lobes.models.ECAPA_TDNN and
speechbrain.lobes.features.Fbank (Apache 2.0); parameter names match the checkpoint.

Why a trained network: a hand-made fingerprint (MFCC statistics) mostly measures register, so a
singer who jumps an octave looks like somebody else. Tested on VocalSet singers (each singer
learned in one register, recognised in the other, >= 9 semitones apart) - see singer_sep.py.
"""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
SEP_DIR = os.path.join(HERE, "models_sep")
ECAPA = {
    "url": "https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/resolve/main/embedding_model.ckpt",
    "file": "ecapa_voxceleb_embedding_model.ckpt",
    "size": 83316686,
}
SR = 16000


# ---------------------------------------------------------------- front end (SpeechBrain Fbank, 80 mels)

def _fbank_matrix(n_mels=80, n_fft=400, sr=SR):
    to_mel = lambda hz: 2595 * math.log10(1 + hz / 700)
    mel = torch.linspace(to_mel(0), to_mel(sr // 2), n_mels + 2)
    hz = 700 * (10 ** (mel / 2595) - 1)
    band = (hz[1:] - hz[:-1])[:-1]
    f_c = hz[1:-1]
    freqs = torch.linspace(0, sr // 2, n_fft // 2 + 1)
    slope = (freqs.repeat(n_mels, 1) - f_c.unsqueeze(1)) / band.unsqueeze(1)
    return torch.clamp(torch.min(slope + 1.0, -slope + 1.0), min=0).t()  # (freq, mels)


_FB = None
_WIN = None


def fbank(wav):
    """wav (b, t) at 16 kHz -> (b, frames, 80) log-mel features, mean-normalized per utterance."""
    global _FB, _WIN
    if _FB is None:
        _FB = _fbank_matrix()
        _WIN = torch.hamming_window(400)
    st = torch.stft(wav, 400, 160, 400, window=_WIN.to(wav.device), center=True, pad_mode="constant",
                    normalized=False, onesided=True, return_complex=True)
    mag = torch.view_as_real(st).pow(2).sum(-1).transpose(1, 2)     # (b, frames, freq) power
    fb = torch.matmul(mag, _FB.to(wav.device))
    db = 10 * torch.log10(torch.clamp(fb, min=1e-10))
    db = torch.max(db, (db.amax(dim=(-2, -1)) - 80.0).view(-1, 1, 1))  # top_db 80
    return db - db.mean(dim=1, keepdim=True)                          # sentence mean norm, no std norm


# ---------------------------------------------------------------- ECAPA-TDNN

class _Conv(nn.Module):
    """speechbrain Conv1d: 'same' reflect padding."""

    def __init__(self, cin, cout, k, d=1, groups=1):
        super().__init__()
        self.pad = d * (k - 1) // 2
        self.conv = nn.Conv1d(cin, cout, k, dilation=d, groups=groups)

    def forward(self, x):
        if self.pad:
            x = F.pad(x, (self.pad, self.pad), mode="reflect")
        return self.conv(x)


class _BN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = nn.BatchNorm1d(c, eps=1e-5)

    def forward(self, x):
        return self.norm(x)


class TDNNBlock(nn.Module):
    def __init__(self, cin, cout, k, d, groups=1):
        super().__init__()
        self.conv = _Conv(cin, cout, k, d, groups)
        self.norm = _BN(cout)

    def forward(self, x):
        return self.norm(F.relu(self.conv(x)))


class Res2NetBlock(nn.Module):
    def __init__(self, c, scale=8, k=3, d=1):
        super().__init__()
        self.scale = scale
        self.blocks = nn.ModuleList([TDNNBlock(c // scale, c // scale, k, d) for _ in range(scale - 1)])

    def forward(self, x):
        y = []
        for i, xi in enumerate(torch.chunk(x, self.scale, dim=1)):
            if i == 0:
                yi = xi
            elif i == 1:
                yi = self.blocks[0](xi)
            else:
                yi = self.blocks[i - 1](xi + yi)
            y.append(yi)
        return torch.cat(y, dim=1)


class SEBlock(nn.Module):
    def __init__(self, c, se=128):
        super().__init__()
        self.conv1 = _Conv(c, se, 1)
        self.conv2 = _Conv(se, c, 1)

    def forward(self, x):
        s = x.mean(dim=2, keepdim=True)
        return torch.sigmoid(self.conv2(F.relu(self.conv1(s)))) * x


class SERes2NetBlock(nn.Module):
    def __init__(self, c, k, d):
        super().__init__()
        self.tdnn1 = TDNNBlock(c, c, 1, 1)
        self.res2net_block = Res2NetBlock(c, 8, k, d)
        self.tdnn2 = TDNNBlock(c, c, 1, 1)
        self.se_block = SEBlock(c)

    def forward(self, x):
        return self.se_block(self.tdnn2(self.res2net_block(self.tdnn1(x)))) + x


class ASP(nn.Module):
    def __init__(self, c, att=128):
        super().__init__()
        self.tdnn = TDNNBlock(c * 3, att, 1, 1)
        self.conv = _Conv(att, c, 1)

    @staticmethod
    def _stats(x, m):
        mean = (m * x).sum(2)
        std = torch.sqrt((m * (x - mean.unsqueeze(2)).pow(2)).sum(2).clamp(1e-12))
        return mean, std

    def forward(self, x):
        L = x.shape[-1]
        mean, std = self._stats(x, torch.full_like(x[:, :1], 1.0 / L))
        attn = torch.cat([x, mean.unsqueeze(2).repeat(1, 1, L), std.unsqueeze(2).repeat(1, 1, L)], dim=1)
        attn = F.softmax(self.conv(torch.tanh(self.tdnn(attn))), dim=2)
        mean, std = self._stats(x, attn)
        return torch.cat((mean, std), dim=1).unsqueeze(2)


class ECAPA_TDNN(nn.Module):
    def __init__(self, n_mels=80, ch=(1024, 1024, 1024, 1024, 3072), ks=(5, 3, 3, 3, 1), dil=(1, 2, 3, 4, 1)):
        super().__init__()
        self.blocks = nn.ModuleList([TDNNBlock(n_mels, ch[0], ks[0], dil[0])] +
                                    [SERes2NetBlock(ch[i], ks[i], dil[i]) for i in range(1, 4)])
        self.mfa = TDNNBlock(ch[1] * 3, ch[4], ks[4], dil[4])
        self.asp = ASP(ch[4])
        self.asp_bn = _BN(ch[4] * 2)
        self.fc = nn.Module()
        self.fc.conv = nn.Conv1d(ch[4] * 2, 192, 1)

    def forward(self, feats):  # (b, frames, 80) -> (b, 192)
        x = feats.transpose(1, 2)
        xl = []
        for layer in self.blocks:
            x = layer(x)
            xl.append(x)
        x = self.mfa(torch.cat(xl[1:], dim=1))
        x = self.asp_bn(self.asp(x))
        return self.fc.conv(x).squeeze(2)


# ---------------------------------------------------------------- loading / use

def model_path():
    return os.path.join(SEP_DIR, ECAPA["file"])


def is_installed():
    p = model_path()
    return os.path.isfile(p) and os.path.getsize(p) == ECAPA["size"]


def ensure_model(log=print):
    p = model_path()
    if is_installed():
        return p
    import requests
    os.makedirs(SEP_DIR, exist_ok=True)
    log("Downloading the voice recognition model (%d MB, once)..." % (ECAPA["size"] >> 20))
    tmp = p + ".part"
    with requests.get(ECAPA["url"], stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 << 20):
                f.write(chunk)
    if os.path.getsize(tmp) != ECAPA["size"]:
        os.remove(tmp)
        raise RuntimeError("Download of %s was incomplete - please run again." % ECAPA["file"])
    os.replace(tmp, p)
    return p


_NET = {}


def load(device, log=print):
    key = str(device)
    if key not in _NET:
        net = ECAPA_TDNN()
        sd = torch.load(ensure_model(log), map_location="cpu")
        net.load_state_dict(sd, strict=True)
        _NET.clear()
        _NET[key] = net.eval().to(device)
    return _NET[key]


def unload():
    _NET.clear()


def embed(y, sr, device="cpu", log=print):
    """Speaker embedding (192 values, unit length) of the voiced part of a mono signal, or None
    when there is too little voice in it."""
    import librosa
    y = np.asarray(y, np.float32)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    # keep only the frames where someone sings (pauses and bleed carry no identity)
    hop = 160
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=hop, center=True)[0]
    if rms.max() <= 1e-5:
        return None
    act = rms > 0.1 * rms.max()
    if act.sum() < 50:  # < 0.5 s of voice
        return None
    idx = np.repeat(act, hop)[:len(y)]
    y = y[:len(idx)][idx]
    net = load(device, log)
    with torch.no_grad():
        e = net(fbank(torch.from_numpy(y)[None].to(device)))[0].float().cpu().numpy()
    return e / (np.linalg.norm(e) + 1e-9)
