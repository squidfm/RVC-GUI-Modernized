"""Singer detection: tells whether two pieces of separated singing are the same singer.

Used by singer_sep.py to keep each backing singer on their own layer, and trained with
singer_trainer.py (Singer-Trainer.bat) from your own "which singer is this?" answers.

Each piece of singing is described by
  - a pitch-independent spectral-envelope fingerprint (vocal tract shape, see envelope_cepstrum),
  - a singer-identity embedding from Torres, Lattner & Richard, "Singer Identity Representation
    Learning using Self-Supervised Techniques" (ISMIR 2023), BernardoTorres/singer-identity on
    Hugging Face, model "contrastive-vc" (MIT licence), trained to ignore pitch and lyrics,
  - the median pitch (so the detector can learn how much register should count - often not much).
A small learned projection (the "head", detector/singer_detector.npz) maps these to a 64-value
voice embedding where the same singer lands close together, whatever note they sing.
The head is pre-trained on VocalSet singers and refined by your labels in the trainer.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEP_DIR = os.path.join(HERE, "models_sep")
HEAD_PATH = os.path.join(HERE, "detector", "singer_detector.npz")
SID = {
    "url": "https://huggingface.co/BernardoTorres/singer-identity/resolve/main/contrastive-vc/model.ts",
    "file": "singer_identity_contrastive_vc.ts",
    "size": 38969566,
}
FEAT_SR = 24000
EMB_DIM = 64


# ---------------------------------------------------------------- raw features

_MELFB = None


def envelope_cepstrum(y, sr=FEAT_SR):
    """Per-frame mel cepstrum of the spectral envelope, smoothed over one harmonic spacing so it
    does not depend on the note being sung. Returns (20, frames) over the sung frames, or None."""
    import librosa
    import scipy.fftpack
    global _MELFB
    if len(y) < 4096 or float(np.sum(np.square(y, dtype=np.float64))) < 1e-8:
        return None
    if _MELFB is None:
        _MELFB = librosa.filters.mel(sr=sr, n_fft=2048, n_mels=48, fmin=60, fmax=11000)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=240)) ** 2
    f0 = librosa.yin(y, fmin=70, fmax=1100, sr=sr, frame_length=2048, hop_length=240)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=240)[0]
    T = min(S.shape[1], len(f0), len(rms))
    S, f0, rms = S[:, :T], f0[:T], rms[:T]
    act = rms > max(0.1 * rms.max(), 1e-4)
    if act.sum() < 25:
        return None
    S, f0 = S[:, act].astype(np.float64), f0[act]
    nb = S.shape[0]
    w = np.maximum(1, np.round(f0 / (sr / 2048.0))).astype(int)
    c = np.vstack([np.zeros((1, S.shape[1])), np.cumsum(S, axis=0)])
    k = np.arange(nb)[:, None]
    lo = np.clip(k - w[None, :] // 2, 0, nb)
    hi = np.clip(lo + w[None, :], 0, nb)
    cols = np.arange(S.shape[1])[None, :]
    env = (c[hi, cols] - c[lo, cols]) / np.maximum(hi - lo, 1)
    L = np.log(_MELFB @ env + 1e-10)
    return scipy.fftpack.dct(L, axis=0, norm="ortho")[1:21], f0


def sid_model_path():
    return os.path.join(SEP_DIR, SID["file"])


def sid_installed():
    p = sid_model_path()
    return os.path.isfile(p) and os.path.getsize(p) == SID["size"]


def ensure_sid(log=print):
    p = sid_model_path()
    if sid_installed():
        return p
    import requests
    os.makedirs(SEP_DIR, exist_ok=True)
    log("Downloading the singer identity model (%d MB, once)..." % (SID["size"] >> 20))
    tmp = p + ".part"
    with requests.get(SID["url"], stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 << 20):
                f.write(chunk)
    if os.path.getsize(tmp) != SID["size"]:
        os.remove(tmp)
        raise RuntimeError("Download of %s was incomplete - please run again." % SID["file"])
    os.replace(tmp, p)
    return p


_SID = {}


def _sid(device, log=print):
    import torch
    key = str(device)
    if key not in _SID:
        _SID.clear()
        m = torch.jit.load(ensure_sid(log), map_location=device)
        m.eval()
        _SID[key] = m
    return _SID[key]


def unload():
    _SID.clear()


RAW_DIM = 20 + 20 + 1000 + 2


def raw_features(y, sr=FEAT_SR, device="cpu", log=print):
    """Raw description of one piece of singing (mono). None when there is too little voice."""
    import librosa
    import torch
    y = np.asarray(y, np.float32)
    if sr != FEAT_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=FEAT_SR)
    r = envelope_cepstrum(y)
    if r is None:
        return None
    C, f0 = r
    # singer-identity embedding on the sung part only, at 44.1 kHz, fixed level
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    act = rms > 0.1 * rms.max()
    idx = np.repeat(act, 256)[:len(y)]
    v = y[:len(idx)][idx]
    v = librosa.resample(v, orig_sr=FEAT_SR, target_sr=44100)
    v = v / (np.sqrt(np.mean(v ** 2)) + 1e-9) * 0.05
    with torch.no_grad():
        e = _sid(device, log)(torch.from_numpy(v)[None].to(device))[0].float().cpu().numpy()
    e = e / (np.linalg.norm(e) + 1e-9)
    lf = np.log2(np.maximum(f0, 50.0))
    return np.concatenate([C.mean(1), C.std(1), e, [np.median(lf), np.std(lf)]]).astype(np.float32)


# ---------------------------------------------------------------- learned head

class Detector:
    """emb(raw) = unit-length W @ ((raw - mean) / std). Without a trained head: the plain
    standardized envelope fingerprint + singer-identity embedding."""

    def __init__(self, path=None):
        path = path or HEAD_PATH
        self.path = path
        self.mean = self.std = self.W = None
        self.info = {}
        if os.path.isfile(path):
            d = np.load(path, allow_pickle=False)
            self.mean, self.std, self.W = d["mean"], d["std"], d["W"]
            self.info = {k: d[k].item() if d[k].shape == () else d[k] for k in d.files if k not in ("mean", "std", "W")}

    @property
    def trained(self):
        return self.W is not None

    def embed(self, raw):
        raw = np.asarray(raw, np.float32)
        if self.W is None:
            z = raw.copy()
            z[:40] = z[:40] / 10.0
            z[-2:] = 0
        else:
            z = self.W @ ((raw - self.mean) / self.std)
        return z / (np.linalg.norm(z) + 1e-9)

    def similarity(self, raw_a, raw_b):
        return float(self.embed(raw_a) @ self.embed(raw_b))

    def save(self, path=None, **info):
        path = path or self.path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, mean=self.mean, std=self.std, W=self.W, **{k: np.asarray(v) for k, v in info.items()})


def train_head(X, groups, labels, init=None, dim=EMB_DIM, epochs=300, lr=3e-3, wd=1e-3,
               temperature=0.1, seed=0, log=print):
    """Learn the projection from labelled pieces.

    X      : (n, RAW_DIM) raw features
    groups : (n,) which song (or recording) each piece is from - pieces are only ever compared
             with pieces of the same group, since singer names mean nothing across songs
    labels : (n,) singer label inside its group
    init   : a Detector to start from (fine-tuning), or None
    Supervised-contrastive loss: in every group, each piece should be closer to the other pieces
    of its singer than to anyone else's. Returns a Detector."""
    import torch
    torch.manual_seed(seed)
    X = np.asarray(X, np.float32)
    if init is not None and init.trained:
        mean, std = init.mean, init.std
        W0 = torch.tensor(init.W)
    else:
        mean, std = X.mean(0), X.std(0) + 1e-4
        g = torch.Generator().manual_seed(seed)
        W0 = torch.randn(dim, X.shape[1], generator=g) / np.sqrt(X.shape[1])
    Z = torch.tensor((X - mean) / std)
    W = torch.nn.Parameter(W0.clone())
    opt = torch.optim.Adam([W], lr=lr)
    grp = np.asarray(groups)
    lab = np.asarray(labels)
    uniq = sorted(set(grp.tolist()))
    sets = [(torch.tensor(np.where(grp == gname)[0]), torch.tensor(lab[grp == gname] == lab[grp == gname][:, None]))
            for gname in uniq]
    sets = [(idx, same) for idx, same in sets if len(idx) >= 3 and (~same).any()]
    W_init = W0.clone()
    for ep in range(epochs):
        opt.zero_grad()
        loss = 0.0
        n = 0
        for idx, same in sets:
            e = torch.nn.functional.normalize(Z[idx] @ W.t(), dim=1)
            sim = e @ e.t() / temperature
            eye = torch.eye(len(idx), dtype=torch.bool)
            sim = sim.masked_fill(eye, -1e9)
            logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
            pos = same & ~eye
            has = pos.any(1)
            if has.any():
                loss = loss + (-(logp * pos).sum(1)[has] / pos.sum(1)[has]).sum()
                n += int(has.sum())
        if n == 0:
            break
        loss = loss / n + wd * ((W - W_init) ** 2).sum()
        loss.backward()
        opt.step()
        if ep % 100 == 0 or ep == epochs - 1:
            log("    training: step %d/%d, loss %.3f" % (ep + 1, epochs, float(loss)))
    det = Detector(path=init.path if init is not None else None)
    det.mean, det.std, det.W = mean.astype(np.float32), std.astype(np.float32), W.detach().numpy().astype(np.float32)
    return det


def pair_scores(det, X, groups, labels):
    """Similarities of all same-group pairs, split into same singer / different singers."""
    E = np.array([det.embed(x) for x in X])
    grp = np.asarray(groups)
    lab = np.asarray(labels)
    same, diff = [], []
    for gname in set(grp.tolist()):
        idx = np.where(grp == gname)[0]
        S = E[idx] @ E[idx].T
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                (same if lab[idx[a]] == lab[idx[b]] else diff).append(S[a, b])
    return np.array(same), np.array(diff)


def separability(same, diff):
    """Equal error rate (lower = better) and the threshold where it happens."""
    if len(same) == 0 or len(diff) == 0:
        return None, None
    ths = np.linspace(-1, 1, 401)
    best = (1.0, 0.0)
    for t in ths:
        miss = np.mean(same < t)
        fa = np.mean(diff >= t)
        e = max(miss, fa)
        if e < best[0]:
            best = (e, t)
    return best


# ---------------------------------------------------------------- your labels (from the trainer)

LABEL_DIR = os.path.join(HERE, "learning", "singer_labels")
UNSURE = -1          # "two singers at once / not sure": never used for training
MFCC_DIM = 48        # singer_sep._embed_mfcc: the built-in fingerprint, kept to compare against


def file_key(path):
    """Identifies a song file by its content (renaming it doesn't matter)."""
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def label_path(key, name):
    safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in os.path.splitext(os.path.basename(name))[0])
    return os.path.join(LABEL_DIR, "%s__%s.npz" % (safe[:60].strip() or "song", key))


def save_song_labels(path, key, name, input_kind, n_singers, pieces, labels, checked, an=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw = np.full((len(pieces), RAW_DIM), np.nan, np.float32)
    mf = np.full((len(pieces), MFCC_DIM), np.nan, np.float32)
    for j, p in enumerate(pieces):
        if p.get("raw") is not None:
            raw[j] = p["raw"]
        if p.get("mfcc") is not None:
            mf[j] = p["mfcc"]
    np.savez(path, key=key, name=os.path.basename(name), input_kind=input_kind, n_singers=int(n_singers),
             c=np.array([p["c"] for p in pieces]), i=np.array([p["i"] for p in pieces]),
             f0=np.array([p["f0"] for p in pieces]), f1=np.array([p["f1"] for p in pieces]),
             raw=raw, mfcc=mf, labels=np.array(labels, np.int64), checked=np.array(checked, bool),
             **({} if an is None or getattr(an, "chunk_raw", None) is None else
                dict(chunk_raw=an.chunk_raw, chunk_mfcc=an.chunk_mfcc, links=an.links)))


def load_song_labels(path):
    d = np.load(path, allow_pickle=False)
    return {k: (d[k].item() if d[k].shape == () else d[k]) for k in d.files}


def find_song_labels(key):
    if not os.path.isdir(LABEL_DIR):
        return None
    for f in os.listdir(LABEL_DIR):
        if f.endswith("__%s.npz" % key):
            return load_song_labels(os.path.join(LABEL_DIR, f))
    return None


def all_song_labels():
    out = []
    if os.path.isdir(LABEL_DIR):
        for f in sorted(os.listdir(LABEL_DIR)):
            if f.endswith(".npz"):
                try:
                    d = load_song_labels(os.path.join(LABEL_DIR, f))
                    d["file"] = f
                    out.append(d)
                except Exception:
                    pass
    return out


def mfcc_scores(songs, which=None):
    """Same/different similarities of the built-in MFCC fingerprint on labelled pieces
    (standardized per song, the way the automatic tracker uses it)."""
    same, diff = [], []
    for gi, d in enumerate(songs):
        if which is not None and gi not in which:
            continue
        if "mfcc" not in d:
            continue
        ok = d["checked"] & (d["labels"] >= 0) & ~np.isnan(d["mfcc"]).any(axis=1)
        M, L = d["mfcc"][ok], d["labels"][ok]
        if len(M) < 3:
            continue
        Z = (M - M.mean(0)) / (M.std(0) + 1e-6)
        Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
        S = Z @ Z.T
        iu = np.triu_indices(len(L), 1)
        eq = (L[:, None] == L[None])[iu]
        same.append(S[iu][eq])
        diff.append(S[iu][~eq])
    if not same:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(same), np.concatenate(diff)


def training_set(songs):
    """X, groups, labels from the checked, sure pieces of every labelled song."""
    X, G, L = [], [], []
    for gi, d in enumerate(songs):
        ok = d["checked"] & (d["labels"] >= 0) & ~np.isnan(d["raw"]).any(axis=1)
        X.append(d["raw"][ok])
        G += [gi] * int(ok.sum())
        L += d["labels"][ok].tolist()
    if not X:
        return np.zeros((0, RAW_DIM), np.float32), np.zeros(0), np.zeros(0)
    return np.concatenate(X), np.array(G), np.array(L)
