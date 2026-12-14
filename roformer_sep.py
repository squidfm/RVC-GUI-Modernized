"""Vocal separation for the song pipeline: Mel-Band RoFormer inference.

The model code is an inference-only copy of MelBandRoformer from
ZFTurbo/Music-Source-Separation-Training (models/bs_roformer/mel_band_roformer.py and attend.py,
MIT license, (c) 2024 Roman Solovyev), itself based on lucidrains/BS-RoFormer (MIT).
Training/loss code and optional features the used checkpoints don't need were removed;
the layer structure and parameter names are unchanged so the published checkpoints load as-is.

Models used (downloaded into models_sep/ on first use or by download_models.bat):
  karaoke : becruily/mel-band-roformer-karaoke  -> lead vocals / backing (everything else)
  instrumental: GaboxR67/MelBandRoformers "flowers v10" -> instrumental (vocals = song - instrumental),
            optional, for converting full songs that were not split yet
  dereverb: Sucial/Dereverb-Echo_Mel_Band_Roformer (fused) -> dry vocal (reverb + echo removed)
            (CC BY-NC-SA 4.0 - non-commercial use)
"""
import os
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, einsum
from torch.nn import Module, ModuleList

from einops import rearrange, pack, unpack, reduce, repeat
from rotary_embedding_torch import RotaryEmbedding
from librosa import filters

HERE = os.path.dirname(os.path.abspath(__file__))
SEP_DIR = os.path.join(HERE, "models_sep")

SEP_MODELS = {
    "karaoke": {
        "url": "https://huggingface.co/becruily/mel-band-roformer-karaoke/resolve/main/mel_band_roformer_karaoke_becruily.ckpt",
        "file": "mel_band_roformer_karaoke_becruily.ckpt",
        "size": 1719139254,
        "model": dict(dim=384, depth=6, stereo=True, num_stems=2, time_transformer_depth=1,
                      freq_transformer_depth=1, num_bands=60, dim_head=64, heads=8,
                      dim_freqs_in=1025, sample_rate=44100, stft_n_fft=2048, stft_hop_length=441,
                      stft_win_length=2048, stft_normalized=False, mask_estimator_depth=2),
        "chunk_size": 485100,
        "num_overlap": 8,
        "stems": ["lead", "backing"],  # model's "Vocals" / "Instrumental"
    },
    "instrumental": {
        # Gabox "flowers v10" (GaboxR67/MelBandRoformers, melbandroformers/instrumental/inst_gaboxFlowersV10.ckpt,
        # config v10.yaml): outputs the instrumental; the vocals are the original minus the instrumental
        "url": "https://huggingface.co/GaboxR67/MelBandRoformers/resolve/main/melbandroformers/instrumental/inst_gaboxFlowersV10.ckpt",
        "file": "inst_gaboxFlowersV10.ckpt",
        "size": 489571079,
        "model": dict(dim=256, depth=12, stereo=True, num_stems=1, time_transformer_depth=1,
                      freq_transformer_depth=1, num_bands=60, dim_head=64, heads=8,
                      dim_freqs_in=1025, sample_rate=44100, stft_n_fft=2048, stft_hop_length=441,
                      stft_win_length=2048, stft_normalized=True, mask_estimator_depth=2),
        "chunk_size": 352800,
        "num_overlap": 2,
        "stems": ["instrumental"],
    },
    "dereverb": {
        "url": "https://huggingface.co/Sucial/Dereverb-Echo_Mel_Band_Roformer/resolve/main/dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super.ckpt",
        "file": "dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super.ckpt",
        "size": 455776577,
        "model": dict(dim=256, depth=8, stereo=True, num_stems=1, time_transformer_depth=1,
                      freq_transformer_depth=1, num_bands=60, dim_head=64, heads=8,
                      dim_freqs_in=1025, sample_rate=44100, stft_n_fft=2048, stft_hop_length=441,
                      stft_win_length=2048, stft_normalized=False, mask_estimator_depth=2),
        "chunk_size": 352800,
        "num_overlap": 4,
        "stems": ["dry"],
    },
}
SR = 44100
ATTN_SLICE_BYTES = 768 << 20  # peak size of one attention matrix before slicing


# ---------------------------------------------------------------- model (inference only)

def exists(val):
    return val is not None


class RMSNorm(Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class FeedForward(Module):
    def __init__(self, dim, mult=4, dropout=0.):
        super().__init__()
        dim_inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim), nn.Linear(dim, dim_inner), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim_inner, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Attend(Module):
    """Scaled dot-product attention (PyTorch 2.0 fused kernel when available)."""

    def __init__(self, dropout=0.):
        super().__init__()
        self.dropout = dropout

    def forward(self, q, k, v):
        # Attention is independent per sequence, so very large batches are processed in slices:
        # identical result, much lower peak memory (the math kernel builds a b*h*n*n matrix).
        b, h, n = q.shape[0], q.shape[1], q.shape[2]
        per_seq = h * n * n * 4
        max_b = max(1, int(ATTN_SLICE_BYTES // per_seq))
        if b > max_b:
            return torch.cat([self._attend(q[i:i + max_b], k[i:i + max_b], v[i:i + max_b])
                              for i in range(0, b, max_b)], dim=0)
        return self._attend(q, k, v)

    def _attend(self, q, k, v):
        if hasattr(F, "scaled_dot_product_attention"):
            if q.is_cuda and hasattr(torch.backends.cuda, "sdp_kernel"):
                # flash kernels are not built for Windows in torch 2.0: use mem-efficient/math
                with torch.backends.cuda.sdp_kernel(enable_flash=os.name != "nt",
                                                    enable_math=True, enable_mem_efficient=True):
                    return F.scaled_dot_product_attention(q, k, v)
            return F.scaled_dot_product_attention(q, k, v)
        scale = q.shape[-1] ** -0.5
        sim = einsum("b h i d, b h j d -> b h i j", q, k) * scale
        return einsum("b h i j, b h j d -> b h i d", sim.softmax(dim=-1), v)


class Attention(Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., rotary_embed=None):
        super().__init__()
        self.heads = heads
        dim_inner = heads * dim_head
        self.rotary_embed = rotary_embed
        self.attend = Attend(dropout=dropout)
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(dim_inner, dim, bias=False), nn.Dropout(dropout))

    def forward(self, x):
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
        if exists(self.rotary_embed):
            q = self.rotary_embed.rotate_queries_or_keys(q)
            k = self.rotary_embed.rotate_queries_or_keys(k)
        out = self.attend(q, k, v)
        gates = self.to_gates(x)
        out = out * rearrange(gates, "b n h -> b h n 1").sigmoid()
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(Module):
    def __init__(self, *, dim, depth, dim_head=64, heads=8, attn_dropout=0., ff_dropout=0.,
                 ff_mult=4, norm_output=True, rotary_embed=None):
        super().__init__()
        self.layers = ModuleList([])
        for _ in range(depth):
            self.layers.append(ModuleList([
                Attention(dim=dim, dim_head=dim_head, heads=heads, dropout=attn_dropout,
                          rotary_embed=rotary_embed),
                FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout)]))
        self.norm = RMSNorm(dim) if norm_output else nn.Identity()

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BandSplit(Module):
    def __init__(self, dim, dim_inputs):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = ModuleList([nn.Sequential(RMSNorm(d), nn.Linear(d, dim)) for d in dim_inputs])

    def forward(self, x):
        x = x.split(self.dim_inputs, dim=-1)
        return torch.stack([f(s) for s, f in zip(x, self.to_features)], dim=-2)


def MLP(dim_in, dim_out, dim_hidden=None, depth=1, activation=nn.Tanh):
    dim_hidden = dim_hidden if dim_hidden is not None else dim_in
    net = []
    dims = (dim_in, *((dim_hidden,) * depth), dim_out)
    for ind, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        net.append(nn.Linear(a, b))
        if ind != len(dims) - 2:
            net.append(activation())
    return nn.Sequential(*net)


class MaskEstimator(Module):
    def __init__(self, dim, dim_inputs, depth, mlp_expansion_factor=4):
        super().__init__()
        self.dim_inputs = dim_inputs
        dim_hidden = dim * mlp_expansion_factor
        self.to_freqs = ModuleList([
            nn.Sequential(MLP(dim, d * 2, dim_hidden=dim_hidden, depth=depth), nn.GLU(dim=-1))
            for d in dim_inputs])

    def forward(self, x):
        x = x.unbind(dim=-2)
        return torch.cat([mlp(b) for b, mlp in zip(x, self.to_freqs)], dim=-1)


class MelBandRoformer(Module):
    def __init__(self, dim, *, depth, stereo=False, num_stems=1, time_transformer_depth=2,
                 freq_transformer_depth=2, num_bands=60, dim_head=64, heads=8, attn_dropout=0.,
                 ff_dropout=0., dim_freqs_in=1025, sample_rate=44100, stft_n_fft=2048,
                 stft_hop_length=512, stft_win_length=2048, stft_normalized=False,
                 mask_estimator_depth=1, mlp_expansion_factor=4, zero_dc=True):
        super().__init__()
        self.stereo = stereo
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.zero_dc = zero_dc
        self.layers = ModuleList([])
        tk = dict(dim=dim, heads=heads, dim_head=dim_head, attn_dropout=attn_dropout, ff_dropout=ff_dropout)
        time_rotary_embed = RotaryEmbedding(dim=dim_head)
        freq_rotary_embed = RotaryEmbedding(dim=dim_head)
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Transformer(depth=time_transformer_depth, rotary_embed=time_rotary_embed, **tk),
                Transformer(depth=freq_transformer_depth, rotary_embed=freq_rotary_embed, **tk)]))

        self.stft_window_fn = partial(torch.hann_window, stft_win_length)
        self.stft_kwargs = dict(n_fft=stft_n_fft, hop_length=stft_hop_length,
                                win_length=stft_win_length, normalized=stft_normalized)
        freqs = torch.stft(torch.randn(1, 4096), **self.stft_kwargs, window=torch.ones(stft_n_fft),
                           return_complex=True).shape[1]

        mel_filter_bank = torch.from_numpy(filters.mel(sr=sample_rate, n_fft=stft_n_fft, n_mels=num_bands))
        mel_filter_bank[0][0] = 1.
        mel_filter_bank[-1, -1] = 1.
        freqs_per_band = mel_filter_bank > 0
        assert freqs_per_band.any(dim=0).all(), "all frequencies need to be covered by all bands"

        repeated_freq_indices = repeat(torch.arange(freqs), "f -> b f", b=num_bands)
        freq_indices = repeated_freq_indices[freqs_per_band]
        if stereo:
            freq_indices = repeat(freq_indices, "f -> f s", s=2)
            freq_indices = freq_indices * 2 + torch.arange(2)
            freq_indices = rearrange(freq_indices, "f s -> (f s)")
        self.register_buffer("freq_indices", freq_indices, persistent=False)
        self.register_buffer("freqs_per_band", freqs_per_band, persistent=False)
        num_freqs_per_band = reduce(freqs_per_band, "b f -> b", "sum")
        num_bands_per_freq = reduce(freqs_per_band, "b f -> f", "sum")
        self.register_buffer("num_freqs_per_band", num_freqs_per_band, persistent=False)
        self.register_buffer("num_bands_per_freq", num_bands_per_freq, persistent=False)

        dims_in = tuple(2 * f * self.audio_channels for f in num_freqs_per_band.tolist())
        self.band_split = BandSplit(dim=dim, dim_inputs=dims_in)
        self.mask_estimators = nn.ModuleList([
            MaskEstimator(dim=dim, dim_inputs=dims_in, depth=mask_estimator_depth,
                          mlp_expansion_factor=mlp_expansion_factor) for _ in range(num_stems)])

    def forward(self, raw_audio):
        device = raw_audio.device
        if raw_audio.ndim == 2:
            raw_audio = rearrange(raw_audio, "b t -> b 1 t")
        batch, channels, _ = raw_audio.shape
        raw_audio, ps0 = pack([raw_audio], "* t")
        stft_window = self.stft_window_fn(device=device)
        stft_repr = torch.stft(raw_audio, **self.stft_kwargs, window=stft_window, return_complex=True)
        stft_repr = torch.view_as_real(stft_repr)
        stft_repr = unpack(stft_repr, ps0, "* f t c")[0]
        stft_repr = rearrange(stft_repr, "b s f t c -> b (f s) t c")

        batch_arange = torch.arange(batch, device=device)[..., None]
        x = stft_repr[batch_arange, self.freq_indices]
        x = rearrange(x, "b f t c -> b t (f c)")
        x = self.band_split(x)

        for time_transformer, freq_transformer in self.layers:
            x = rearrange(x, "b t f d -> b f t d")
            x, ps = pack([x], "* t d")
            x = time_transformer(x)
            x, = unpack(x, ps, "* t d")
            x = rearrange(x, "b f t d -> b t f d")
            x, ps = pack([x], "* f d")
            x = freq_transformer(x)
            x, = unpack(x, ps, "* f d")

        num_stems = len(self.mask_estimators)
        masks = torch.stack([fn(x) for fn in self.mask_estimators], dim=1)
        masks = rearrange(masks, "b n t (f c) -> b n f t c", c=2)

        stft_repr = rearrange(stft_repr, "b f t c -> b 1 f t c")
        stft_repr = torch.view_as_complex(stft_repr)
        masks = torch.view_as_complex(masks).type(stft_repr.dtype)

        scatter_indices = repeat(self.freq_indices, "f -> b n f t", b=batch, n=num_stems, t=stft_repr.shape[-1])
        stft_rep_n = repeat(stft_repr, "b 1 ... -> b n ...", n=num_stems)
        masks_summed = torch.zeros_like(stft_rep_n).scatter_add_(2, scatter_indices, masks)
        denom = repeat(self.num_bands_per_freq, "f -> (f r) 1", r=channels)
        masks_averaged = masks_summed / denom.clamp(min=1e-8)

        stft_repr = stft_repr * masks_averaged
        stft_repr = rearrange(stft_repr, "b n (f s) t -> (b n s) f t", s=self.audio_channels)
        if self.zero_dc:
            stft_repr[:, 0] = 0.
        recon = torch.istft(stft_repr, **self.stft_kwargs, window=stft_window, return_complex=False)
        recon = rearrange(recon, "(b n s) t -> b n s t", b=batch, s=self.audio_channels, n=num_stems)
        return recon  # always (b, n, s, t)


# ---------------------------------------------------------------- loading / running

def is_installed(name):
    info = SEP_MODELS[name]
    path = os.path.join(SEP_DIR, info["file"])
    return os.path.isfile(path) and os.path.getsize(path) == info["size"]


def ensure_sep_model(name):
    info = SEP_MODELS[name]
    os.makedirs(SEP_DIR, exist_ok=True)
    path = os.path.join(SEP_DIR, info["file"])
    if os.path.isfile(path) and os.path.getsize(path) == info["size"]:
        return path
    import requests
    print("Downloading %s separation model (%d MB, once)..." % (name, info["size"] >> 20))
    tmp = path + ".part"
    with requests.get(info["url"], stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or info["size"]
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 << 20):
                f.write(chunk)
                done += len(chunk)
                print("\r  %d / %d MB" % (done >> 20, total >> 20), end="")
    print()
    if os.path.getsize(tmp) != info["size"]:
        os.remove(tmp)
        raise RuntimeError("Download of %s was incomplete - please run again." % info["file"])
    os.replace(tmp, path)
    return path


_LOADED = {}


def load_sep_model(name, device):
    key = (name, str(device))
    if key in _LOADED:
        return _LOADED[key]
    _LOADED.clear()  # keep one separation model in VRAM at a time
    info = SEP_MODELS[name]
    model = MelBandRoformer(**info["model"])
    state = torch.load(ensure_sep_model(name), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    _LOADED[key] = model
    return model


def unload_sep_models():
    _LOADED.clear()


def _window(size, fade):
    w = torch.ones(size)
    w[:fade] = torch.linspace(0, 1, fade)
    w[-fade:] = torch.linspace(1, 0, fade)
    return w


def separate(name, audio, device, progress=None):
    """Run a separation model on stereo 44.1 kHz audio, shape (2, n) float32.
    Same chunking/overlap-add as ZFTurbo's demix(): reflect padding at the ends,
    linear cross-fades between overlapping chunks.
    Returns {stem: (2, n) float32}."""
    info = SEP_MODELS[name]
    model = load_sep_model(name, device)
    chunk = info["chunk_size"]
    step = chunk // info["num_overlap"]
    fade = chunk // 10
    border = chunk - step
    mix = torch.tensor(np.ascontiguousarray(audio), dtype=torch.float32)
    n0 = mix.shape[-1]
    padded = n0 > 2 * border and border > 0
    if padded:
        mix = F.pad(mix, (border, border), mode="reflect")
    n_st = info["model"]["num_stems"]
    result = torch.zeros((n_st,) + tuple(mix.shape), dtype=torch.float32)
    counter = torch.zeros(mix.shape[-1], dtype=torch.float32)
    win = _window(chunk, fade)
    starts = list(range(0, mix.shape[1], step))
    # on a GPU run under fp16 autocast, like the reference demix() (use_amp: true in the model configs)
    use_amp = str(device).startswith("cuda")
    with torch.no_grad():
        for k, i in enumerate(starts):
            part = mix[:, i:i + chunk]
            ln = part.shape[-1]
            part = F.pad(part, (0, chunk - ln), mode="reflect" if ln > chunk // 2 else "constant")
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(part.unsqueeze(0).to(device))
            out = out[0].float().cpu()  # (n, s, chunk)
            w = win.clone()
            if i == 0:
                w[:fade] = 1
            if i + step >= mix.shape[1]:
                w[-fade:] = 1
            result[..., i:i + ln] += out[..., :ln] * w[:ln]
            counter[i:i + ln] += w[:ln]
            if progress:
                progress(k + 1, len(starts))
    est = (result / counter.clamp(min=1e-8)).nan_to_num(0.0)
    if padded:
        est = est[..., border:-border]
    return {stem: est[j].numpy() for j, stem in enumerate(info["stems"])}
