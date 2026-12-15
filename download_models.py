"""Downloads the model files RVC-GUI uses and checks each one (size + SHA-256).

    python download_models.py required   hubert_base.pt and rmvpe.pt (needed for every conversion)
    python download_models.py song       song-mode models: lead/backing split + reverb/echo removal (~2.1 GB)
    python download_models.py fullsong   full-song splitting: vocals / instrumental (~0.5 GB)
    python download_models.py singers    splitting backing vocals into individual singers + the singer
                                         trainer's voice model (~0.3 GB)

Files that are already there and complete are skipped. Run from the program folder
(download_models.bat does that).
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HF = "https://huggingface.co/"

GROUPS = {
    "required": [
        ("hubert_base.pt", HF + "lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt",
         189507909, "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96"),
        ("rmvpe.pt", HF + "lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
         181184272, "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193"),
    ],
    "song": [
        ("models_sep/mel_band_roformer_karaoke_becruily.ckpt",
         HF + "becruily/mel-band-roformer-karaoke/resolve/main/mel_band_roformer_karaoke_becruily.ckpt",
         1719139254, "d3aa262ac01df870b9fc033e9c7b6cad33fe04fc9c148b6c40841326a515a0e0"),
        ("models_sep/dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super.ckpt",
         HF + "Sucial/Dereverb-Echo_Mel_Band_Roformer/resolve/main/dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super.ckpt",
         455776577, "1596b1063238f487d54a0510a8c92cb28c000c803a271dd618ac49efc99ef3f7"),
    ],
    "fullsong": [
        ("models_sep/inst_gaboxFlowersV10.ckpt",
         HF + "GaboxR67/MelBandRoformers/resolve/main/melbandroformers/instrumental/inst_gaboxFlowersV10.ckpt",
         489571079, "fe3aa51927beb60ff345b8b672c11760fb8bdaa6039d8c61631416a5b4f7a047"),
    ],
    "singers": [
        ("models_sep/medleyvox_duet_isrnet.pth",
         HF + "Cyru5/MedleyVox/resolve/main/singing_librispeech_ft_iSRNet/vocals.pth",
         234342355, "a46b206f4185cd01639cb7ce791a4d50bae2833b02483e6e3de85bc03938e820"),
        ("models_sep/singer_identity_contrastive_vc.ts",
         HF + "BernardoTorres/singer-identity/resolve/main/contrastive-vc/model.ts",
         38969566, "7063f1ffff6855495636ba9d863ca932b711dc0bb83a7f5691e62a596dd18c50"),
    ],
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(rel, url, size, digest):
    import requests
    path = os.path.join(HERE, rel)
    if os.path.isfile(path) and os.path.getsize(path) == size:
        print("  %s - already there" % rel)
        return True
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    print("  %s (%d MB)" % (rel, size >> 20))
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 << 20):
                f.write(chunk)
                done += len(chunk)
                print("\r    %d / %d MB" % (done >> 20, size >> 20), end="", flush=True)
    print()
    if os.path.getsize(tmp) != size or sha256(tmp) != digest:
        os.remove(tmp)
        print("    ! %s did not download correctly (size or checksum wrong) - run this again" % rel)
        return False
    os.replace(tmp, path)
    return True


def main():
    groups = sys.argv[1:] or ["required"]
    ok = True
    for g in groups:
        if g not in GROUPS:
            print("Unknown group %r - use: %s" % (g, ", ".join(GROUPS)))
            return 2
        for item in GROUPS[g]:
            try:
                ok = fetch(*item) and ok
            except Exception as e:
                print("    ! %s: %s" % (item[0], e))
                ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
