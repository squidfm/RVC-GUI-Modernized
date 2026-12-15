<div align="center">

<h1>RVC GUI<br><br>

For audio file inference only

<br>

</div>

A small, simple desktop GUI for converting audio files with RVC (Retrieval-based Voice Conversion) models,
based on [Tiger14n/RVC-GUI](https://github.com/Tiger14n/RVC-GUI). This version keeps the same simple layout
and adds better pitch tracking, a max quality mode, voice-type matching, a song mode for backing vocals, reverb and
echo, learning from your own ratings, and a batch converter.

## GUI

![GUI](docs/GUI-modernized.png)

## What's new in this version

* **RMVPE pitch tracking** (now the default). Far fewer octave errors than dio / pm / harvest,
  where the converted voice suddenly drops an octave on breathy or creaky parts.
  `rmvpe.pt` (~180 MB) is downloaded automatically the first time it is used.
* **Fix octave drops**: a guard that repairs stretches where any pitch tracker locked onto
  half the real pitch. The console reports how much it corrected.
* **Max quality (slower)**: conversions are not real-time, so this trades speed for quality:
  * full precision (fp32) instead of the half precision picked for most GPUs,
  * RMVPE + crepe pitch tracks merged (averaged where they agree, octave slips rejected),
  * the `.index` feature search looks through 64 clusters instead of 1,
  * more context around each chunk and bigger chunks (files under 100 s are converted in one piece).

  Expect roughly 2-4x longer conversions. Sized for a 12 GB GPU.
* **Protect consonants/breaths** (from upstream RVC, default 0.33): keeps s/t/k sounds and breaths
  from turning metallic. 0.5 = off.
* **Volume envelope mix** (from upstream RVC, default 1 = off): lower values make the output
  follow the loudness of the input.
* **Voice type matching** (e.g. baritone -> female):
  * **Auto pitch to Female / Male / Child** measures the singer's pitch and picks the transpose
    (the Pitch slider becomes an extra offset). By default it moves in whole octaves so songs stay in key.
  * **Follow register changes per phrase**: when the singer moves into a higher or lower register for a
    section, that phrase gets one octave less/more so it stays inside the voice's range. Switches only
    happen at pauses, in whole octaves, and short notes don't flip.
  * **Formant shift** shifts the input's formants before the model reads it, while the pitch still comes
    from the original. ~1.10-1.15 for male -> female, ~0.9 for female -> male, 1.0 = off.
* **Song mode** for sung vocal stems with reverb, echo, backing vocals/harmonies and more than one singer:
  1. lead and backing vocals are split ([becruily's Mel-RoFormer karaoke model](https://huggingface.co/becruily/mel-band-roformer-karaoke)),
  2. reverb and echo are removed from the lead ([Sucial's dereverb-echo Mel-RoFormer](https://huggingface.co/Sucial/Dereverb-Echo_Mel_Band_Roformer), fused model),
  3. the original reverb/echo is measured as an impulse response,
  4. each part is converted on its own (wide/panned harmonies left and right separately, so they stay separate voices),
     optionally with a **different model for the backing voice / second singer**,
     or with the backing split into **up to 4 individual backing singers, each with their own model** (see below),
  5. the measured reverb/echo is put back on the converted voice and everything is remixed, keeping the original panning.

  Output is 44.1 kHz stereo; with "Also save all stems" every intermediate part is saved in a `<name>_stems` folder.
  The two separation models (~2.2 GB) and two small Python packages download automatically on first use.
* **Keep silent parts silent**: where the input is flat (below -60 dBFS) for 0.4 s or longer, the output is
  true silence instead of the noise RVC sometimes invents there. Shorter gaps, like a breath mid-phrase, are left alone.
* **Learns from your ratings**: conversions are made section by section, you score sections from 0 to 1 in a
  rating window, and it learns which settings work best for each kind of passage (see below).
* **Clipping guard**: loud results are scaled down slightly instead of clipping when saved.
* **Batch conversion** of whole folders with `RVC-Batch.bat` / `rvc_batch.py` (see below).
* The window sizes itself to fit its contents (no more cut-off right panel on scaled displays).

## Why this project

RVC still struggles with harmonies, autotune, multiple singers, reverb and echo - by the standards of AI today that
is unacceptable. They are old problems. Look at LLMs and image generation; meanwhile voice conversion has been stuck
at the same level since 2024. This fork is about fixing those problems once and for all.
While also not making a GUI that requires a degree to operate or runs in the web browser and isnt in Chinese.
Readable. Useable. User-friendly. High Quality conversion output.

Status in this version:

* **Octaves / voice type** - done: a male baritone converted to a female voice is now convincing, including singers
  who move higher and lower during a song (auto pitch + per-phrase octaves + formant shift).
* **Harmonies / backing vocals and multiple singers** - addressed in song mode: lead and backing are split and converted
  separately, wide harmonies left and right separately, optionally with a second model for the second singer; the
  backing can also be split into up to 4 individual singers, each with their own model.
* **Reverb and echo** - addressed in song mode: removed before converting the lead and put back afterwards.
* **Autotune** - not specifically addressed yet.
* **Self-improvement** - you rate sections of a conversion and it learns which settings work best for which passages.

The benchmark for "done" is Bohemian Rhapsody.

## Preparing the environment

Windows with an Nvidia card:

1. Nothing to install by hand: the program needs **64-bit Python 3.9** (its package versions don't exist for
   newer Python), and `install_requirements.bat` takes care of it. If it finds no Python 3.9, it downloads the
   official Python 3.9.13 installer from python.org, checks its SHA-256, and installs it into a `python39` folder
   inside the program folder - not on PATH, and without touching any other Python you have.
2. Run **`install_requirements.bat`**. It then creates a `venv` folder next to the program and installs the exact
   package versions of a known-working setup (listed in `requirements.txt`), including PyTorch 2.0.0 for CUDA 11.8.
   Nothing needs compiling: every package is a ready-made wheel. The ones that are no longer available on PyPI -
   most importantly `fairseq` 0.12.2, which normally needs a C++ compiler on Windows - come with this repo in the
   `wheels` folder. pip is kept at 24.0 on purpose: newer pip refuses one of fairseq's dependencies.
3. At the end it runs **`download_models.bat`**, which downloads the model files and checks each one
   (size and SHA-256):
   * always: `hubert_base.pt` and `rmvpe.pt` (needed for every conversion),
   * **Y/N**: the song-mode models (~2.1 GB) - if you say N they download the first time you use song mode,
   * **Y/N**: full-song splitting (~0.5 GB) - lets you convert songs that still have their instrumental,
   * **Y/N**: the backing-singer splitter and the Singer Trainer's voice model (~0.3 GB) - if you say N they
     download the first time you use them.

   You can run `download_models.bat` again any time, e.g. to add full-song splitting later. If you already have a
   ready-made `runtime` folder (a packaged release), just run `download_models.bat`.
4. Put `ffmpeg.exe` in the program folder or on your PATH.

Start the GUI with **`RVC-GUI.bat`**. It uses a bundled `runtime\python.exe` if there is one, otherwise the
`venv` made by `install_requirements.bat`, otherwise the system Python.

## Loading models

Use the import button to import a model from a zip file:

* The .zip must contain the ".pth" weight file.
* The .zip is recommended to contain the feature retrieval file ".index".

Or place the model manually in `models/`:

```
models
├───Person1
│   ├───xxxx.pth
│   └───xxxx.index
└───Person2
    ├───xxxx.pth
    └───...
```

## Default settings

The GUI starts with these settings, which were tuned by ear on real songs (`RVC-Batch.bat` uses the same):

| Setting | Default | Notes |
|---|---|---|
| F0 method | rmvpe | With Max quality on, rmvpe is merged with crepe automatically. |
| Fix octave drops | on | Turn off for a line that really is meant to jump down an octave. |
| Max quality | on | Turn off for quick previews. |
| Keep silent parts silent | on | |
| Auto pitch to | on, **Female** | Pick the voice type of your model (Male / Child); turn it off when the singer and the model are already the same voice type. |
| Whole octaves only | on | Keeps songs in key with the instrumental; turn off for speech or vocals used on their own. |
| Follow register changes per phrase | on | |
| Formant shift | 1.00 (off) | Try 1.10-1.15 for male -> female, ~0.9 for female -> male. Above ~1.25 it can turn chipmunky. |
| Feature retrieval rate | 1.0 | Higher = closer to the model's timbre. Lower it if a model with a poor index adds artifacts. |
| Protect consonants/breaths | 0.3 | Lower if breaths still sound robotic, 0.5 to disable. |
| Volume envelope mix | 0.5 | Half the input's dynamics, half the model's. 1 = off. |
| Song mode | on, backing: Convert, same model as lead | Turn off for plain speech or a single dry voice - it's faster. |
| Remove reverb/echo from the lead / put it back | on / on | |
| Also remove reverb from backing | off | Can thin out harmonies. |
| Also save all stems | off | Turn on to check or remix the individual parts. |
| Settings per section (learning) | Off | Explore / Use best known to learn from your ratings. |

## Full songs (vocals + instrumental)

Tick **Input is a full song that wasn't split into vocals and instrumental** to convert such a song - the GUI does the splitting. The song is first separated into vocals
and instrumental with Gabox's Mel-RoFormer "flowers v10" model, the vocals are converted (with song mode, if it is
on), and the instrumental is mixed back in. The result is the finished song; with **Also save all stems** the
instrumental, the original vocals and the converted vocals are saved too.

Full-song splitting is optional: it is installed by answering **Y** in `download_models.bat`. Without it the option
says "not installed".

## Song mode

Tick **Song mode** (right-hand column) when converting a sung vocal stem (already split from the instrumental).

| Option | What it does |
|---|---|
| Backing vocals: Convert / Keep original / Remove | What happens to the backing vocals and harmonies. |
| Backing voice model | "Same as lead", or another model for a second singer / the backing voice. |
| Backing singers: 1 / Auto-detect / 2 / 3 / 4 | 1 = the backing is one part with one model. 2-4 = the backing vocals are split into that many singers; Auto-detect counts them itself. |
| Singer 1-4 | Per backing singer: "Same as backing model", "Keep original", "Remove", or a model of its own. Singer 1 is the highest voice. |
| Remove reverb/echo before converting | RVC converts the dry voice, which avoids smeared, warbly results. |
| Also remove reverb from backing | Off by default: the reverb remover also strips harmony voices (in testing it removed ~12% of a dry two-voice harmony stem), so backing is converted with its reverb unless you turn this on. |
| Put the original reverb/echo back afterwards | The measured reverb/echo is applied to the converted voice, so it sits in the mix like the original. |
| Also save all stems | Writes every part (original, dry, reverb, converted) to a `<name>_stems` folder. |

Auto pitch, per-phrase octaves and the formant shift apply to each part separately, so a baritone lead and higher
backing voices each land in the target voice's range. Notes: two lead singers singing at the *same time* in the same
range end up in the same part and are converted with one voice; the separation models are licensed for non-commercial
use (dereverb model: CC BY-NC-SA 4.0).

### Several backing singers

With **Backing singers** set to 2, 3, 4 or Auto-detect, the backing stem from the lead/backing split is split again
into one layer per singer. The lead is never part of this, so it always stays the lead with the lead's model.

How it works: a two-voice separation network (MedleyVox, see credits) runs over the backing in 4-second pieces and
keeps splitting each piece until no stream holds more than one voice (a single voice "splits" into all of itself
plus silence, which is how it knows when to stop and how many sing at once). Each singer is then followed through
the whole song by their voice fingerprint (timbre and register) together with how well the pieces line up where
they overlap, so a singer keeps their layer even when they stop and start again or take turns with another
singer. The layers are numbered from the highest voice to the lowest, keep their original left/right placement
and add up exactly to the original backing - so "Keep original" for a singer sounds just like before.

Tested on mixes of real singers from the VocalSet dataset (separation quality in dB SI-SDR; 0 dB = no separation,
15+ dB = clean):

| Backing | Result |
|---|---|
| female + male singing at the same time | 15.6 / 15.6 dB |
| two female singers at the same time | 17.6 / 16.7 dB |
| two male singers, close in pitch | 4.4 / 4.9 dB (clean where their notes are apart, mixed where they nearly meet) |
| three singers in a round | 6.7 / 4.0 / 8.0 dB |
| male and female taking turns | 18.4 / 18.2 dB - each kept in their own layer |
| four singers at once | 1.5-5 dB for three of them, the fourth not found - too many to pull apart |

Auto-detect counted 2 correctly in every two-singer test, but said 4 for the three-singer round and 3 for the
four singers - setting the number yourself is more reliable. Two voices on the same note at the same time
(unison, doubled takes) can't be told apart and stay in one layer.

**Where the automatic split is not reliable yet:** songs where backing singers come and go, jump octaves, hand over
to each other without a pause and sometimes sing together (the Bohemian Rhapsody kind). In a 48-second test like that
(three VocalSet singers, one of them a man who sings high and one a woman who sings low) the separation itself is good
enough - with perfect tracking every singer lands on their own layer at 10-11 dB - but the automatic tracking keeps a
singer on their layer only 57-83% of the time. Telling singers apart from 1-2 seconds of separated singing is the weak
step: every fingerprint tried (MFCCs, a pitch-independent envelope, a speech speaker-recognition network, a published
singer-identity network, and a detector trained on VocalSet) gets roughly a third of same-or-different decisions wrong
on singers it hasn't heard. For such songs, use the Singer Trainer below.

### Singer Trainer (Singer-Trainer.bat)

A separate program, so the main window stays simple. It only separates - no voice conversion - so it's quick.

1. Pick the same file you convert in RVC-GUI (vocals, backing only, or a full song), the number of backing singers,
   and press **Find voice pieces**. The backing is split into voices and cut into pieces of singing (at pauses and at
   dips in loudness, where a new note or a new singer usually starts); the detector guesses which singer each is.
2. Click a piece to hear it and press **1-6** to put it on that singer's row (**N** = new singer, **X** = two singers at
   once / not sure, **O** = hear the original backing there, **Left/Right** = previous/next piece). Checked pieces are
   filled in, guesses are only outlined. "Play all of Singer N" plays one row back to back, to check it by ear.
3. **Save labels.** From then on RVC-GUI uses exactly your labels whenever it converts that song (recognised by the
   file's content, renaming doesn't matter) with the same number of backing singers. In the test above that turns
   57-83% into 100% - every singer on their own layer at 10-11 dB, the same as perfect tracking.
4. **Train detector on all labelled songs** learns from every song you labelled. With two or more songs it also tells
   you, honestly, how it does on songs it did *not* train on: how often it gets "same singer or not" wrong before and
   after training, and how much of the singing the automatic tracker puts on the right singer with the trained
   detector vs the built-in fingerprint. **Use this detector in RVC-GUI** saves it to `detector/singer_detector.npz`
   (the previous one is backed up there); automatic mode switches to it only once it beats the built-in fingerprint
   on your songs. The labels live in `learning/singer_labels/`, one small file per song.

The detector that comes with the program was trained on the 20 singers of VocalSet (tested on 6 held out: 33%
same-or-different mistakes on single pieces, so automatic mode keeps the built-in fingerprint until you train it).

## Learning from your ratings

The conversion is split into sections at the pauses (gaps of 0.25 s or more; phrases shorter than 1 s join a
neighbour). Each section is converted with its own settings and the sections are joined with short cross-fades in
the middle of the pauses, so the voice itself is never cut. Pitch (auto pitch, per-phrase octaves) is planned once
for the whole file, so all sections stay in key.

Learning is **off by default**: with **Off** every conversion runs in one pass at full speed, exactly as before.
Switch it on with the **Settings per section** menu when you want it to learn from you.

1. Pick **Settings per section: Explore (try variations)** and convert. Every section gets small variations of your
   settings: index rate (yours, -0.2, +0.2), protect (0.25 / 0.33 / 0.5), formant shift (yours, -0.05, +0.05),
   pitch method (rmvpe / hybrid) and volume mix (1.0 / 0.6).
2. Click **Rate last conversion...**. Click a section to hear it (**O** plays the original for comparison), press
   **1-5** to rate it 0 / 0.25 / 0.5 / 0.75 / 1 (it moves on and plays the next one), or use the slider.
   You don't have to rate every section. Click **Save & learn**.
3. The learner works out, for each passage type, which setting values you rated above or below that song's average.
   A passage type is: lead or backing, the register the model has to sing in (low under 200 Hz, mid, high over
   400 Hz) and clear or breathy singing. What it has learned is shown at the bottom of the rating window.
4. Keep converting and rating in Explore mode while it learns; switch to **Use best known** for final renders.
   It only moves away from your own setting when your ratings clearly show it sounds better.

Ratings are stored in `learning/ratings.jsonl`; each conversion writes `<output>.sections.json` next to the output,
so older conversions can be rated later with **Rate a conversion...**. Rating the same conversion again replaces its
earlier ratings. In a simulation with a listener who had hidden preferences, "Use best known" got about half of the
possible improvement after 3 rated songs and about 85% after 12.

## Batch conversion

Open `RVC-Batch.bat` in a text editor and fill in the settings at the top (model folder name, input folder,
pitch, quality...). Then double-click it, or drag a folder of audio files onto it. Leave `MODEL` empty
and run it once to list the available model names.

It converts every audio file in the folder (subfolders included), keeps the same file names and structure,
skips files that are already converted, and writes a `batch_log.csv`. At the end it lists the files where the
octave guard had to repair the pitch, so you know which ones to give a listen.

Or call the script directly:

```bash
python rvc_batch.py --list-models
python rvc_batch.py --model MyVoice --input D:\lines --output D:\lines_converted --pitch -3
python rvc_batch.py --help
```

Useful options: `--quality max|normal`, `--method rmvpe|hybrid|harvest|crepe|...`, `--index-rate`,
`--protect`, `--rms-mix`, `--auto-pitch off|female|male|child`, `--no-per-phrase`, `--no-silence-skip`, `--learn off|explore|best`, `--full-song`, `--song-mode`, `--backing convert|keep|remove`, `--backing-model`, `--backing-singers 1|2|3|4|auto`, `--singer-models "ModelA,same,keep"`, `--no-dereverb`, `--dereverb-backing`, `--no-restore-reverb`, `--no-stems`, `--any-semitone`, `--formant`, `--octave-fix down|both|off`, `--sr model|source|44100`, `--overwrite`, `--cpu`.

## Credits

* GUI: [Tiger14n/RVC-GUI](https://github.com/Tiger14n/RVC-GUI)
* Voice conversion, RMVPE, protect and volume envelope code:
  [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) (MIT)
* Mel-Band RoFormer model code: [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) (MIT),
  based on [lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) (MIT)
* Vocals / instrumental model ("flowers v10"): [Gabox](https://huggingface.co/GaboxR67/MelBandRoformers)
  (no licence stated in its repository)
* Karaoke model: [becruily](https://huggingface.co/becruily/mel-band-roformer-karaoke); dereverb/echo model:
  [Sucial](https://huggingface.co/Sucial/Dereverb-Echo_Mel_Band_Roformer) (CC BY-NC-SA 4.0)
* Backing-singer separation: MedleyVox (Jeon et al., ICASSP 2023, [paper](https://arxiv.org/abs/2211.07302)),
  weights trained and published by Carson Evans: [Cyru5/MedleyVox](https://huggingface.co/Cyru5/MedleyVox) (CC BY 4.0);
  network code re-implemented from [asteroid](https://github.com/asteroid-team/asteroid) /
  [asteroid-filterbanks](https://github.com/asteroid-team/asteroid-filterbanks) (MIT). Test singers and the
  detector's pre-training: [VocalSet](https://zenodo.org/records/1442513) (CC BY 4.0)
* Singer identity embedding (Singer Trainer / detector): Torres, Lattner & Richard, "Singer Identity Representation
  Learning using Self-Supervised Techniques" (ISMIR 2023), [BernardoTorres/singer-identity](https://huggingface.co/BernardoTorres/singer-identity)
  "contrastive-vc" (MIT)
* crepe pitch tracking: [torchcrepe](https://github.com/maxrmorrison/torchcrepe)
