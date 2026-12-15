"""Singer Trainer - teach RVC-GUI to tell backing singers apart.

A separate program (Singer-Trainer.bat), so the main GUI stays simple. It only separates - no voice
conversion - so it is quick:
  1. pick a song (the same file you convert in the main GUI), press "Find voice pieces":
     lead and backing are split, the backing is split into voices, the voices are cut into pieces,
     and the current detector guesses which singer each piece is,
  2. click pieces to hear them and put each on the right singer's row (keys 1-6, N = new singer,
     X = two singers at once / not sure), Left/Right = previous/next piece,
  3. "Save labels". From then on the main GUI uses exactly your labels for this song,
  4. "Train detector" learns from all songs you labelled and shows how well it tells singers apart
     on songs it did not train on; "Use this detector" makes the main GUI use it for every song.
"""
import os
import shutil
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog

import numpy as np
import customtkinter as ctk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

try:
    import sounddevice as sd
except Exception:
    sd = None

ROW_COLORS = ["#e0794a", "#4aa3e0", "#6cc070", "#c77ad6", "#e0c34a", "#4ad6c4"]
UNSURE_COLOR = "#777777"
MAX_ROWS = 6
INPUT_KINDS = {"Vocals (lead + backing)": "vocals", "Backing vocals only": "backing",
               "Full song (with instrumental)": "song"}
COUNTS = {"2": 2, "3": 3, "4": 4, "Auto-detect": 0}


class Trainer(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        self.title("Singer Trainer - teach RVC-GUI to tell backing singers apart")
        self.an = None
        self.labels = []
        self.checked = []
        self.k = 0
        self.sel = None
        self.pps = 40.0
        self.backing = None
        self.song_key = None
        self.song_path = None
        self.dirty = False
        self.trained = None
        self.play_start = None
        self.busy = False
        import torch
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        top = ctk.CTkFrame(self)
        top.pack(fill="x", padx=10, pady=(10, 4))
        ctk.CTkLabel(top, text="Song file:").grid(row=0, column=0, padx=6, pady=6, sticky="w")
        self.file_entry = ctk.CTkEntry(top, width=420)
        self.file_entry.grid(row=0, column=1, padx=6, pady=6)
        ctk.CTkButton(top, text="Browse", width=80, command=self.browse).grid(row=0, column=2, padx=6)
        ctk.CTkLabel(top, text="The file is:").grid(row=0, column=3, padx=(16, 6))
        self.kind_menu = ctk.CTkOptionMenu(top, values=list(INPUT_KINDS))
        self.kind_menu.set("Vocals (lead + backing)")
        self.kind_menu.grid(row=0, column=4, padx=6)
        ctk.CTkLabel(top, text="Backing singers:").grid(row=0, column=5, padx=(16, 6))
        self.count_menu = ctk.CTkOptionMenu(top, values=list(COUNTS), width=110)
        self.count_menu.set("3")
        self.count_menu.grid(row=0, column=6, padx=6)
        self.find_btn = ctk.CTkButton(top, text="Find voice pieces", command=self.find, fg_color="green")
        self.find_btn.grid(row=0, column=7, padx=10)
        self.status = ctk.CTkLabel(self, text=self.intro_text(), anchor="w", justify="left")
        self.status.pack(fill="x", padx=16)

        mid = ctk.CTkFrame(self)
        mid.pack(fill="both", expand=True, padx=10, pady=4)
        bar = ctk.CTkFrame(mid, fg_color="transparent")
        bar.pack(fill="x")
        ctk.CTkLabel(bar, text="Click a piece to hear it.  1-6 = put it on that singer's row,  N = new singer,  "
                               "X = two singers at once / not sure,  Space = again,  O = original backing,  "
                               "Left/Right = previous/next").pack(side="left", padx=6)
        ctk.CTkButton(bar, text="-", width=30, command=lambda: self.zoom(1 / 1.5)).pack(side="right", padx=2)
        ctk.CTkButton(bar, text="+", width=30, command=lambda: self.zoom(1.5)).pack(side="right", padx=2)
        ctk.CTkLabel(bar, text="Zoom").pack(side="right", padx=4)
        cf = tk.Frame(mid, bg="#202020")
        cf.pack(fill="both", expand=True, padx=6, pady=6)
        self.canvas = tk.Canvas(cf, height=330, bg="#202020", highlightthickness=0)
        sb = tk.Scrollbar(cf, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(xscrollcommand=sb.set)
        self.canvas.pack(fill="both", expand=True)
        sb.pack(fill="x")
        self.canvas.bind("<Button-1>", self.on_click)

        row = ctk.CTkFrame(self)
        row.pack(fill="x", padx=10, pady=4)
        self.info = ctk.CTkLabel(row, text="", anchor="w", justify="left", width=520)
        self.info.pack(side="left", padx=8)
        ctk.CTkButton(row, text="Save labels", command=self.save_labels).pack(side="right", padx=6)
        ctk.CTkButton(row, text="Mark all as checked", command=self.check_all).pack(side="right", padx=6)
        self.play_row_menu = ctk.CTkOptionMenu(row, values=["Singer 1"], width=110)
        self.play_row_menu.pack(side="right", padx=6)
        ctk.CTkButton(row, text="Play all of", width=90, command=self.play_row).pack(side="right", padx=2)

        tr = ctk.CTkFrame(self)
        tr.pack(fill="x", padx=10, pady=(4, 10))
        ctk.CTkButton(tr, text="Train detector on all labelled songs", command=self.train).pack(side="left", padx=6, pady=8)
        self.use_btn = ctk.CTkButton(tr, text="Use this detector in RVC-GUI", command=self.use_detector, state="disabled")
        self.use_btn.pack(side="left", padx=6)
        ctk.CTkButton(tr, text="Regroup this song with it", command=self.regroup).pack(side="left", padx=6)
        self.train_info = ctk.CTkLabel(tr, text=self.store_text(), anchor="w", justify="left")
        self.train_info.pack(side="left", padx=12)

        for key in "123456":
            self.bind(key, lambda e, v=int(key) - 1: self.set_label(v))
        self.bind("n", lambda e: self.set_label(self.k))
        self.bind("x", lambda e: self.set_label(-1))
        self.bind("<space>", lambda e: self.play_sel())
        self.bind("o", lambda e: self.play_orig())
        self.bind("<Left>", lambda e: self.step(-1))
        self.bind("<Right>", lambda e: self.step(1))
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.geometry("1280x700")
        self.after(40, self.tick)

    # ------------------------------------------------------------ texts
    def intro_text(self):
        return ("Pick the same file you convert in RVC-GUI and press \"Find voice pieces\". Separation only, no "
                "conversion. Device: %s" % ("GPU" if str(self.device).startswith("cuda") else "CPU (slow)"))

    def store_text(self):
        import singer_detect
        songs = singer_detect.all_song_labels()
        X, G, L = singer_detect.training_set(songs)
        det = singer_detect.Detector()
        src = det.info.get("trained_on", "no detector file yet") if det.trained else "no detector file yet"
        return ("Labelled songs: %d (%d checked pieces).  Detector in use: %s" % (len(songs), len(X), src))

    def set_status(self, text):
        self.after(0, lambda: self.status.configure(text=text))

    # ------------------------------------------------------------ analysis
    def browse(self):
        p = filedialog.askopenfilename(filetypes=[("Audio", ["*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a"]), ("All", "*.*")])
        if p:
            self.file_entry.delete(0, tk.END)
            self.file_entry.insert(0, os.path.normpath(p))

    def find(self):
        if self.busy:
            return
        path = self.file_entry.get().strip().strip('"')
        if not os.path.isfile(path):
            self.status.configure(text="Pick a song file first.")
            return
        if self.dirty and self.an is not None:
            self.save_labels()
        self.busy = True
        self.find_btn.configure(state="disabled")
        threading.Thread(target=self._find, args=(path, INPUT_KINDS[self.kind_menu.get()],
                                                  COUNTS[self.count_menu.get()]), daemon=True).start()

    def _find(self, path, kind, n):
        try:
            import torch
            import song_pipeline
            import singer_detect
            import singer_sep
            song_pipeline.ensure_sep_deps()
            import roformer_sep as rs
            t0 = time.time()
            self.set_status("Loading the song...")
            x = song_pipeline.load_stereo(path)
            if kind == "song":
                if not rs.is_installed("instrumental"):
                    raise RuntimeError("Full-song splitting is not installed - run download_models.bat")
                self.set_status("Splitting off the instrumental...")
                x = x - rs.separate("instrumental", x, self.device)["instrumental"]
            if kind in ("song", "vocals"):
                self.set_status("Splitting lead and backing vocals...")
                backing = rs.separate("karaoke", x, self.device)["backing"]
            else:
                backing = x
            rs.unload_sep_models()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            key = singer_detect.file_key(path)
            saved = singer_detect.find_song_labels(key)
            if saved is not None:
                n = int(saved["n_singers"])
            self.set_status("Separating the backing voices...")
            an = singer_sep.analyze(backing, n, self.device, song_pipeline.SR, log=self.set_status, chunk_feats=True)
            if saved is not None:
                labels, k = singer_sep.labels_from_user(an, saved)
                checked = self._match_checked(an, saved)
                msg = "your saved labels loaded"
            else:
                labels, k = singer_sep.group_singers(an, n)
                checked = [False] * len(an.pieces)
                msg = "the detector's guess - check it by ear"
            singer_detect.unload()
            self.after(0, lambda: self._loaded(path, key, kind, n, backing, an, labels, k, checked,
                                               "%d voice pieces in %.0f s - %s." % (len(an.pieces), time.time() - t0, msg)))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.set_status("Failed: %s" % e)
        finally:
            self.busy = False
            self.after(0, lambda: self.find_btn.configure(state="normal"))

    @staticmethod
    def _match_checked(an, saved):
        out = []
        for p in an.pieces:
            ov = np.minimum(saved["f1"], p["f1"]) - np.maximum(saved["f0"], p["f0"])
            m = int(np.argmax(ov))
            out.append(bool(ov[m] > 0 and saved["checked"][m]))
        return out

    def _loaded(self, path, key, kind, n, backing, an, labels, k, checked, msg):
        self.song_path, self.song_key, self.kind, self.n_req = path, key, kind, n
        self.backing, self.an = backing, an
        self.labels, self.checked = list(labels), list(checked)
        self.k = max(k, max([l for l in labels if l >= 0], default=-1) + 1)
        self.order = sorted(range(len(an.pieces)), key=lambda j: (an.pieces[j]["f0"], an.pieces[j]["i"]))
        self.sel = self.order[0] if self.order else None
        self.dirty = False
        self.status.configure(text=msg)
        self.update_rows_menu()
        self.draw()
        self.update_info()

    # ------------------------------------------------------------ drawing
    def rows(self):
        return self.k + 1  # + "not sure" row

    def row_y(self, lab):
        r = self.k if lab < 0 else lab
        h = 300.0 / self.rows()
        return 22 + r * h, 22 + (r + 1) * h - 3

    def draw(self):
        c = self.canvas
        c.delete("all")
        if self.an is None:
            return
        import singer_sep
        dur = self.an.n24 / float(singer_sep.MODEL_SR)
        w = int(dur * self.pps) + 60
        c.configure(scrollregion=(0, 0, w, 330))
        for t in range(0, int(dur) + 1, 5):
            c.create_line(t * self.pps, 14, t * self.pps, 330, fill="#2c2c2c")
            c.create_text(t * self.pps + 2, 7, text="%d:%02d" % (t // 60, t % 60), fill="#888888", anchor="w", font=("Arial", 8))
        for r in range(self.rows()):
            y0, y1 = self.row_y(r if r < self.k else -1)
            c.create_text(4, y0 + 2, anchor="nw", fill="#aaaaaa", font=("Arial", 9),
                          text=("Singer %d" % (r + 1)) if r < self.k else "Not sure / two at once")
        fr = singer_sep.FR / float(singer_sep.MODEL_SR)
        for j, p in enumerate(self.an.pieces):
            lab = self.labels[j]
            y0, y1 = self.row_y(lab)
            col = UNSURE_COLOR if lab < 0 else ROW_COLORS[lab % len(ROW_COLORS)]
            c.create_rectangle(p["f0"] * fr * self.pps, y0 + 14, max(p["f1"] * fr * self.pps, p["f0"] * fr * self.pps + 2), y1,
                               fill=col if self.checked[j] else "", outline=col, width=2, tags=("p%d" % j,))
        self.sel_box = c.create_rectangle(0, 0, 0, 0, outline="white", width=2)
        self.head = c.create_line(0, 14, 0, 14, fill="white", width=1)
        self.update_sel_box()

    def update_sel_box(self):
        if self.sel is None or self.an is None:
            return
        import singer_sep
        fr = singer_sep.FR / float(singer_sep.MODEL_SR)
        p = self.an.pieces[self.sel]
        y0, y1 = self.row_y(self.labels[self.sel])
        self.canvas.coords(self.sel_box, p["f0"] * fr * self.pps - 1, y0 + 12, p["f1"] * fr * self.pps + 1, y1 + 2)

    def zoom(self, f):
        self.pps = min(400.0, max(5.0, self.pps * f))
        self.draw()
        self.see()

    def see(self):
        if self.sel is None:
            return
        import singer_sep
        fr = singer_sep.FR / float(singer_sep.MODEL_SR)
        w = max(1.0, self.an.n24 / float(singer_sep.MODEL_SR) * self.pps)
        x = self.an.pieces[self.sel]["f0"] * fr * self.pps
        vis0, vis1 = self.canvas.xview()
        if not (vis0 * w + 40 < x < vis1 * w - 80):
            self.canvas.xview_moveto(max(0.0, (x - 200) / w))

    def update_rows_menu(self):
        vals = ["Singer %d" % (r + 1) for r in range(max(1, self.k))]
        self.play_row_menu.configure(values=vals)
        if self.play_row_menu.get() not in vals:
            self.play_row_menu.set(vals[0])

    def update_info(self):
        if self.an is None or self.sel is None:
            self.info.configure(text="")
            return
        import singer_sep
        fr = singer_sep.FR / float(singer_sep.MODEL_SR)
        p = self.an.pieces[self.sel]
        lab = self.labels[self.sel]
        self.info.configure(text="Piece %.2f-%.2f s: %s%s.   Checked %d of %d pieces." % (
            p["f0"] * fr, p["f1"] * fr, "not sure" if lab < 0 else "singer %d" % (lab + 1),
            "" if self.checked[self.sel] else " (guess)", sum(self.checked), len(self.checked)))

    # ------------------------------------------------------------ interaction
    def on_click(self, ev):
        if self.an is None:
            return
        import singer_sep
        fr = singer_sep.FR / float(singer_sep.MODEL_SR)
        x = self.canvas.canvasx(ev.x)
        y = ev.y
        best = None
        for j, p in enumerate(self.an.pieces):
            x0, x1 = p["f0"] * fr * self.pps, p["f1"] * fr * self.pps
            y0, y1 = self.row_y(self.labels[j])
            if x0 - 3 <= x <= x1 + 3 and y0 <= y <= y1 + 3:
                d = 0 if x0 <= x <= x1 else min(abs(x - x0), abs(x - x1))
                if best is None or d < best[0]:
                    best = (d, j)
        if best is not None:
            self.select(best[1])

    def select(self, j, play=True):
        self.sel = j
        self.update_sel_box()
        self.see()
        self.update_info()
        if play:
            self.play_sel()

    def step(self, d):
        if self.an is None or not self.order:
            return
        pos = self.order.index(self.sel) if self.sel in self.order else 0
        self.select(self.order[int(min(len(self.order) - 1, max(0, pos + d)))])

    def set_label(self, v):
        if self.an is None or self.sel is None:
            return
        if v >= MAX_ROWS:
            return
        if v >= self.k:
            self.k = v + 1
            self.update_rows_menu()
        self.labels[self.sel] = v
        self.checked[self.sel] = True
        self.dirty = True
        self.draw()
        self.update_info()
        self.step(1)

    def check_all(self):
        if self.an is None:
            return
        self.checked = [True] * len(self.checked)
        self.dirty = True
        self.draw()
        self.update_info()

    # ------------------------------------------------------------ playback
    def _play(self, arr, sr, t0, dur):
        if sd is None:
            self.status.configure(text="Audio playback is not available (sounddevice could not load).")
            return
        sd.stop()
        peak = float(np.abs(arr).max()) if len(arr) else 0.0
        sd.play(arr * (0.5 / peak if peak > 0 else 1.0), sr)
        self.play_start, self.play_from, self.play_len = time.time(), t0, dur

    def play_sel(self):
        if self.an is None or self.sel is None:
            return
        import singer_sep
        p = self.an.pieces[self.sel]
        a = singer_sep.piece_audio(self.an, p)
        self._play(a, singer_sep.MODEL_SR, p["f0"] * singer_sep.FR / float(singer_sep.MODEL_SR), len(a) / float(singer_sep.MODEL_SR))

    def play_orig(self):
        if self.backing is None or self.sel is None:
            return
        import singer_sep
        p = self.an.pieces[self.sel]
        t0, t1 = p["f0"] * singer_sep.FR / float(singer_sep.MODEL_SR), p["f1"] * singer_sep.FR / float(singer_sep.MODEL_SR)
        self._play(self.backing[:, int(t0 * 44100):int(t1 * 44100)].T, 44100, t0, t1 - t0)

    def play_row(self):
        """All pieces of one singer in the visible part of the timeline, one after another."""
        if self.an is None:
            return
        import singer_sep
        r = int(self.play_row_menu.get().split()[-1]) - 1
        fr = singer_sep.FR / float(singer_sep.MODEL_SR)
        w = self.an.n24 / float(singer_sep.MODEL_SR) * self.pps
        v0, v1 = self.canvas.xview()
        t0, t1 = v0 * w / self.pps, v1 * w / self.pps
        parts = [singer_sep.piece_audio(self.an, p) for j, p in enumerate(self.an.pieces)
                 if self.labels[j] == r and p["f1"] * fr > t0 and p["f0"] * fr < t1]
        if not parts:
            return
        gap = np.zeros(int(0.15 * singer_sep.MODEL_SR), np.float32)
        audio = np.concatenate([np.concatenate([a, gap]) for a in parts])
        self._play(audio, singer_sep.MODEL_SR, 0, 0)
        self.play_start = None

    def tick(self):
        try:
            if self.play_start is not None and self.an is not None:
                el = time.time() - self.play_start
                if el > self.play_len:
                    self.play_start = None
                    self.canvas.coords(self.head, 0, 14, 0, 14)
                else:
                    x = (self.play_from + el) * self.pps
                    self.canvas.coords(self.head, x, 14, x, 330)
            self.after(40, self.tick)
        except tk.TclError:
            pass

    # ------------------------------------------------------------ labels / training
    def save_labels(self):
        if self.an is None:
            return
        import singer_detect
        used = sorted(set(l for l in self.labels if l >= 0))
        remap = {l: n for n, l in enumerate(used)}
        labels = [remap[l] if l >= 0 else -1 for l in self.labels]
        path = singer_detect.label_path(self.song_key, self.song_path)
        n = self.n_req if self.n_req else max(1, len(used))
        singer_detect.save_song_labels(path, self.song_key, self.song_path, self.kind, n,
                                       self.an.pieces, labels, self.checked, an=self.an)
        self.dirty = False
        self.status.configure(text="Labels saved (%d checked pieces). RVC-GUI now uses them when it converts this "
                                   "song with %d backing singers." % (sum(self.checked), n))
        self.train_info.configure(text=self.store_text())

    def train(self):
        if self.busy:
            return
        if self.dirty and self.an is not None:
            self.save_labels()
        self.busy = True
        threading.Thread(target=self._train, daemon=True).start()

    def _train(self):
        try:
            import singer_detect
            import singer_sep
            songs = singer_detect.all_song_labels()
            X, G, L = singer_detect.training_set(songs)
            if len(set(G.tolist())) < 1 or len(X) < 10:
                self.set_status("Label at least one song first (check some pieces of two or more singers).")
                return
            cur = singer_detect.Detector()
            lines = []
            use_for_auto = False
            groups = sorted(set(G.tolist()))
            if len(groups) >= 2:
                # honest test: each song is judged by a detector trained without it
                b_s, b_d, a_s, a_d = [], [], [], []
                tr_m, tr_d = [], []
                for gi, g in enumerate(groups):
                    self.set_status("Testing on songs it didn't train on: %d / %d..." % (gi + 1, len(groups)))
                    tr = G != g
                    det = singer_detect.train_head(X[tr], G[tr], L[tr], init=cur, epochs=150, log=lambda *a: None)
                    s, d = singer_detect.pair_scores(cur, X[~tr], G[~tr], L[~tr])
                    b_s.append(s)
                    b_d.append(d)
                    s, d = singer_detect.pair_scores(det, X[~tr], G[~tr], L[~tr])
                    a_s.append(s)
                    a_d.append(d)
                    # the real thing: replay the automatic tracker on the held-out song with both fingerprints
                    m = singer_sep.tracking_score(songs[g], "mfcc")
                    t = singer_sep.tracking_score(songs[g], "detector", det)
                    if m is not None and t is not None:
                        tr_m.append(m)
                        tr_d.append(t)
                eb, _ = singer_detect.separability(np.concatenate(b_s), np.concatenate(b_d))
                ea, _ = singer_detect.separability(np.concatenate(a_s), np.concatenate(a_d))
                if eb is not None and ea is not None:
                    lines.append("On songs it didn't train on, same-or-different mistakes: %.0f%% before training, "
                                 "%.0f%% after (lower is better)." % (100 * eb, 100 * ea))
                if tr_m:
                    md, mm = float(np.mean(tr_d)), float(np.mean(tr_m))
                    use_for_auto = md > mm + 0.02
                    lines.append("Automatic tracking on those songs: %.0f%% of the singing on the right singer with the "
                                 "trained detector, %.0f%% with the built-in fingerprint - automatic mode will use %s." % (
                                     100 * md, 100 * mm, "the trained detector" if use_for_auto else
                                     "the built-in fingerprint (label more songs)"))
            self.set_status("Training on all %d labelled songs..." % len(groups))
            det = singer_detect.train_head(X, G, L, init=cur, log=lambda m: self.set_status(m.strip()))
            s, d = singer_detect.pair_scores(det, X, G, L)
            eer, th = singer_detect.separability(s, d)
            det.info = dict(join_threshold=float(th) - 0.15, group_threshold=float(th), eer=float(eer),
                            use_for_auto=bool(use_for_auto),
                            trained_on="VocalSet + your labels from %d song%s" % (len(groups), "" if len(groups) == 1 else "s"),
                            n_pieces=int(len(X)))
            self.trained = det
            lines.append("Trained on %d pieces from %d song%s." % (len(X), len(groups), "" if len(groups) == 1 else "s"))
            if len(groups) < 2:
                lines.append("Label a second song to see how well it does on songs it didn't train on.")
            msg = "  ".join(lines)
            self.after(0, lambda: (self.status.configure(text=msg), self.use_btn.configure(state="normal")))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.set_status("Training failed: %s" % e)
        finally:
            self.busy = False

    def use_detector(self):
        if self.trained is None:
            return
        import singer_detect
        if os.path.isfile(singer_detect.HEAD_PATH):
            bak = singer_detect.HEAD_PATH.replace(".npz", "_before_%s.npz" % time.strftime("%Y%m%d_%H%M%S"))
            shutil.copy2(singer_detect.HEAD_PATH, bak)
        self.trained.save(singer_detect.HEAD_PATH, **self.trained.info)
        self.use_btn.configure(state="disabled")
        self.status.configure(text="RVC-GUI now uses the new detector (the previous one was backed up in the detector folder).")
        self.train_info.configure(text=self.store_text())

    def regroup(self):
        """Re-guess the pieces you haven't checked, with the newly trained (or current) detector."""
        if self.an is None:
            return
        import singer_detect
        import singer_sep
        det = self.trained or singer_detect.Detector()
        for p in self.an.pieces:
            p["emb"] = det.embed(p["raw"]) if p["raw"] is not None else None
        self.an.det = det
        labels, k = singer_sep.group_singers(self.an, self.n_req)
        # keep what you checked; match the new groups to your rows by overlap
        mine = [(j, self.labels[j]) for j in range(len(labels)) if self.checked[j] and self.labels[j] >= 0]
        mapping = {}
        for g in range(k):
            votes = {}
            for j, l in mine:
                if labels[j] == g:
                    votes[l] = votes.get(l, 0) + 1
            if votes:
                mapping[g] = max(votes, key=votes.get)
        free = [r for r in range(max(k, self.k)) if r not in mapping.values()]
        for g in range(k):
            if g not in mapping:
                mapping[g] = free.pop(0) if free else g
        for j in range(len(labels)):
            if not self.checked[j]:
                self.labels[j] = mapping[labels[j]]
        self.k = max(self.k, max(self.labels) + 1)
        self.update_rows_menu()
        self.draw()
        self.update_info()
        self.status.configure(text="Unchecked pieces re-guessed with the %s detector." % ("new" if self.trained else "current"))

    def close(self):
        if self.dirty and self.an is not None:
            self.save_labels()
        if sd is not None:
            sd.stop()
        self.destroy()


if __name__ == "__main__":
    Trainer().mainloop()
