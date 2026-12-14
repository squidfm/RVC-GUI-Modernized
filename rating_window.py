"""Rating window: score the sections of a conversion from 0 (worst) to 1 (best).

Click a section (or use Left/Right) to hear it, O plays the same stretch of the original,
keys 1-5 rate 0 / 0.25 / 0.5 / 0.75 / 1 and move on, the slider gives finer steps.
"Save & learn" stores the ratings and updates what the learner knows.
"""
import json
import os
import time
import tkinter as tk

import numpy as np
import customtkinter as ctk

try:
    import sounddevice as sd
except Exception:  # no audio device / PortAudio missing
    sd = None


def score_color(v):
    if v is None:
        return "#3a3a3a"
    v = float(min(1, max(0, v)))
    if v < 0.5:
        r, g = 200, int(60 + 2 * v * 140)
    else:
        r, g = int(200 - (v - 0.5) * 2 * 160), 200
    return "#%02x%02x%02x" % (r, g, 60)


class RatingWindow(ctk.CTkToplevel):
    def __init__(self, master, sections_path, learner, on_saved=None):
        super().__init__(master)
        import soundfile as sf
        self.path = sections_path
        self.learner = learner
        self.on_saved = on_saved
        with open(sections_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.units = self.data["units"]
        self.ratings = {int(k): float(v) for k, v in self.data.get("ratings", {}).items()}
        audio, self.sr = sf.read(self.data["output"], dtype="float32", always_2d=True)
        self.audio = audio
        self.orig = None
        self.orig_sr = None
        self.dur = len(audio) / float(self.sr)
        self.sel = 0
        self.play_start = None
        self.play_from = 0.0
        self.play_len = 0.0
        self.title("Rate conversion - %s" % os.path.basename(self.data["output"]))

        top = ctk.CTkFrame(self)
        top.pack(fill="x", padx=10, pady=(10, 0))
        ctk.CTkLabel(top, text="Click a section to hear it.  1-5 = rate 0 / 0.25 / 0.5 / 0.75 / 1 and go on,  "
                               "Space = play again,  O = original,  Left/Right = previous/next").pack(side="left")
        ctk.CTkButton(top, text="-", width=30, command=lambda: self.zoom(1 / 1.5)).pack(side="right", padx=2)
        ctk.CTkButton(top, text="+", width=30, command=lambda: self.zoom(1.5)).pack(side="right", padx=2)
        ctk.CTkLabel(top, text="Zoom").pack(side="right", padx=4)

        cf = tk.Frame(self, bg="#202020")
        cf.pack(fill="x", padx=10, pady=8)
        self.canvas = tk.Canvas(cf, height=170, bg="#202020", highlightthickness=0)
        self.scroll = tk.Scrollbar(cf, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(xscrollcommand=self.scroll.set)
        self.canvas.pack(fill="x")
        self.scroll.pack(fill="x")
        self.canvas.bind("<Button-1>", self.on_click)
        self.pps = max(8.0, 1000.0 / max(self.dur, 1e-3))  # pixels per second

        mid = ctk.CTkFrame(self)
        mid.pack(fill="x", padx=10)
        ctk.CTkButton(mid, text="< Prev", width=70, command=lambda: self.select(self.sel - 1, True)).pack(side="left", padx=4, pady=6)
        ctk.CTkButton(mid, text="Play", width=70, command=self.play_sel).pack(side="left", padx=4)
        ctk.CTkButton(mid, text="Original", width=80, command=self.play_orig).pack(side="left", padx=4)
        ctk.CTkButton(mid, text="Stop", width=60, command=self.stop).pack(side="left", padx=4)
        ctk.CTkButton(mid, text="Next >", width=70, command=lambda: self.select(self.sel + 1, True)).pack(side="left", padx=4)
        self.slider = ctk.CTkSlider(mid, from_=0, to=1, number_of_steps=20, width=200,
                                    command=lambda v: self.set_rating(round(v, 2), advance=False))
        self.slider.pack(side="left", padx=(20, 4))
        self.rating_label = ctk.CTkLabel(mid, text="not rated", width=80)
        self.rating_label.pack(side="left")
        for i, v in enumerate((0, 0.25, 0.5, 0.75, 1)):
            ctk.CTkButton(mid, text="%g" % v, width=40, fg_color=score_color(v), text_color="black",
                          command=lambda v=v: self.set_rating(v)).pack(side="left", padx=2)
        ctk.CTkButton(mid, text="Clear", width=50, command=self.clear_rating).pack(side="left", padx=6)
        self.autoplay = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(mid, text="Play next after rating", variable=self.autoplay).pack(side="left", padx=10)

        self.info = ctk.CTkLabel(self, text="", justify="left", anchor="w")
        self.info.pack(fill="x", padx=14, pady=(4, 0))

        bot = ctk.CTkFrame(self)
        bot.pack(fill="both", expand=True, padx=10, pady=10)
        self.count_label = ctk.CTkLabel(bot, text="")
        self.count_label.pack(side="top", anchor="w", padx=6)
        ctk.CTkButton(bot, text="Save & learn", fg_color="green", command=self.save).pack(side="top", anchor="w", padx=6, pady=6)
        self.learned = ctk.CTkTextbox(bot, height=150, width=900)
        self.learned.pack(side="top", fill="both", expand=True, padx=6, pady=(0, 6))
        self.show_learned()

        for key, v in zip("12345", (0, 0.25, 0.5, 0.75, 1)):
            self.bind(key, lambda e, v=v: self.set_rating(v))
        self.bind("<space>", lambda e: self.play_sel())
        self.bind("o", lambda e: self.play_orig())
        self.bind("<Left>", lambda e: self.select(self.sel - 1, True))
        self.bind("<Right>", lambda e: self.select(self.sel + 1, True))
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.draw()
        self.select(0, False)
        self.after(50, self.tick)
        self.focus_force()

    # ------------------------------------------------------------ drawing
    def zoom(self, f):
        self.pps = min(400.0, max(2.0, self.pps * f))
        self.draw()
        self.see(self.sel)

    def draw(self):
        c = self.canvas
        c.delete("all")
        w = int(self.dur * self.pps) + 1
        h = 170
        c.configure(scrollregion=(0, 0, w, h))
        for i, u in enumerate(self.units):
            x0, x1 = u["start"] * self.pps, u["end"] * self.pps
            c.create_rectangle(x0, 18, x1, h, fill=score_color(self.ratings.get(i)), outline="#202020",
                               tags=("unit", "u%d" % i))
            c.create_text((x0 + x1) / 2, 9, text=str(i + 1), fill="#bbbbbb", font=("Arial", 8))
        mono = self.audio.mean(axis=1)
        spp = max(1, int(self.sr / self.pps))
        n = len(mono) // spp
        if n > 0:
            blk = mono[:n * spp].reshape(n, spp)
            mx, mn = blk.max(axis=1), blk.min(axis=1)
            peak = max(1e-6, float(np.abs(mono).max()))
            midy, amp = (18 + h) / 2, (h - 22) / 2
            pts = []
            for x in range(n):
                pts += [x, midy - mx[x] / peak * amp, x, midy - mn[x] / peak * amp]
            for x in range(0, len(pts), 4000):
                seg = pts[x:x + 4000]
                if len(seg) >= 4:
                    c.create_line(*seg, fill="#e8e8e8", width=1)
        self.sel_box = c.create_rectangle(0, 18, 0, h, outline="white", width=2)
        self.head = c.create_line(0, 18, 0, h, fill="#4aa3ff", width=2)
        self.update_sel_box()

    def update_sel_box(self):
        if not self.units:
            return
        u = self.units[self.sel]
        self.canvas.coords(self.sel_box, u["start"] * self.pps, 18, u["end"] * self.pps, 170)

    def see(self, i):
        w = max(1.0, self.dur * self.pps)
        u = self.units[i]
        frac = max(0.0, (u["start"] * self.pps - 100) / w)
        self.canvas.xview_moveto(frac)

    # ------------------------------------------------------------ selection / rating
    def unit_at(self, t):
        for i, u in enumerate(self.units):
            if u["start"] <= t < u["end"]:
                return i
        return len(self.units) - 1

    def on_click(self, ev):
        x = self.canvas.canvasx(ev.x)
        self.select(self.unit_at(x / self.pps), True)

    def select(self, i, play):
        if not self.units:
            return
        self.sel = int(min(len(self.units) - 1, max(0, i)))
        self.update_sel_box()
        self.see(self.sel)
        r = self.ratings.get(self.sel)
        self.slider.set(r if r is not None else 0.5)
        self.rating_label.configure(text=("%.2f" % r) if r is not None else "not rated")
        self.update_info()
        if play:
            self.play_sel()

    def update_info(self):
        u = self.units[self.sel]
        parts = [p for p in self.data["parts"] if min(u["end"], p["end"]) - max(u["start"], p["start"]) > 0.05]
        desc = []
        for p in parts:
            st = p["settings"]
            desc.append("%s: %s, pitch %+d, index %.2f, protect %.2f, formant %.2f, %s, volume mix %.1f%s" % (
                p["part"] + ("" if p.get("channel") is None else (" L", " R")[p["channel"]]), p["bucket"].split("/", 1)[1],
                p["shift"], st["index_rate"], st["protect"], st["formant"], st["method"], st["rms_mix"],
                "" if not p.get("median_hz") else ", ~%d Hz" % p["median_hz"]))
        self.info.configure(text="Section %d of %d   %.2f - %.2f s\n%s" % (
            self.sel + 1, len(self.units), u["start"], u["end"], "\n".join(desc[:4])))
        self.count_label.configure(text="Rated %d of %d sections" % (len(self.ratings), len(self.units)))

    def set_rating(self, v, advance=True):
        self.ratings[self.sel] = float(v)
        self.canvas.itemconfigure("u%d" % self.sel, fill=score_color(v))
        self.rating_label.configure(text="%.2f" % v)
        self.update_info()
        if advance and self.sel < len(self.units) - 1:
            self.select(self.sel + 1, self.autoplay.get())

    def clear_rating(self):
        self.ratings.pop(self.sel, None)
        self.canvas.itemconfigure("u%d" % self.sel, fill=score_color(None))
        self.rating_label.configure(text="not rated")
        self.update_info()

    # ------------------------------------------------------------ playback
    def _play(self, arr, sr, t0, dur):
        if sd is None:
            self.info.configure(text="Audio playback is not available (sounddevice could not load).")
            return
        sd.stop()
        sd.play(arr, sr)
        self.play_start, self.play_from, self.play_len = time.time(), t0, dur

    def play_sel(self):
        u = self.units[self.sel]
        a, b = int(u["start"] * self.sr), int(u["end"] * self.sr)
        self._play(self.audio[a:b], self.sr, u["start"], u["end"] - u["start"])

    def play_orig(self):
        if self.orig is None:
            try:
                from song_pipeline import load_stereo
                self.orig_sr = 44100
                self.orig = load_stereo(self.data["input"], self.orig_sr).T
            except Exception as e:
                self.info.configure(text="Could not load the original: %s" % e)
                return
        u = self.units[self.sel]
        a, b = int(u["start"] * self.orig_sr), int(u["end"] * self.orig_sr)
        self._play(self.orig[a:b], self.orig_sr, u["start"], u["end"] - u["start"])

    def stop(self):
        if sd is not None:
            sd.stop()
        self.play_start = None

    def tick(self):
        try:
            if self.play_start is not None:
                el = time.time() - self.play_start
                if el > self.play_len:
                    self.play_start = None
                    self.canvas.coords(self.head, 0, 18, 0, 18)
                else:
                    x = (self.play_from + el) * self.pps
                    self.canvas.coords(self.head, x, 18, x, 170)
            self.after(40, self.tick)
        except tk.TclError:
            pass

    # ------------------------------------------------------------ saving / learning
    def save(self):
        import sectioned
        self.data["ratings"] = {str(k): v for k, v in sorted(self.ratings.items())}
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1)
        rows = sectioned.ratings_to_rows(self.data)
        n = self.learner.replace_session(os.path.abspath(self.data["output"]), rows)
        self.count_label.configure(text="Saved %d ratings - the learner now has %d rated sections from %d conversions"
                                   % (len(self.ratings), self.learner.n_rated, self.learner.n_sessions))
        self.show_learned()
        if self.on_saved:
            self.on_saved(n)

    def show_learned(self):
        lines = self.learner.summary()
        self.learned.configure(state="normal")
        self.learned.delete("1.0", "end")
        self.learned.insert("end", "What it has learned so far (setting value that rated best per passage type, "
                                   "and how much better than the worst):\n")
        self.learned.insert("end", "\n".join(lines) if lines else
                            "Nothing yet - rate a few conversions in Explore mode and save.")
        self.learned.configure(state="disabled")

    def close(self):
        self.stop()
        self.destroy()


def open_rating_window(master, sections_path, learner, on_saved=None):
    return RatingWindow(master, sections_path, learner, on_saved)
