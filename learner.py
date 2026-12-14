"""Learning from your section ratings.

Every converted section is converted with known settings and has a passage type:
  part      lead | backing
  register  low (<200 Hz) | mid | high (>400 Hz)  - the pitch the MODEL has to sing, after transposing
  texture   clear | breathy                       - breathy = little clear pitch / low harmonicity

When you rate sections (0 = worst, 1 = best), every rating is compared with the average
rating of that conversion, so a hard song or a weaker model doesn't count against a setting.
For each setting value the learner estimates how much it raises or lowers your rating for
each passage type:
    voice model + passage type  ->  falls back to: all models + passage type  ->  all data
with each level shrunk toward the next while it has few ratings, so one rating never
swings a decision on its own.

Choosing settings for a new section:
  "best"    - the value with the best estimate; your own setting is only replaced when the
              gain is clearly larger than the rating noise
  "explore" - Thompson sampling: values with few ratings get tried now and then, the more
              ratings a value has the less it is tried unless it is good
Ratings are stored in learning/ratings.jsonl (one line per rated section), so the
estimates are always rebuilt from everything you have rated so far.
"""
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LEARN_DIR = os.path.join(HERE, "learning")
LOG_PATH = os.path.join(LEARN_DIR, "ratings.jsonl")

# tunable settings: kind, candidate values
#   delta: added to your own setting   abs: used as is (your own value is always a candidate)
PARAMS = {
    "index_rate": ("delta", [-0.2, 0.0, 0.2]),
    "protect": ("abs", [0.25, 0.33, 0.5]),
    "formant": ("delta", [-0.05, 0.0, 0.05]),
    "method": ("abs", ["rmvpe", "hybrid"]),
    "rms_mix": ("abs", [1.0, 0.6]),
}
NOISE_SD = 0.2      # typical spread of a rating around its song average
K_GLOBAL = 2.0      # pseudo-ratings pulling the all-data estimate toward 0
K_BUCKET = 3.0      # ... the passage-type estimate toward the all-data estimate
K_MODEL = 4.0       # ... the per-model estimate toward the passage-type estimate
BASE_BONUS = 0.01   # your own setting wins ties
EVIDENCE_Z = 1.0    # 'best known' needs a gain of about one standard error to leave your setting


def bucket_of(part, median_hz, breathy):
    reg = "low" if median_hz < 200 else ("high" if median_hz > 400 else "mid")
    return "%s/%s/%s" % (part, reg, "breathy" if breathy else "clear")


def candidates(param, base):
    """Candidate values for a setting given the user's own setting `base`.
    Returns (values, base_value) - for delta params values are deltas and base is 0."""
    kind, vals = PARAMS[param]
    if kind == "delta":
        return list(vals), 0.0
    if param == "method":
        if base not in ("rmvpe", "hybrid"):
            return [base], base
        return list(vals), base
    b = round(float(base), 2)
    out = sorted(set([round(float(v), 2) for v in vals] + [b]))
    return out, b


def apply_settings(choice, base):
    """Turn a choice {param: value} into actual pipeline settings, given base settings
    dict(index_rate, protect, formant, method, rms_mix)."""
    s = dict(base)
    for p, v in choice.items():
        kind = PARAMS[p][0]
        if kind == "delta":
            s[p] = base[p] + v
        else:
            s[p] = v
    s["index_rate"] = float(min(1.0, max(0.0, s["index_rate"])))
    s["formant"] = float(min(1.3, max(0.8, s["formant"])))
    s["protect"] = float(min(0.5, max(0.0, s["protect"])))
    s["rms_mix"] = float(min(1.0, max(0.0, s["rms_mix"])))
    return s


def _key(v):
    return v if isinstance(v, str) else "%.2f" % float(v)


class Learner:
    def __init__(self, log_path=LOG_PATH, rng=None):
        self.log_path = log_path
        self.rng = rng if rng is not None else np.random.default_rng()
        self.entries = []
        self.reload()

    # ---------------------------------------------------------------- data
    def reload(self):
        self.entries = []
        if os.path.isfile(self.log_path):
            with open(self.log_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            self.entries.append(json.loads(line))
                        except ValueError:
                            pass
        self._rebuild()

    def add_session(self, rows, session_id=None):
        """rows: list of dict(model, part, bucket, choice{param: value}, score 0..1, weight).
        All rows of one rating pass share a session id (their average is the baseline)."""
        if not rows:
            return 0
        session_id = session_id or "%d" % int(time.time() * 1000)
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            for r in rows:
                e = dict(r)
                e["session"] = session_id
                e["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
                e["choice"] = {p: _key(v) for p, v in r["choice"].items()}
                f.write(json.dumps(e) + "\n")
                self.entries.append(e)
        self._rebuild()
        return len(rows)

    def replace_session(self, session_id, rows):
        """Store the ratings of one conversion, replacing any earlier ratings of it
        (so rating the same conversion again updates instead of counting twice)."""
        kept = [e for e in self.entries if e.get("session") != session_id]
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        tmp = self.log_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for e in kept:
                f.write(json.dumps(e) + "\n")
        os.replace(tmp, self.log_path)
        self.entries = kept
        n = self.add_session(rows, session_id) if rows else 0
        if not rows:
            self._rebuild()
        return n

    def _rebuild(self):
        """Aggregate weighted residuals: stats[(level, param, value)] = [sum_w, sum_w_res]."""
        self.stats = {}
        sessions = {}
        for e in self.entries:
            s = sessions.setdefault(e["session"], [0.0, 0.0])
            w = float(e.get("weight", 1.0))
            s[0] += w
            s[1] += w * float(e["score"])
        for e in self.entries:
            sw, sws = sessions[e["session"]]
            if sw <= 0:
                continue
            res = float(e["score"]) - sws / sw
            w = float(e.get("weight", 1.0))
            for p, v in e["choice"].items():
                for level in (("all",), ("bucket", e["bucket"]),
                              ("model", e.get("model", ""), e["bucket"])):
                    st = self.stats.setdefault((level, p, v), [0.0, 0.0])
                    st[0] += w
                    st[1] += w * res
        self.n_rated = len(self.entries)
        self.n_sessions = len(sessions)

    # ---------------------------------------------------------------- estimates
    def estimate(self, param, value, bucket, model):
        """(effect, effective number of ratings) for one setting value in one passage type."""
        v = _key(value)
        w0, s0 = self.stats.get((("all",), param, v), [0.0, 0.0])
        g = s0 / (w0 + K_GLOBAL)
        w1, s1 = self.stats.get((("bucket", bucket), param, v), [0.0, 0.0])
        b = (s1 + K_BUCKET * g) / (w1 + K_BUCKET)
        w2, s2 = self.stats.get((("model", model, bucket), param, v), [0.0, 0.0])
        m = (s2 + K_MODEL * b) / (w2 + K_MODEL)
        n_eff = w2 + 0.5 * w1 + 0.25 * w0
        return m, n_eff

    def choose(self, base, bucket, model, mode="best"):
        """Pick a value per setting. base = user's settings dict(index_rate, protect, formant,
        method, rms_mix). Returns {param: value} (delta params as deltas)."""
        choice = {}
        for p in PARAMS:
            vals, base_v = candidates(p, base[p])
            base_est, base_n = self.estimate(p, base_v, bucket, model)
            best_v, best_s = base_v, -1e9
            for v in vals:
                est, n = self.estimate(p, v, bucket, model)
                is_base = _key(v) == _key(base_v)
                if mode == "explore":
                    score = est + (BASE_BONUS if is_base else 0.0)
                    score += self.rng.normal(0.0, NOISE_SD / math.sqrt(n + 1.0))
                else:
                    # leave your own setting only when the gain clearly beats the rating noise
                    se = NOISE_SD * math.sqrt(1.0 / (n + 1.0) + 1.0 / (base_n + 1.0))
                    score = est if is_base else est - EVIDENCE_Z * se
                if score > best_s:
                    best_v, best_s = v, score
            choice[p] = best_v
        return choice

    def summary(self, model=None, min_n=2.0):
        """Human-readable list of what has been learned so far."""
        names = {"index_rate": "index rate", "protect": "protect", "formant": "formant shift",
                 "method": "pitch method", "rms_mix": "volume mix"}
        lines = []
        buckets = sorted({e["bucket"] for e in self.entries})
        for b in buckets:
            parts = []
            for p in PARAMS:
                vals = sorted({v for (lvl, pp, v) in self.stats if pp == p and lvl[0] == "bucket" and lvl[1] == b})
                if len(vals) < 2:
                    continue
                ests = sorted(((self.estimate(p, v, b, model or "")[0], v) for v in vals), reverse=True)
                best_v = ests[0][1]
                n = self.stats.get((("bucket", b), p, best_v), [0, 0])[0]
                gain = ests[0][0] - ests[-1][0]
                if n < min_n or gain <= 0.02:
                    continue
                if PARAMS[p][0] == "delta":
                    shown = "your setting" if abs(float(best_v)) < 1e-9 else "your setting %+.2f" % float(best_v)
                else:
                    shown = best_v
                parts.append("%s: %s (+%.2f, %d ratings)" % (names[p], shown, gain, round(n)))
            if parts:
                lines.append("%-24s %s" % (b, ";  ".join(parts)))
        return lines
