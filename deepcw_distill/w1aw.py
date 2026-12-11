"""Real-keying evaluation set from the ARRL W1AW code-practice archive.

    python -m deepcw_distill.w1aw fetch --out data/w1aw/raw --per-speed 2
    python -m deepcw_distill.w1aw build --raw data/w1aw/raw --out data/w1aw/eval.npz

fetch downloads (mp3, txt) pairs from https://www.arrl.org/<speed>-wpm-code-archive,
newest first. The files are ARRL's: keep them local, do not redistribute.

build cuts every run into <= 11.5 s segments with their exact text:

1. The teacher decodes the whole run (12 s windows, 6 s hop, centre frames kept),
   giving a time for every emitted character.
2. The transcript is normalised to the model's 41 characters. Characters outside
   the vocabulary (= < + - ' ...) are sent as prosigns/punctuation, so words that
   contain them are never put inside a segment.
3. Transcript and teacher output are aligned (difflib); matched characters get times.
4. Segments are runs of whole words. Cuts are placed in the middle of the word gap
   (found from the audio envelope) next to the boundary words.
5. A segment is kept only if the teacher's local disagreement with the transcript
   (unmatched transcript chars + unmatched decoded chars inside it) is at most
   --max-mismatch. This removes text/audio discrepancies (headers, edits), but also
   biases the set slightly towards audio the teacher already gets right; clean
   teacher CER on the kept set is printed so the effect is visible.

The set stores clean audio (int16, 3200 Hz). load_eval() adds white noise at the
requested SNRs exactly like data.fixed_eval_set, so results are comparable.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

from .synth import CHAR_TO_ID, FS, noise_for_snr

BASE = "https://www.arrl.org"
SPEEDS = ["5", "7-5", "10", "13", "15", "18", "20", "25", "30", "35", "40"]
# 5 and 7.5 WPM are sent with Farnsworth spacing: letter gaps are as long as word
# gaps, so a decoder trained on 12-40 WPM inserts spaces between letters (teacher
# CER ~55% at 5 WPM). Leave them out unless asked for.
DEFAULT_SPEEDS = ["10", "13", "15", "18", "20", "25", "30", "35", "40"]
UA = {"User-Agent": "deepcw-distill/0.1 (research script)"}
WINDOW_S = 11.5
FRAME_S = 0.03  # encoder output frame (2 input hops of 48 samples)
OOV = "#"


# ----------------------------------------------------------------------------- fetch

def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def list_runs(speed: str) -> list[tuple[str, str, str]]:
    """[(date YYMMDD, mp3 url, txt url)] for one archive page, newest first."""
    html = _get(f"{BASE}/{speed}-wpm-code-archive").decode("utf-8", "replace")
    mp3, txt = {}, {}
    for href in re.findall(r'href="((?:https?://www\.arrl\.org)?/files/file/Morse/Archive/[^"]+\.(?:mp3|txt))"',
                           html, re.I):
        url = BASE + href[href.index("/files/"):]
        name = href.rsplit("/", 1)[-1]
        m = re.match(r"(\d{6})_", name)
        if not m:
            continue
        (mp3 if href.lower().endswith(".mp3") else txt).setdefault(m.group(1), url)
    dates = sorted(set(mp3) & set(txt), reverse=True)
    return [(d, mp3[d], txt[d]) for d in dates]


def fetch(a):
    out = Path(a.out)
    speeds = a.speeds.split(",") if a.speeds else DEFAULT_SPEEDS
    for sp in speeds:
        runs = list_runs(sp)
        print(f"{sp} WPM: {len(runs)} runs listed")
        if not runs:
            raise SystemExit(f"no (mp3, txt) pairs found on {BASE}/{sp}-wpm-code-archive; page layout changed?")
        d = out / f"{sp.replace('-', '.')}wpm"
        d.mkdir(parents=True, exist_ok=True)
        for date, mu, tu in runs[a.skip: a.skip + a.per_speed]:
            for url, ext in ((mu, "mp3"), (tu, "txt")):
                p = d / f"{date}.{ext}"
                if p.exists():
                    continue
                p.write_bytes(_get(url))
                print("  ", p, p.stat().st_size)
                time.sleep(a.delay)


# ----------------------------------------------------------------------------- build

def load_audio(path: Path) -> np.ndarray:
    """Any format libsndfile reads (wav, mp3, flac) -> mono float32 at 3200 Hz."""
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(x.mean(1), sr)


def resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == FS:
        return x.astype(np.float32)
    if sr > FS:  # windowed-sinc low-pass at 0.45*FS before decimating
        fc = 0.45 * FS / sr
        n = np.arange(-128, 129)
        h = 2 * fc * np.sinc(2 * fc * n) * np.hamming(len(n))
        x = np.convolve(x, h / h.sum(), mode="same")
    m = int(round(len(x) * FS / sr))
    return np.interp(np.arange(m) * sr / FS, np.arange(len(x)), x).astype(np.float32)


def normalise_text(raw: str) -> str:
    """Upper-case, one space between words, out-of-vocabulary chars -> '#'."""
    t = raw.replace("\x1a", " ").upper()
    t = " ".join(t.split())
    return "".join(c if c in CHAR_TO_ID else OOV for c in t)


def teacher_logprobs(teacher, audio: np.ndarray, device, win_s: float = 12.0, hop_s: float = 6.0) -> np.ndarray:
    """Teacher log-probs for a long recording: overlapping windows, keep centre frames."""
    import torch
    from .features import spectrogram
    win, hop = int(win_s * FS), int(hop_s * FS)
    assert hop % 96 == 0, "hop must be a whole number of encoder frames"
    hf = hop // 96  # encoder frames per hop
    total = int(np.ceil(len(audio) / 96))
    k = max(1, int(np.ceil(max(len(audio) - win, 0) / hop)) + 1)
    x = np.pad(audio, (0, (k - 1) * hop + win - len(audio)))
    outs = []
    with torch.no_grad():
        for i in range(0, k, 16):
            b = np.stack([x[j * hop: j * hop + win] for j in range(i, min(k, i + 16))])
            outs.append(teacher(spectrogram(torch.from_numpy(b).to(device))).float().cpu().numpy())
    lp = np.concatenate(outs)  # [k, F, C]
    g = np.arange(total)
    w = np.clip((g - hf // 2) // hf, 0, k - 1)
    return lp[w, g - w * hf]


def greedy_timed(lp: np.ndarray) -> tuple[str, np.ndarray]:
    """CTC greedy decode with the frame of each emitted char (spaces collapsed)."""
    from .synth import BLANK, CHARS
    ids = lp.argmax(-1)
    chars, frames, prev = [], [], -1
    for t, i in enumerate(ids):
        i = int(i)
        if i != prev and i != BLANK:
            c = CHARS[i]
            if not (c == " " and (not chars or chars[-1] == " ")):
                chars.append(c); frames.append(t)
        prev = i
    while chars and chars[-1] == " ":
        chars.pop(); frames.pop()
    return "".join(chars), np.array(frames, dtype=np.int64)


def silent_runs(audio: np.ndarray, block_s: float = 0.005, rel: float = 0.1) -> list[tuple[float, float]]:
    """(start_s, end_s) of key-up intervals from the clean audio envelope."""
    b = int(block_s * FS)
    n = len(audio) // b
    e = np.sqrt((audio[: n * b].reshape(n, b) ** 2).mean(1))
    on = e > rel * np.percentile(e, 99.5)
    runs, i = [], 0
    while i < n:
        if not on[i]:
            j = i
            while j < n and not on[j]:
                j += 1
            runs.append((i * block_s, j * block_s))
            i = j
        else:
            i += 1
    return runs


def _gap_cut(runs, lo: float, hi: float, latest: bool) -> float | None:
    """Middle of the word gap in (lo, hi): among silences >= 0.6x the longest one
    there, the latest (cut before a word) or earliest (cut after a word)."""
    cand = [(max(s, lo), min(e, hi)) for s, e in runs if e > lo and s < hi]
    cand = [(s, e) for s, e in cand if e - s > 0]
    if not cand:
        return None
    longest = max(e - s for s, e in cand)
    ok = [(s, e) for s, e in cand if e - s >= 0.6 * longest]
    s, e = ok[-1] if latest else ok[0]
    return 0.5 * (s + e)


def segment_run(audio: np.ndarray, ref: str, hyp: str, hyp_t: np.ndarray, max_dur: float, max_mismatch: float):
    """Yield (start_s, end_s, text, mismatch) for one recording."""
    ref_t = np.full(len(ref), -1.0)
    hyp_matched = np.zeros(len(hyp), bool)
    for blk in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_matching_blocks():
        ref_t[blk.a: blk.a + blk.size] = hyp_t[blk.b: blk.b + blk.size] * FRAME_S
        hyp_matched[blk.b: blk.b + blk.size] = True
    hyp_time = hyp_t * FRAME_S
    nonspace = np.array([c != " " for c in hyp], bool)
    runs = silent_runs(audio)
    dur = len(audio) / FS

    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", ref)]

    def clean(w):
        s, e = words[w]
        return OOV not in ref[s:e]

    def cut_before(w):
        t = ref_t[words[w][0]]
        if t < 0:
            return None
        prev = hyp_time[(hyp_time < t - 1e-6) & nonspace]
        return _gap_cut(runs, prev[-1] if len(prev) else 0.0, t, latest=True)

    def cut_after(w):
        t = ref_t[words[w][1] - 1]
        if t < 0:
            return None
        nxt = hyp_time[(hyp_time > t + 1e-6) & nonspace]
        return _gap_cut(runs, t, nxt[0] if len(nxt) else dur, latest=False)

    i = 0
    while i < len(words):
        st = cut_before(i) if clean(i) else None
        if st is None:
            i += 1
            continue
        best = None
        j = i
        while j < len(words) and clean(j):
            en = cut_after(j)
            if en is not None:
                if en - st > max_dur:
                    break
                best = (j, en)
            j += 1
        if best is None:
            i += 1
            continue
        j, en = best
        a, b = words[i][0], words[j][1]
        text = ref[a:b]
        miss = int(((ref_t[a:b] < 0) & np.array([c != " " for c in text])).sum())
        inside = (hyp_time >= st) & (hyp_time <= en) & nonspace & ~hyp_matched
        mm = (miss + int(inside.sum())) / max(len(text.replace(" ", "")), 1)
        if mm <= max_mismatch:
            yield st, en, text, mm
        i = j + 1


def build(a):
    import torch
    from .decode import cer, greedy
    from .features import spectrogram
    from .teacher import load_teacher

    device = torch.device(a.device)
    teacher = load_teacher(a.teacher).to(device)
    n_win = int(WINDOW_S * FS)
    lead = int(0.25 * FS)
    clips, texts, meta = [], [], []
    for mp3 in sorted(Path(a.raw).rglob("*.mp3")):
        txt = mp3.with_suffix(".txt")
        if not txt.exists():
            continue
        wpm = float(mp3.parent.name.replace("wpm", ""))
        audio = load_audio(mp3)
        ref = normalise_text(txt.read_text(errors="replace"))
        hyp, hyp_f = greedy_timed(teacher_logprobs(teacher, audio, device))
        kept = skipped = 0
        for st, en, text, mm in segment_run(audio, ref, hyp, hyp_f, a.max_dur, a.max_mismatch):
            seg = audio[int(st * FS): int(en * FS)]
            if len(seg) + lead > n_win:
                continue
            x = np.zeros(n_win, np.float32)
            x[lead: lead + len(seg)] = seg
            x *= 0.9 / max(np.abs(x).max(), 1e-9)
            clips.append(x); texts.append(text)
            meta.append({"source": str(mp3.relative_to(a.raw)), "wpm": wpm, "start_s": round(st, 3),
                         "end_s": round(en, 3), "mismatch": round(mm, 3)})
            kept += 1
        covered = sum(len(t) for t in texts[len(texts) - kept:])
        print(f"{mp3.relative_to(a.raw)}: {len(audio) / FS:.0f} s, ref {len(ref)} chars, "
              f"{kept} segments covering {covered} chars ({100 * covered / max(len(ref), 1):.0f}%)")
    if not clips:
        raise SystemExit("no segments built")
    audio = np.stack(clips)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, audio=(audio * 32767).astype(np.int16), text=np.array(texts), meta=json.dumps(meta))

    hyps = []
    with torch.no_grad():
        for i in range(0, len(audio), 16):
            lp = teacher(spectrogram(torch.from_numpy(audio[i: i + 16]).to(device)))
            hyps += [greedy(o) for o in lp.float().cpu().numpy()]
    by_wpm: dict[float, list[int]] = {}
    for k, m in enumerate(meta):
        by_wpm.setdefault(m["wpm"], []).append(k)
    print(f"wrote {out}: {len(texts)} segments, {sum(map(len, texts))} chars")
    print(f"teacher CER on clean segments: {cer(hyps, texts):.2f}% (" + ", ".join(
        f"{w:g}wpm {cer([hyps[k] for k in ks], [texts[k] for k in ks]):.1f}% n={len(ks)}"
        for w, ks in sorted(by_wpm.items())) + ")")


# ----------------------------------------------------------------------------- load

def load_eval(path: str | Path, snrs: list[float], seed: int = 1234, max_clips: int | None = None,
              wpm: tuple[float, float] | None = None) -> dict:
    """{snr: (audio [N, 36800] float32, texts)} in the format of data.fixed_eval_set.
    SNR >= 90 means the clean recording (no noise added)."""
    z = np.load(path)
    audio = z["audio"].astype(np.float32) / 32767
    texts = [str(t) for t in z["text"]]
    meta = json.loads(str(z["meta"]))
    idx = np.arange(len(texts))
    if wpm is not None:
        idx = np.array([i for i in idx if wpm[0] <= meta[i]["wpm"] <= wpm[1]], dtype=np.int64)
    if max_clips is not None and len(idx) > max_clips:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_clips, replace=False))
    audio, texts = audio[idx], [texts[i] for i in idx]
    out = {}
    for snr in snrs:
        if snr >= 90:
            out[snr] = (audio.copy(), texts)
            continue
        rr = np.random.default_rng([seed, int(snr * 10) + 1000])
        noisy = []
        for c in audio:
            x = c + noise_for_snr(rr, c, snr)
            noisy.append((x / np.abs(x).max() * 0.9).astype(np.float32))
        out[snr] = (np.stack(noisy), texts)
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download (mp3, txt) pairs from the ARRL archive")
    f.add_argument("--out", default="data/w1aw/raw")
    f.add_argument("--speeds", help=f"comma list of {','.join(SPEEDS)} (default: {','.join(DEFAULT_SPEEDS)})")
    f.add_argument("--per-speed", type=int, default=2, help="runs per speed, newest first")
    f.add_argument("--skip", type=int, default=0, help="skip the newest N runs (e.g. to fetch a training split)")
    f.add_argument("--delay", type=float, default=1.0, help="seconds between downloads")
    b = sub.add_parser("build", help="cut runs into labelled <= 11.5 s segments")
    b.add_argument("--raw", default="data/w1aw/raw")
    b.add_argument("--out", default="data/w1aw/eval.npz")
    b.add_argument("--teacher", default="third_party/deepcw-engine/model.onnx")
    b.add_argument("--max-dur", type=float, default=11.0, help="max segment length in seconds")
    b.add_argument("--max-mismatch", type=float, default=0.1)
    b.add_argument("--device", default="cpu")
    a = ap.parse_args()
    fetch(a) if a.cmd == "fetch" else build(a)


if __name__ == "__main__":
    main()
