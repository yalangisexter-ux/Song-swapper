#!/usr/bin/env python3
"""
Voice Swapper — swap male/female singing vocals in a song with reference voices.

Pipeline
--------
1. Separate song -> vocals + instrumental
   (BS-RoFormer via `audio-separator` preferred, HTDemucs fallback,
    or pre-separated --vocals/--instrumental files)
2. Detect male / female vocal segments (F0 tracking + hysteresis smoothing)
3. Convert each segment with the matching reference voice only:
   male segment -> male reference, female segment -> female reference.
   References come from --male-ref/--female-ref, or from a dataset folder:
       dataset/male/*.wav     (male reference voice clips)
       dataset/female/*.wav   (female reference voice clips)
   Reference gender is auto-detected from pitch; a mismatch with the
   folder/flag it was given as prints a WARNING (never silently crossed).
   A gender with no reference is kept ORIGINAL (never confused/crossed).
4. Loudness-match converted segments to the original segment RMS,
   crossfade them back onto the vocal timeline, remix with instrumental.
   Named stems are written: male_vocals.wav, female_vocals.wav, music.wav.

Voice conversion backends
------------------------
seedvc : Seed-VC zero-shot singing VC (44.1k, F0-conditioned).
         Reference = 10-30s clean voice clip. No training needed.
         Needs a Seed-VC checkout: --seedvc-dir or $SEEDVC_DIR
         (Kaggle notebook clones it automatically).
rvc    : RVC via a user command template (needs a *trained* model per
         voice, not just a reference clip). Placeholders:
         {source} {output} {model} {pitch}
copy   : passthrough (smoke tests / separation+remix only).

Only numpy + ffmpeg are required for the core; heavy models are optional
extras so `--check` / `--dry-run` work anywhere.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import wave
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

SR = 44100


# ---------------------------------------------------------------- audio io
def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r


def decode_to_wav(src: Path, dst: Path, sr: int = SR, mono: bool = False) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", src, "-ar", sr]
    if mono:
        cmd += ["-ac", "1"]
    cmd += ["-c:a", "pcm_s16le", dst]
    run(cmd)
    return dst


def read_wav(path: Path):
    """Return (float32 array shape [n, ch] in [-1,1], sample_rate)."""
    with wave.open(str(path), "rb") as w:
        n, ch, sw, sr = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(n)
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        raise ValueError(f"unsupported sample width {sw} in {path}")
    return data.reshape(-1, ch), sr


def write_wav(path: Path, data: np.ndarray, sr: int = SR):
    path.parent.mkdir(parents=True, exist_ok=True)
    if data.ndim == 1:
        data = data[:, None]
    pcm = np.clip(data, -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(data.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def to_stereo(data: np.ndarray) -> np.ndarray:
    if data.shape[1] == 2:
        return data
    if data.shape[1] == 1:
        return np.repeat(data, 2, axis=1)
    return data[:, :2]


def fit_length(data: np.ndarray, n: int) -> np.ndarray:
    if len(data) >= n:
        return data[:n]
    return np.pad(data, ((0, n - len(data)), (0, 0)))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


# ---------------------------------------------------------------- separation
def separate(song: Path, work: Path, model: str = "bs_roformer") -> tuple[Path, Path]:
    """Return (vocals_wav, instrumental_wav)."""
    work.mkdir(parents=True, exist_ok=True)
    if shutil.which("audio-separator"):
        ckpt = {
            "bs_roformer": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "mel_roformer": "mel_band_roformer_kim_ft_unwa.ckpt",
            "htdemucs": "htdemucs_ft.yaml",
        }.get(model, model)
        out = work / "sep"
        out.mkdir(exist_ok=True)
        run(["audio-separator", song, "-m", ckpt, "--output_format", "WAV",
             "--output_dir", out, "--use_native_fp16"])
        files = sorted(out.glob("*.wav"))
        voc = [f for f in files if "(vocals)" in f.name.lower()]
        inst = [f for f in files if "(instrumental)" in f.name.lower() or "(no_vocals)" in f.name.lower()]
        if voc and inst:
            return (decode_to_wav(voc[0], work / "vocals.wav"),
                    decode_to_wav(inst[0], work / "instrumental.wav"))
        raise RuntimeError(f"audio-separator output not recognised: {[f.name for f in files]}")
    if shutil.which("demucs"):
        out = work / "demucs"
        run(["demucs", "-n", "htdemucs_ft", "--two-stems=vocals", "-o", out, song])
        hits = list(out.rglob("vocals.wav"))
        if hits:
            d = hits[0].parent
            return (decode_to_wav(d / "vocals.wav", work / "vocals.wav"),
                    decode_to_wav(d / "no_vocals.wav", work / "instrumental.wav"))
    raise RuntimeError(
        "No separator found. Install one:\n"
        "  pip install 'audio-separator[gpu]'   # BS-RoFormer (best vocals)\n"
        "  pip install demucs                   # HTDemucs fallback\n"
        "or pass pre-separated --vocals and --instrumental files."
    )


# ---------------------------------------------------------------- gender segments
@dataclass
class Segment:
    start: float
    end: float
    gender: str          # male | female | unknown | silence
    median_f0: float = 0.0
    confidence: float = 0.0


def frame_f0(x: np.ndarray, sr: int, fmin=60.0, fmax=600.0) -> float:
    """Autocorrelation F0 for one frame; 0 if unvoiced."""
    if rms(x) < 0.01:
        return 0.0
    x = x - np.mean(x)
    x = x * np.hanning(len(x))
    corr = np.correlate(x, x, mode="full")[len(x) - 1:]
    if corr[0] <= 0:
        return 0.0
    corr = corr / corr[0]
    lo, hi = int(sr / fmax), int(sr / fmin)
    hi = min(hi, len(corr) - 1)
    if hi <= lo:
        return 0.0
    lag = lo + int(np.argmax(corr[lo:hi]))
    if corr[lag] < 0.45:          # not periodic enough -> unvoiced/noise
        return 0.0
    # parabolic interpolation for sub-sample lag
    if 0 < lag < len(corr) - 1:
        a, b, c = corr[lag - 1], corr[lag], corr[lag + 1]
        denom = a - 2 * b + c
        if denom != 0:
            lag = lag + 0.5 * (a - c) / denom
    return sr / lag


def detect_segments(vocals_mono: np.ndarray, sr: int,
                    male_max=165.0, female_min=185.0,
                    win=0.5, hop=0.25, min_seg=1.2) -> list[Segment]:
    """
    Windowed median-F0 gender classification with hysteresis.
    Ambiguous windows (165-185 Hz, falsetto/low female overlap zone)
    inherit the neighbouring confident label instead of flip-flopping.
    Overlapping male+female duet windows usually read ambiguous/unknown
    and are left original unless --force is used (honest limitation).
    """
    frame = int(0.046 * sr)               # ~46 ms analysis frame
    labels, f0s, times = [], [], []
    t = 0.0
    dur = len(vocals_mono) / sr
    while t < dur:
        seg = vocals_mono[int(t * sr):int((t + win) * sr)]
        vals = []
        for s in range(0, max(1, len(seg) - frame), frame // 2):
            f = frame_f0(seg[s:s + frame], sr)
            if f > 0:
                vals.append(f)
        med = float(np.median(vals)) if len(vals) >= 3 else 0.0
        energy = rms(seg) if len(seg) else 0.0
        if energy < 0.008 or med == 0:
            lab = "silence"
        elif med <= male_max:
            lab = "male"
        elif med >= female_min:
            lab = "female"
        else:
            lab = "unknown"
        labels.append(lab); f0s.append(med); times.append(t)
        t += hop

    # hysteresis: unknown takes nearest confident label within 2 s
    for i, lab in enumerate(labels):
        if lab != "unknown":
            continue
        for d in range(1, 9):
            cand = [labels[j] for j in (i - d, i + d)
                    if 0 <= j < len(labels) and labels[j] in ("male", "female")]
            if cand:
                labels[i] = cand[0]
                break

    # merge runs, drop/merge runs shorter than min_seg into neighbours
    segs: list[Segment] = []
    for lab, f0, tt in zip(labels, f0s, times):
        if segs and segs[-1].gender == lab:
            segs[-1].end = tt + win
        else:
            segs.append(Segment(tt, tt + win, lab, f0))
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, s in enumerate(segs):
            if s.gender != "silence" and (s.end - s.start) < min_seg:
                nb = segs[i - 1] if i > 0 else segs[i + 1]
                if nb.gender != "silence":
                    nb.start = min(nb.start, s.start); nb.end = max(nb.end, s.end)
                    segs.pop(i); changed = True; break
    # recompute median f0 + confidence per segment
    for s in segs:
        vals = [f for f, tt in zip(f0s, times) if s.start <= tt < s.end and f > 0]
        s.median_f0 = round(float(np.median(vals)), 1) if vals else 0.0
        s.start, s.end = round(s.start, 3), round(min(s.end, dur), 3)
        s.confidence = round(len(vals) / max(1, (s.end - s.start) / hop), 2)
    return [s for s in segs if s.end > s.start]


def present_genders(segs: list[Segment], min_seconds=2.0) -> dict:
    tot = {"male": 0.0, "female": 0.0, "unknown": 0.0}
    for s in segs:
        if s.gender in tot:
            tot[s.gender] += s.end - s.start
    return {g: round(v, 2) for g, v in tot.items() if v >= min_seconds or g == "unknown" and v > 0}


# ---------------------------------------------------------------- conversion
def convert_seedvc(src: Path, ref: Path, out: Path, seedvc_dir: Path,
                   steps=30, semitone=0, cfg=0.7) -> Path:
    inf = seedvc_dir / "inference.py"
    if not inf.exists():
        raise RuntimeError(f"Seed-VC not found at {seedvc_dir}. Clone it:\n"
                           "  git clone https://github.com/Plachtaa/seed-vc\n"
                           "  pip install -r seed-vc/requirements.txt\n"
                           "then pass --seedvc-dir seed-vc (Kaggle notebook does this).")
    outdir = out.parent / (out.stem + "_seedvc")
    outdir.mkdir(parents=True, exist_ok=True)
    run([sys.executable, inf, "--source", src, "--target", ref,
         "--output", outdir, "--diffusion-steps", steps,
         "--f0-condition", "True", "--semi-tone-shift", semitone,
         "--inference-cfg-rate", cfg, "--fp16", "True"], cwd=seedvc_dir)
    wavs = sorted(outdir.rglob("*.wav"), key=lambda p: p.stat().st_mtime)
    if not wavs:
        raise RuntimeError("Seed-VC produced no wav output")
    return decode_to_wav(wavs[-1], out)


def convert_rvc(src: Path, ref: Path, out: Path, cmd_template: str,
                model: str, semitone=0) -> Path:
    if not cmd_template:
        raise RuntimeError("RVC backend needs --rvc-cmd template with {source} {output} {model} {pitch}")
    if not model:
        raise RuntimeError("RVC needs a trained model per voice: --male-rvc-model / --female-rvc-model "
                           "(a reference clip alone is not enough for RVC; use seedvc for zero-shot).")
    cmd = cmd_template.format(source=src, output=out, model=model, pitch=semitone, reference=ref)
    run(["bash", "-lc", cmd])
    if not out.exists():
        raise RuntimeError("RVC command produced no output file")
    return decode_to_wav(out, out.with_suffix(".conv.wav"))


def convert(src, ref, out, args, gender, semitone):
    if args.backend == "copy":
        return decode_to_wav(src, out)
    if args.backend == "seedvc":
        d = Path(args.seedvc_dir or os.environ.get("SEEDVC_DIR", "seed-vc"))
        return convert_seedvc(src, ref, out, d, args.diffusion_steps, semitone, args.cfg)
    if args.backend == "rvc":
        model = args.male_rvc_model if gender == "male" else args.female_rvc_model
        return convert_rvc(src, ref, out, args.rvc_cmd, model, semitone)
    raise ValueError(args.backend)


def ref_median_f0(ref: Path, work: Path) -> float:
    mono = decode_to_wav(ref, work / f"ref_{ref.stem}_mono.wav", mono=True)
    data, sr = read_wav(mono)
    x = data[:, 0]
    vals = []
    frame = int(0.046 * sr)
    for s in range(0, max(1, len(x) - frame), frame):
        f = frame_f0(x[s:s + frame], sr)
        if f > 0:
            vals.append(f)
    return float(np.median(vals)) if vals else 0.0


# ---------------------------------------------------------------- dataset refs
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}
GENDERS = ("male", "female")
STEM_NAMES = {"male": "male_vocals.wav", "female": "female_vocals.wav",
              "music": "music.wav"}


def find_dataset_refs(dataset_dir) -> dict:
    """dataset/male/* and dataset/female/* -> first audio clip per gender."""
    refs = {"male": None, "female": None}
    if not dataset_dir:
        return refs
    root = Path(dataset_dir)
    for gender in GENDERS:
        folder = root / gender
        if folder.is_dir():
            clips = sorted(f for f in folder.iterdir()
                           if f.is_file() and f.suffix.lower() in AUDIO_EXTS)
            if clips:
                refs[gender] = str(clips[0])
    return refs


def resolve_refs(args) -> dict:
    """Explicit --male-ref/--female-ref win; else dataset/male|female/."""
    from_dataset = find_dataset_refs(getattr(args, "dataset", None))
    refs = {}
    for gender in GENDERS:
        refs[gender] = getattr(args, f"{gender}_ref", None) or from_dataset[gender]
        setattr(args, f"{gender}_ref", refs[gender])
    return refs


def classify_gender_f0(f0: float, male_max=165.0, female_min=185.0) -> str:
    if not f0:
        return "unknown"
    if f0 <= male_max:
        return "male"
    if f0 >= female_min:
        return "female"
    return "unknown"


def ref_gender_warning(gender: str, ref, median_f0: float,
                       male_max=165.0, female_min=185.0):
    """Warning string if a reference clip's pitch contradicts its label."""
    detected = classify_gender_f0(median_f0, male_max, female_min)
    if detected in GENDERS and detected != gender:
        return (f"WARNING: {gender} reference {ref} sounds {detected} "
                f"(median F0 {median_f0:.0f} Hz) — check it is in the right "
                f"dataset/{gender}/ folder / --{gender}-ref flag. "
                f"It will still be used as the {gender} voice.")
    return None


def build_gender_stems(vocals_st: np.ndarray, segs, sr: int) -> dict:
    """Split vocal timeline into male_vocals / female_vocals (silence else)."""
    stems = {g: np.zeros_like(vocals_st) for g in GENDERS}
    fade = max(1, int(0.03 * sr))
    for s in segs:
        if s.gender not in stems:
            continue
        ia = max(0, int(s.start * sr)); ib = min(len(vocals_st), int(s.end * sr))
        if ib <= ia:
            continue
        seg = vocals_st[ia:ib].copy()
        n = min(fade, len(seg) // 2)
        if n > 0:
            ramp = np.linspace(0, 1, n, dtype=np.float32)[:, None]
            seg[:n] *= ramp; seg[-n:] *= ramp[::-1]
        stems[s.gender][ia:ib] = seg
    return stems


def write_stems(stems_dir, vocals_st, instrumental_st, segs, sr) -> dict:
    """Write male_vocals.wav, female_vocals.wav, music.wav; return paths."""
    stems_dir = Path(stems_dir); stems_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for gender, data in build_gender_stems(vocals_st, segs, sr).items():
        paths[gender] = stems_dir / STEM_NAMES[gender]
        write_wav(paths[gender], data, sr)
    paths["music"] = stems_dir / STEM_NAMES["music"]
    write_wav(paths["music"], fit_length(to_stereo(instrumental_st), len(vocals_st)), sr)
    return paths


# ---------------------------------------------------------------- main pipeline
def build_plan(args, segs):
    refs = {"male": args.male_ref, "female": args.female_ref}
    plan = []
    for s in segs:
        action = "keep_original"
        if s.gender in refs and refs[s.gender]:
            action = f"convert_to_{s.gender}_ref"
        elif s.gender in refs and not refs[s.gender]:
            action = f"keep_original_no_{s.gender}_ref"
        label = f"{s.gender} vocals" if s.gender in GENDERS else s.gender
        plan.append({**asdict(s), "label": label, "action": action})
    return plan


def main(argv=None):
    p = argparse.ArgumentParser(description="Swap male/female singing vocals with reference voices, remix with music.")
    p.add_argument("--song", help="input song (music+vocals), wav/mp3/...")
    p.add_argument("--vocals", help="pre-separated vocals wav (skip separation)")
    p.add_argument("--instrumental", help="pre-separated instrumental/music wav")
    p.add_argument("--male-ref", help="male reference voice clip (10-30s clean, no music)")
    p.add_argument("--female-ref", help="female reference voice clip (10-30s clean, no music)")
    p.add_argument("--dataset", help="dataset folder with male/ and female/ reference "
                                     "subfolders: dataset/male/*.wav, dataset/female/*.wav")
    p.add_argument("--stems-dir", help="where to write male_vocals.wav, female_vocals.wav, "
                                       "music.wav (default: <work-dir>/stems)")
    p.add_argument("--output", default="swapped_song.wav")
    p.add_argument("--work-dir", default="voice_swap_work")
    p.add_argument("--separator", default="bs_roformer",
                   choices=["bs_roformer", "mel_roformer", "htdemucs"],
                   help="separation model via audio-separator")
    p.add_argument("--backend", default="seedvc", choices=["seedvc", "rvc", "copy"])
    p.add_argument("--seedvc-dir", help="Seed-VC checkout dir (or $SEEDVC_DIR)")
    p.add_argument("--diffusion-steps", type=int, default=30, help="Seed-VC steps, 30-50 for singing")
    p.add_argument("--cfg", type=float, default=0.7)
    p.add_argument("--rvc-cmd", help="RVC command template {source} {output} {model} {pitch}")
    p.add_argument("--male-rvc-model"); p.add_argument("--female-rvc-model")
    p.add_argument("--pitch", default="0",
                   help="semitone shift: 0 (keep melody, default), auto (match ref range), or number")
    p.add_argument("--male-max-hz", type=float, default=165.0)
    p.add_argument("--female-min-hz", type=float, default=185.0)
    p.add_argument("--force", choices=["male", "female", "both"],
                   help="skip detection: treat all vocals as this gender (both=convert unknown/duet with... requires manual segments)")
    p.add_argument("--segments", help="JSON file overriding detected segments [{start,end,gender}]")
    p.add_argument("--vocal-gain-db", type=float, default=0.0)
    p.add_argument("--loudnorm", action="store_true", help="ffmpeg loudnorm final mix to -14 LUFS")
    p.add_argument("--separate-only", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="separate+detect+print plan, no conversion")
    p.add_argument("--check", action="store_true", help="validate inputs/environment and exit")
    args = p.parse_args(argv)

    resolve_refs(args)
    if args.check:
        print("ffmpeg:", shutil.which("ffmpeg") or "MISSING")
        print("audio-separator:", shutil.which("audio-separator") or "not installed (pip install 'audio-separator[gpu]')")
        print("demucs:", shutil.which("demucs") or "not installed")
        d = Path(args.seedvc_dir or os.environ.get("SEEDVC_DIR", "seed-vc"))
        print("seed-vc:", d if (d / "inference.py").exists() else f"not found at {d} (git clone https://github.com/Plachtaa/seed-vc)")
        for name, f in [("song", args.song), ("male_ref", args.male_ref), ("female_ref", args.female_ref)]:
            if f:
                print(name, f, "OK" if Path(f).exists() else "MISSING FILE")
        if args.dataset:
            print("dataset:", args.dataset,
                  "male/ ->", args.male_ref, "| female/ ->", args.female_ref)
        if not args.male_ref and not args.female_ref:
            print("WARNING: no reference voice given (--male-ref/--female-ref "
                  "or --dataset with dataset/male/ + dataset/female/)")
        import tempfile
        for gender in GENDERS:
            ref = getattr(args, f"{gender}_ref")
            if ref and Path(ref).exists() and shutil.which("ffmpeg"):
                with tempfile.TemporaryDirectory() as td:
                    f0 = ref_median_f0(Path(ref), Path(td))
                print(f"{gender} reference median F0 {f0:.0f} Hz "
                      f"-> detected {classify_gender_f0(f0, args.male_max_hz, args.female_min_hz)}")
                warn = ref_gender_warning(gender, ref, f0, args.male_max_hz, args.female_min_hz)
                if warn:
                    print(warn)
        return 0

    if not args.song and not (args.vocals and args.instrumental):
        p.error("give --song, or pre-separated --vocals + --instrumental")
    if not args.male_ref and not args.female_ref and not args.separate_only and not args.dry_run:
        p.error("give at least one reference: --male-ref/--female-ref "
                "or --dataset (dataset/male/, dataset/female/)")
    if args.dataset and not Path(args.dataset).is_dir():
        p.error(f"dataset folder not found: {args.dataset}")
    for f in [args.song, args.vocals, args.instrumental, args.male_ref, args.female_ref]:
        if f and not Path(f).exists():
            p.error(f"file not found: {f}")

    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    if args.vocals and args.instrumental:
        vocals = decode_to_wav(Path(args.vocals), work / "vocals.wav")
        instrumental = decode_to_wav(Path(args.instrumental), work / "instrumental.wav")
    else:
        vocals, instrumental = separate(Path(args.song), work, args.separator)
    print(f"vocals={vocals} instrumental={instrumental}")

    voc, sr = read_wav(vocals)
    voc_st = to_stereo(voc)
    mono = voc_st.mean(axis=1)
    dur = len(voc_st) / sr

    if args.segments:
        segs = [Segment(float(s["start"]), float(s["end"]), s["gender"])
                for s in json.loads(Path(args.segments).read_text())]
    elif args.force in ("male", "female"):
        segs = [Segment(0.0, dur, args.force)]
    else:
        segs = detect_segments(mono, sr, args.male_max_hz, args.female_min_hz)

    present = present_genders(segs)
    plan = build_plan(args, segs)
    (work / "plan.json").write_text(json.dumps(
        {"duration_s": round(dur, 2), "present_seconds": present, "segments": plan}, indent=2))
    print(f"duration={dur:.1f}s present={present}")
    for row in plan:
        if row["gender"] != "silence":
            print(f"  {row['start']:7.2f}-{row['end']:7.2f}s {row['gender']:7s} "
                  f"f0={row['median_f0']:6.1f}Hz -> {row['action']}")
    if "male" in present and not args.male_ref:
        print("NOTE: male vocals present, no --male-ref -> male kept ORIGINAL")
    if "female" in present and not args.female_ref:
        print("NOTE: female vocals present, no --female-ref -> female kept ORIGINAL")
    refs = {"male": Path(args.male_ref) if args.male_ref else None,
            "female": Path(args.female_ref) if args.female_ref else None}
    ref_wav = {g: decode_to_wav(r, work / f"ref_{g}.wav", mono=True) if r else None
               for g, r in refs.items()}
    ref_f0 = {g: ref_median_f0(r, work) if r else 0.0 for g, r in refs.items()}
    ref_info = {}
    for gender in GENDERS:
        if refs[gender]:
            warn = ref_gender_warning(gender, refs[gender], ref_f0[gender],
                                      args.male_max_hz, args.female_min_hz)
            ref_info[gender] = {"file": str(refs[gender]),
                                "median_f0": round(ref_f0[gender], 1),
                                "detected_gender": classify_gender_f0(
                                    ref_f0[gender], args.male_max_hz, args.female_min_hz),
                                "warning": warn}
            print(f"{gender} reference: {refs[gender]} "
                  f"(median F0 {ref_f0[gender]:.0f} Hz, "
                  f"detected {ref_info[gender]['detected_gender']})")
            if warn:
                print(warn)
    plan_doc = json.loads((work / "plan.json").read_text())
    plan_doc["references"] = ref_info
    (work / "plan.json").write_text(json.dumps(plan_doc, indent=2))

    stems_dir = Path(args.stems_dir) if args.stems_dir else work / "stems"
    if args.dry_run or args.separate_only:
        inst0, _ = read_wav(instrumental)
        paths = write_stems(stems_dir, voc_st, inst0, segs, sr)
        print("stems:", {k: str(v) for k, v in paths.items()})
        print(f"{'dry-run' if args.dry_run else 'separation'} done, "
              f"plan written to {work/'plan.json'}")
        return 0

    out_voc = voc_st.copy()                      # start from original: unconverted stays exact
    pad, fade = 0.25, int(0.08 * sr)
    for i, s in enumerate(segs):
        if s.gender not in refs or not refs[s.gender]:
            continue
        a = max(0.0, s.start - pad); b = min(dur, s.end + pad)
        ia, ib = int(a * sr), int(b * sr)
        seg_path = work / f"seg_{i:03d}_{s.gender}_src.wav"
        write_wav(seg_path, voc_st[ia:ib], sr)
        if args.pitch == "auto" and s.median_f0 > 0 and ref_f0[s.gender] > 0:
            semi = int(round(12 * math.log2(ref_f0[s.gender] / s.median_f0)))
            semi = max(-12, min(12, semi))
        else:
            try: semi = int(args.pitch)
            except ValueError: semi = 0
        conv_path = work / f"seg_{i:03d}_{s.gender}_conv.wav"
        print(f"converting segment {i} {s.gender} {s.start:.2f}-{s.end:.2f}s pitch={semi:+d}st")
        convert(seg_path, ref_wav[s.gender], conv_path, args, s.gender, semi)
        conv, _ = read_wav(conv_path)
        conv = fit_length(to_stereo(conv), ib - ia)
        # loudness match to original segment (clamped, avoids pumping)
        g = rms(voc_st[ia:ib]) / max(rms(conv), 1e-6)
        conv *= max(0.4, min(2.5, g))
        # crossfade only at segment edges, full converted in the middle
        alpha = np.ones((ib - ia, 1), dtype=np.float32)
        core_a, core_b = int((s.start - a) * sr), int((s.end - a) * sr)
        alpha[:core_a] = 0; alpha[core_b:] = 0
        for lo, hi, up in [(core_a - fade, core_a, True), (core_b, core_b + fade, False)]:
            lo2, hi2 = max(0, lo), min(len(alpha), hi)
            if hi2 > lo2:
                ramp = np.linspace(0, 1, hi2 - lo2, dtype=np.float32)[:, None]
                alpha[lo2:hi2] = ramp if up else 1 - ramp
        out_voc[ia:ib] = out_voc[ia:ib] * (1 - alpha) + conv * alpha

    new_vocals = work / "vocals_swapped.wav"
    write_wav(new_vocals, out_voc, sr)
    inst, _ = read_wav(instrumental)
    inst = fit_length(to_stereo(inst), len(out_voc))
    gain = 10 ** (args.vocal_gain_db / 20)
    mix = inst + out_voc * gain
    peak = np.max(np.abs(mix))
    if peak > 0.98:
        mix *= 0.98 / peak
    raw_mix = work / "mix_raw.wav"
    write_wav(raw_mix, mix, sr)

    out = Path(args.output)
    if args.loudnorm or out.suffix.lower() != ".wav":
        filt = ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"] if args.loudnorm else []
        run(["ffmpeg", "-y", "-v", "error", "-i", raw_mix, *filt, out])
    else:
        shutil.copy(raw_mix, out)
    paths = write_stems(stems_dir, out_voc, inst, segs, sr)
    print("stems:", {k: str(v) for k, v in paths.items()})
    print(f"DONE -> {out}  (plan: {work/'plan.json'}, swapped vocals: {new_vocals})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
