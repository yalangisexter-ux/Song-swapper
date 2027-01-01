# Voice Swapper 🎤🔁

Give a song (music + vocals) and new reference voice(s). It separates
vocals/music, detects **male vs female** vocal parts, swaps each part
with the matching reference voice — same timing, melody and expression —
and remixes with the original music.

**No gender confusion rule:** male parts only ever go to `--male-ref`,
female parts only to `--female-ref`. If a gender is present in the song
but you gave no reference for it, that part stays **original**.

| Song has | You give | Result |
|---|---|---|
| Male only | male ref | Male swapped |
| Female only | female ref | Female swapped |
| Male + Female | both refs | Both swapped |
| Male + Female | only male ref | Male swapped, female original |
| Male + Female | only female ref | Female swapped, male original |

## Dataset naming (male / female)

Reference voices live in explicitly named folders — the folder is the
gender label:

```
dataset/
  male/      male reference clips   (first audio file is used)
  female/    female reference clips (first audio file is used)
```

```bash
python voice_swapper.py --song song.mp3 --dataset dataset --seedvc-dir seed-vc
```

`--male-ref` / `--female-ref` still work and override the dataset.
Each reference clip's gender is **auto-detected from pitch**; if a clip
in `dataset/male/` sounds female (or vice versa) a `WARNING` is printed
before swapping, so mis-filed clips are caught — genders are never
silently crossed.

Output stems are always written with fixed names
(`<work-dir>/stems/`, or `--stems-dir`):

- `male_vocals.wav` — male vocal parts only (swapped if male ref given)
- `female_vocals.wav` — female vocal parts only (swapped if female ref given)
- `music.wav` — instrumental/music stem

Segments in the plan are labeled `male vocals` / `female vocals`.

## How it works

1. **Separation** — BS-RoFormer (via `audio-separator`, best vocal
   quality) or HTDemucs fallback → vocals + music
   (`male_vocals.wav` / `female_vocals.wav` / `music.wav` stems).
   Pre-separated stems also accepted (`--vocals` / `--instrumental`).
2. **Male/female detection** — F0 (pitch) tracking per 0.5 s window,
   median pitch + hysteresis smoothing (male ≤165 Hz, female ≥185 Hz,
   ambiguous zone inherits neighbour label, short blips merged).
   Inspect/edit the plan before converting with `--dry-run` /
   `--segments plan.json`.
3. **Voice conversion** — Seed-VC zero-shot singing VC (44.1 kHz,
   F0-conditioned, so melody/timing/expression are preserved).
   Reference = **10–30 s clean voice, no music** (singing ref best,
   speaking works). No training needed.
   RVC backend also supported via command template (needs a trained
   RVC model per voice — a reference clip alone is not enough for RVC).
4. **Remix** — converted segments loudness-matched to the original
   segment, crossfaded onto the vocal timeline, mixed over the
   original instrumental, peak-limited (optional `--loudnorm`).

## Quick start (Kaggle GPU — recommended)

Open `notebooks/kaggle_voice_swapper.ipynb`, upload song + reference
clip(s) as a dataset, run all cells. It installs everything, clones
Seed-VC, runs the swap and gives you the final song.

## Local usage

```bash
pip install -r requirements.txt          # core (numpy)
pip install 'audio-separator[gpu]'       # BS-RoFormer separation
git clone https://github.com/Plachtaa/seed-vc
pip install -r seed-vc/requirements.txt  # voice conversion

# both voices, via dataset/male/ + dataset/female/
python voice_swapper.py --song song.mp3 --dataset dataset \
  --seedvc-dir seed-vc --output swapped_song.wav

# both voices, explicit reference files
python voice_swapper.py --song song.mp3 \
  --male-ref male_voice.wav --female-ref female_voice.wav \
  --seedvc-dir seed-vc --output swapped_song.wav

# only male (female parts, if any, stay original)
python voice_swapper.py --song song.mp3 --male-ref male_voice.wav \
  --seedvc-dir seed-vc --output swapped_song.wav

# check detection first, convert after
python voice_swapper.py --song song.mp3 --male-ref m.wav --female-ref f.wav --dry-run
# edit voice_swap_work/plan.json -> segments, then:
python voice_swapper.py --song song.mp3 --male-ref m.wav --female-ref f.wav \
  --segments my_segments.json --seedvc-dir seed-vc
```

Useful options: `--pitch auto` (shift toward reference pitch range;
default `0` keeps the original melody exactly), `--diffusion-steps 50`
(higher quality, slower), `--force male|female` (skip detection for
solo songs), `--separate-only`, `--check`.

## Reference voice tips

- 10–30 s, one person, clean and dry: no music, no echo, no other voices.
- Singing reference in a similar range gives the best result; clear
  speaking also works.
- Same language as the song helps pronunciation.

## Honest limits

- Singing voice conversion is **approximate**, not identical: timbre
  moves toward the reference, but very high/low notes, fast runs and
  heavy vibrato can sound artificial. Longer/cleaner reference = better.
- **Duet/overlapping male+female singing at the same time** cannot be
  cleanly split by pitch alone; those windows are marked ambiguous and
  left original (or fix manually with `--segments`). Solo/ alternating
  male–female parts work well.
- Falsetto male / low female voices can cross the pitch thresholds —
  check `--dry-run` plan, adjust `--male-max-hz` / `--female-min-hz`
  or edit segments.
- Separation bleed: some backing vocals/reverb may stay in the music
  stem or leak into vocals. BS-RoFormer minimises this.
- Only swap voices you have permission to use. Don't publish swapped
  songs as if the reference person really sang them.

## Files

- `voice_swapper.py` — CLI pipeline (separate → detect → convert → remix)
- `notebooks/kaggle_voice_swapper.ipynb` — one-click Kaggle GPU run
- `dataset/male/`, `dataset/female/` — named reference-voice folders
- `examples/segments.json` — example segment override
- `requirements.txt`
