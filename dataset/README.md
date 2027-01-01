# Reference voice dataset

Put reference voice clips in the named folders — the folder name is the
gender label, never mix them up:

```
dataset/
  male/      <- male reference voice clips  (10-30s clean, no music)
  female/    <- female reference voice clips (10-30s clean, no music)
```

The first audio file (alphabetical) in each folder is used. Run with:

```bash
python voice_swapper.py --song song.mp3 --dataset dataset \
  --seedvc-dir seed-vc --output swapped_song.wav
```

The tool auto-detects each reference clip's gender from its pitch and
prints a `WARNING` if a clip sounds like the opposite gender to its
folder, so a mis-filed clip is caught before swapping.
