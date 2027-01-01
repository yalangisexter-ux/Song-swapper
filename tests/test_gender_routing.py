"""Gender routing tests: male->male-ref only, female->female-ref only,
both present + both refs = both swapped, missing ref = kept original."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice_swapper import Segment, build_plan, present_genders

SEGS = [Segment(0, 10, "male"), Segment(10, 20, "female"), Segment(20, 25, "silence")]


def args(male=None, female=None):
    return SimpleNamespace(male_ref=male, female_ref=female)


def actions(plan):
    return [r["action"] for r in plan if r["gender"] != "silence"]


def test_both_present_both_refs_both_swapped():
    plan = build_plan(args("m.wav", "f.wav"), SEGS)
    assert actions(plan) == ["convert_to_male_ref", "convert_to_female_ref"]


def test_only_male_ref_female_kept_original():
    plan = build_plan(args(male="m.wav"), SEGS)
    assert actions(plan) == ["convert_to_male_ref", "keep_original_no_female_ref"]


def test_only_female_ref_male_kept_original():
    plan = build_plan(args(female="f.wav"), SEGS)
    assert actions(plan) == ["keep_original_no_male_ref", "convert_to_female_ref"]


def test_present_genders():
    assert present_genders(SEGS) == {"male": 10.0, "female": 10.0}




# --- dataset naming / reference gender / stems ---
import tempfile
import numpy as np
from voice_swapper import (STEM_NAMES, build_gender_stems, classify_gender_f0,
                           find_dataset_refs, ref_gender_warning, resolve_refs,
                           write_stems)


def test_dataset_male_female_folders():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "male").mkdir(); (root / "female").mkdir()
        (root / "male" / "b_voice.wav").touch()
        (root / "male" / "a_voice.mp3").touch()
        (root / "female" / "her_voice.wav").touch()
        (root / "female" / "notes.txt").touch()
        refs = find_dataset_refs(root)
        assert refs["male"].endswith("a_voice.mp3"), refs
        assert refs["female"].endswith("her_voice.wav"), refs
        a = SimpleNamespace(dataset=str(root), male_ref=None, female_ref="explicit.wav")
        resolve_refs(a)
        assert a.male_ref.endswith("a_voice.mp3")      # from dataset/male/
        assert a.female_ref == "explicit.wav"          # explicit flag wins


def test_ref_gender_mismatch_warning():
    assert classify_gender_f0(120) == "male"
    assert classify_gender_f0(260) == "female"
    assert classify_gender_f0(175) == "unknown"
    assert ref_gender_warning("male", "dataset/male/x.wav", 260) is not None
    assert ref_gender_warning("female", "dataset/female/x.wav", 120) is not None
    assert ref_gender_warning("male", "dataset/male/x.wav", 120) is None
    assert ref_gender_warning("female", "dataset/female/x.wav", 260) is None


def test_stem_names_and_split():
    assert STEM_NAMES == {"male": "male_vocals.wav",
                          "female": "female_vocals.wav", "music": "music.wav"}
    sr = 1000
    voc = np.ones((20000, 2), dtype=np.float32) * 0.5
    stems = build_gender_stems(voc, SEGS, sr)
    assert np.abs(stems["male"][5000]).max() > 0.4        # male 0-10s
    assert np.abs(stems["male"][15000]).max() == 0        # silent in female part
    assert np.abs(stems["female"][15000]).max() > 0.4     # female 10-20s
    assert np.abs(stems["female"][5000]).max() == 0
    with tempfile.TemporaryDirectory() as td:
        paths = write_stems(td, voc, voc * 0.1, SEGS, sr)
        assert sorted(p.name for p in paths.values()) == \
            ["female_vocals.wav", "male_vocals.wav", "music.wav"]
        assert all(p.exists() for p in paths.values())


def test_segment_labels():
    plan = build_plan(args("m.wav", "f.wav"), SEGS)
    assert [r["label"] for r in plan] == ["male vocals", "female vocals", "silence"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
