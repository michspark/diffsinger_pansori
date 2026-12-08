"""합성 코퍼스: 곡 1개(abcd1234), 박 0.5 s × 61개(= 5마디), 발화 여러 개. 실데이터와 같은 파일 형식으로 tmp_path에 쓴다."""
import json
import os

import pytest
import yaml

from tools.beatgrid import config as cfgmod

UUID = "abcd1234"
STEM = f"{UUID}-01-테스트창자-심청가_테스트_대목"
SEG_START = 10.0
DT = 0.5
N_BEATS = 61            # 60 간격 = 5마디(12박)


def beat_segment(start=SEG_START, n_beats=N_BEATS, dt=DT, extra=None):
    beats = [{"t": round(start + i * dt, 3), "down": i % 12 == 0} for i in range(n_beats)]
    if extra:
        beats = sorted(beats + extra, key=lambda b: b["t"])
    end = round(start + (n_beats - 1) * dt + 0.3, 3)
    return {"id": f"{int(start * 1000):07d}", "start": start, "end": end, "modes": ["계면조"],
            "status": "done", "source": "madmom", "beats": beats, "excluded": []}


def utt(idx, start, end, mode="계면조", syllables=None, qc_pass=True, text="가나다"):
    """melody_data 행 + segments 행. syllables는 발화 상대 초. 없으면 음절마다 음표 1개를 균등 배치."""
    dur = round(end - start, 4)
    if syllables is None:
        n = len(text)
        step = dur / n
        syllables = [{"syl": ch, "start": round(i * step, 4), "end": round((i + 1) * step, 4),
                      "notes": [[60 + i, round(i * step, 4), round((i + 1) * step, 4)]]}
                     for i, ch in enumerate(text)]
    seg = {"item_name": f"{UUID}_{idx:04d}", "uuid": UUID, "song_stem": STEM,
           "song_start": start, "song_end": end, "duration": dur, "mode": mode}
    n_no = sum(1 for s in syllables if not s["notes"])
    mel = {"item_name": seg["item_name"], "uuid": UUID, "mode": mode, "duration": dur, "text": text,
           "syllables": syllables, "rests": [],
           "qc": {"min_syl_dur": min(s["end"] - s["start"] for s in syllables), "n_syl_no_note": n_no,
                  "n_syllables": len(syllables), "n_notes": sum(len(s["notes"]) for s in syllables),
                  "pass": qc_pass}}
    return seg, mel


class Corpus:
    def __init__(self, root):
        self.root = root
        self.segments, self.melody, self.snapped = [], [], []
        self.beat_files = {}
        self.tonic = {"interval": 7, "corpus": {"tonic_pc": 2},
                      "pieces": {UUID: {"pooled": {"tonic_pc": 0}, "modes": {"계면조": {"tonic_pc": 0}}}}}
        self.spk = {"speakers": ["테스트창자"], "item2spk": {}}
        self.corpus_blocks = [{"book": "심청가", "work": "심청가", "block": 0, "jangdan": "아니리", "is_sung": False, "text": "x"},
                              {"book": "심청가", "work": "심청가", "block": 1, "jangdan": "중머리", "is_sung": True, "text": "x"},
                              {"book": "심청가", "work": "심청가", "block": 2, "jangdan": "자진모리", "is_sung": True, "text": "x"}]
        self.jangdan_labels = {}
        self.audio_suffix = None          # 예: "중머리" → Audio 파일명이 STEM_중머리.wav

    def add_utt(self, idx, start, end, melody=True, book_block=None, **kw):
        seg, mel = utt(idx, start, end, **kw)
        self.segments.append(seg)
        if melody:
            self.melody.append(mel)
        self.spk["item2spk"][seg["item_name"]] = "테스트창자"
        snap = {"item_name": seg["item_name"], "duration": seg["duration"], "text_raw": mel["text"],
                "text_whisper": mel["text"], "text": mel["text"], "source": "whisper", "book_ref": None,
                "match_score": None}
        if book_block is not None:
            snap.update(source="book", book_ref={"book": "심청가", "block": book_block, "span": [0, 1]},
                        match_score=0.9)
        self.snapped.append(snap)
        return seg, mel

    def add_beats(self, seg=None, stem=STEM):
        seg = seg or beat_segment()
        self.beat_files.setdefault(stem, []).append(seg)
        return seg

    def write(self):
        r = self.root
        d = r / "data"; d.mkdir(exist_ok=True)
        (d / "beat_labels").mkdir(exist_ok=True)
        (d / "jangdan_labels").mkdir(exist_ok=True)
        (d / "Audio").mkdir(exist_ok=True)
        def jsonl(name, rows):
            with open(d / name, "w", encoding="utf-8") as fp:
                for row in rows:
                    fp.write(json.dumps(row, ensure_ascii=False) + "\n")
        jsonl("melody_data.jsonl", self.melody)
        jsonl("segments.jsonl", self.segments)
        jsonl("lyrics_snapped.jsonl", self.snapped)
        jsonl("corpus.jsonl", self.corpus_blocks)
        (d / "tonic.json").write_text(json.dumps(self.tonic), encoding="utf-8")
        (d / "spk_map.json").write_text(json.dumps(self.spk, ensure_ascii=False), encoding="utf-8")
        for stem, segs in self.beat_files.items():
            (d / "beat_labels" / f"{stem}.json").write_text(
                json.dumps({"stem": stem, "updated_at": "2026-10-19T00:00:00", "segments": segs}, ensure_ascii=False),
                encoding="utf-8")
        for stem, label in self.jangdan_labels.items():
            (d / "jangdan_labels" / f"{stem}.json").write_text(json.dumps(label, ensure_ascii=False), encoding="utf-8")
        audio_stem = STEM if not self.audio_suffix else f"{STEM}_{self.audio_suffix}"
        (d / "Audio" / f"{audio_stem}.wav").write_bytes(b"")
        labeler_cfg = {"filename_jangdan": {"중머리": "중모리", "중모리": "중모리", "자진모리": "자진모리", "진양조": "진양"},
                       "jangdan": [{"name": n} for n in ["진양", "중모리", "자진모리", "아니리", "기타", "미정"]]}
        (d / "labeler.yaml").write_text(yaml.safe_dump(labeler_cfg, allow_unicode=True), encoding="utf-8")
        doc = {"paths": {"melody_data": str(d / "melody_data.jsonl"), "segments": str(d / "segments.jsonl"),
                         "lyrics_snapped": str(d / "lyrics_snapped.jsonl"), "spk_map": str(d / "spk_map.json"),
                         "tonic": str(d / "tonic.json"), "corpus": str(d / "corpus.jsonl"),
                         "beat_labels_dir": str(d / "beat_labels"), "jangdan_labels_dir": str(d / "jangdan_labels"),
                         "audio_dir": str(d / "Audio"), "labeler_config": str(d / "labeler.yaml"),
                         "out_dir": str(r / "out")},
               "qc_mode": "strict"}
        (r / "config.yaml").write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
        return cfgmod.load_config(r / "config.yaml")


@pytest.fixture
def corpus(tmp_path):
    return Corpus(tmp_path)
