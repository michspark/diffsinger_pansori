"""오프라인 fixture: 글자 단위 가짜 토크나이저, 합성 beatgrid 출력(chunks.jsonl + tuples/)."""
import json

import pytest

from tools.l2m_llm import config as cfgmod


class FakeTokenizer:
    """글자 하나 = 토큰 하나(공백·괄호·숫자 포함). Qwen과 달리 병합이 없어 경계 검사가 항상 성립한다."""
    eos_token = "<|endoftext|>"
    eos_token_id = 0
    pad_token_id = 0
    pad_token = "<|endoftext|>"

    def __init__(self):
        self.vocab = {self.eos_token: 0}
        self.inv = {0: self.eos_token}

    def _id(self, ch):
        if ch not in self.vocab:
            self.vocab[ch] = len(self.vocab)
            self.inv[self.vocab[ch]] = ch
        return self.vocab[ch]

    def encode(self, text, add_special_tokens=False):
        return [self._id(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.inv[i] for i in ids if not (skip_special_tokens and i == 0))

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.encode(text)}

    def __len__(self):
        return max(len(self.vocab), 256)


HEADER = "<mode=계면조> <mode2=계면조> <tonic=C4> <tempo=120> <jangdan=none> <tpb=12>"


def make_row(cid, lyrics, target, split="train", n_bars=2, mode="계면조", uuid="p1", qc_pass=True):
    from tools.beatgrid.serialize_tuples import parse_tuples, tuples_to_events
    events = tuples_to_events(parse_tuples(target))
    heads = [e for e in events if e["k"] == "n" and not e["cont"]]
    evs = []
    for e in events:
        d = {"k": e["k"], "on": e["on"], "dur": e["dur"], "pos": e["on"] % 12, "bar": 0, "beat": e["on"] // 12}
        if e["k"] == "n":
            d.update(syl=e["syl"] if not e["cont"] else None, cont=e["cont"], rel=e["rel"], deg=e["rel"] % 12, oct=e["rel"] // 12,
                     midi=60 + e["rel"], utt=0, si=0, ni=0)
        evs.append(d)
    # 머리 음절 이름 채우기
    hi = 0
    for d in evs:
        if d["k"] == "n" and not d["cont"]:
            d["syl"] = lyrics[hi]; hi += 1
        elif d["k"] == "n":
            d["syl"] = evs[[i for i, x in enumerate(evs) if x["k"] == "n" and not x["cont"]][hi - 1]]["syl"]
    n_ticks = sum(e["dur"] for e in events)
    chunk = {"chunk_id": cid, "uuid": uuid, "song_stem": "s", "speaker": "창자", "beat_segment_id": "0", "beat_source": "madmom",
             "mode": mode, "mode_binary": cfgmod.__dict__.get("MODE_BINARY", {}).get(mode, "우조" if mode != "계면조" else "계면조"),
             "ticks_per_beat": 12, "bar_start": 0, "bar_end": n_bars, "n_bars": n_bars, "beats_per_bar": [12] * n_bars,
             "irregular_bars": False, "tick0_abs": 0, "bar_tick0_abs": 0, "n_ticks": n_ticks,
             "downbeat_ticks_abs": [144 * i for i in range(n_bars + 1)],
             "beat_times": [10.0 + 0.5 * i for i in range(n_ticks // 12 + 2)], "beat_times_first_index": 0, "extrapolated_tail": False,
             "song_start": 10.0, "song_end": 10.0 + n_ticks / 24, "tempo_bpm": 120.0, "tempo_bpm_min": 120.0, "tempo_bpm_max": 120.0,
             "tonic": {"pc": 0, "midi": 60, "name": "C4", "level": "span"},
             "jangdan": {"name": None, "source": None, "confidence": None, "votes": None},
             "utterances": [], "lyrics": list(lyrics), "events": evs,
             "n_notes": sum(1 for e in events if e["k"] == "n"), "n_syllables": len(heads), "n_rests": sum(1 for e in events if e["k"] == "r"),
             "qc": {"all_pass": qc_pass, "all_relaxed": qc_pass}, "split": split, "provenance": {}}
    tup = {"chunk_id": cid, "split": split, "n_bars": n_bars, "header": HEADER.replace("계면조", mode) if mode in ("계면조", "우조") else HEADER,
           "lyrics": " ".join(lyrics), "target": target}
    return chunk, tup


DEFAULT_ROWS = [
    make_row("p1_a", list("아이고"), "(아,10,0,0,4) (이,7,0,4,6) (고,0,0,10,6) (_,R,R,4,8) (-,0,0,0,264)".replace("(-,0,0,0,264)", "(_,R,R,0,264)")),
    make_row("p2_b", list("가나다라"), "(가,0,0,0,12) (-,2,0,0,12) (나,4,0,0,24) (다,7,0,0,120) (_,R,R,0,24) (라,0,1,0,96)", mode="우조", uuid="p2"),
    make_row("p3_c", list("마바"), "(마,7,0,0,144) (바,5,0,0,144)", split="test", uuid="p3", qc_pass=False),
    make_row("p4_d", list("사아"), "(사,3,0,0,100) (_,R,R,4,44) (아,0,0,0,144)", split="val", uuid="p4"),
]


class Corpus:
    def __init__(self, root, rows=None):
        self.root = root
        self.rows = rows or DEFAULT_ROWS

    def write(self):
        d = self.root / "bg"; (d / "tuples").mkdir(parents=True, exist_ok=True); (d / "report").mkdir(exist_ok=True)
        with open(d / "chunks.jsonl", "w", encoding="utf-8") as fp:
            for c, _ in self.rows:
                fp.write(json.dumps(c, ensure_ascii=False) + "\n")
        for split in ("train", "val", "test"):
            with open(d / "tuples" / f"{split}.jsonl", "w", encoding="utf-8") as fp:
                for _, t in self.rows:
                    if t["split"] == split:
                        fp.write(json.dumps(t, ensure_ascii=False) + "\n")
        (d / "report" / "report.json").write_text(json.dumps({"degree_profile_pct": {
            "계면조": [18, 7, 6, 8, 7, 5, 8, 13, 8, 6, 5, 8], "우조": [17, 7, 5, 5, 6, 7, 9, 18, 10, 5, 4, 8]}}), encoding="utf-8")
        import yaml
        doc = {"paths": {"data_dir": str(d), "out_dir": str(self.root / "out"), "model_name": "fake"}}
        f = self.root / "config.yaml"; f.write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
        return cfgmod.load_config(f)


@pytest.fixture
def corpus(tmp_path):
    return Corpus(tmp_path)


@pytest.fixture
def tok():
    return FakeTokenizer()
