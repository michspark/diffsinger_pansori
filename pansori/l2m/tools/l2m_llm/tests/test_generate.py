from tools.beatgrid import io
from tools.l2m_llm import data, generate


class FakeDecoder:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt, lyrics, target_ticks, greedy=False, seed=None):
        self.prompts.append(prompt)
        tuples = " ".join(f"({s},0,0,{(i * 12) % 12},12)" for i, s in enumerate(lyrics))
        rest = target_ticks - 12 * len(lyrics)
        text = " " + tuples + (f" (_,R,R,{(12 * len(lyrics)) % 12},{rest})" if rest > 0 else "")
        from tools.l2m_llm import textfmt
        out = textfmt.parse_generation(text, lyrics, target_ticks)
        return {**out, "text": text, "truncated": False, "n_steps": 1, "n_forced": len(lyrics)}


def test_run_split_writes_rows_with_header_variants(corpus):
    cfg = corpus.write()
    rows = data.load_split(cfg, "train")
    dec = FakeDecoder()
    path = generate.run_split(cfg, dec, rows, system="stub", split="train", mode_variant=None, greedy=True, seed=0)
    out = io.read_jsonl(path)
    assert [r["chunk_id"] for r in out] == ["p1_a", "p2_b"] and all(r["ok"] for r in out)
    assert set(out[0]) >= {"chunk_id", "system", "header_used", "lyrics", "target_ticks", "text", "events", "n_ticks", "n_tuples", "ok", "truncated", "seed", "elapsed_s", "requested_mode"}
    assert out[0]["header_used"].startswith("<mode=계면조>") and out[0]["requested_mode"] == "계면조"
    assert dec.prompts[0].endswith("\n아 이 고\n") and "<ticks=288>" in dec.prompts[0]
    p2 = generate.run_split(cfg, dec, rows, system="stub_swap", split="train", mode_variant="swap", greedy=True, seed=0)
    sw = io.read_jsonl(p2)
    assert sw[0]["header_used"].startswith("<mode=우조> <mode2=우조>") and sw[0]["requested_mode"] == "우조"
    assert sw[1]["header_used"].startswith("<mode=계면조> <mode2=계면조>")
    p3 = generate.run_split(cfg, dec, rows, system="stub_drop", system_fmt_drop=("mode", "mode2"), split="train", mode_variant=None, greedy=True, seed=0)
    dr = io.read_jsonl(p3)
    assert "<mode=" not in dr[0]["header_used"] and dr[0]["header_used"].startswith("<tonic=")
