from tools.l2m_llm import textfmt
from tools.l2m_llm.config import FormatCfg

ROW = {"chunk_id": "c1", "split": "train", "n_bars": 3,
       "header": "<mode=계면조> <mode2=계면조> <tonic=B3> <tempo=100> <jangdan=중모리> <tpb=12>",
       "lyrics": "아 이 고", "target": "(아,10,0,0,4) (이,7,0,4,6) (고,0,0,10,6)"}
META = {"n_ticks": 430, "mode": "계면조", "mode_binary": "계면조"}


def test_prompt_adds_ticks_and_joins_with_newlines():
    fmt = FormatCfg()
    p = textfmt.build_prompt(ROW, META, fmt)
    assert p == "<mode=계면조> <mode2=계면조> <tonic=B3> <tempo=100> <jangdan=중모리> <tpb=12> <ticks=430>\n아 이 고\n"


def test_completion_has_leading_space_and_no_eos_text():
    assert textfmt.build_completion(ROW["target"]) == " (아,10,0,0,4) (이,7,0,4,6) (고,0,0,10,6)"


def test_prompt_without_ticks_and_with_fields_dropped():
    fmt = FormatCfg(add_ticks=False, header_fields=["tonic", "tempo", "jangdan", "tpb"])
    assert textfmt.build_prompt(ROW, META, fmt) == "<tonic=B3> <tempo=100> <jangdan=중모리> <tpb=12>\n아 이 고\n"


def test_swap_mode_header_flips_binary_mode():
    swapped = textfmt.swap_mode_header(ROW["header"], "우조")
    assert swapped.startswith("<mode=우조> <mode2=우조> <tonic=B3>")
    assert textfmt.swap_mode_header("<mode=평조> <mode2=우조> <tonic=B3>", "계면조").startswith("<mode=계면조> <mode2=계면조>")


def test_parse_generation_returns_events_and_flags():
    out = textfmt.parse_generation(" (아,10,0,0,4) (-,7,0,4,6) (_,R,R,10,2)", lyrics=["아"], target_ticks=12)
    assert [e["k"] for e in out["events"]] == ["n", "n", "r"]
    assert out["n_ticks"] == 12 and out["align_ok"] and out["len_ok"] and out["ok"]
    bad = textfmt.parse_generation(" (아,10,0,0,4) (이,7,0,4,6)", lyrics=["아"], target_ticks=12)
    assert not bad["align_ok"] and not bad["len_ok"] and not bad["ok"]
    assert textfmt.parse_generation("garbage", lyrics=["아"], target_ticks=12)["parse_ok"] is False
