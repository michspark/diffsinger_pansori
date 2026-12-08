import json

from tools.beatgrid import io
from tools.l2m_llm import data, evaluate
from tools.l2m_llm.tests.test_generate import FakeDecoder
from tools.l2m_llm import generate


def test_evaluate_scores_systems_and_writes_tables(corpus):
    cfg = corpus.write()
    rows = data.load_split(cfg, "test", qc="none")
    generate.run_split(cfg, FakeDecoder(), rows, system="stub", split="test", greedy=True, seed=0)
    res = evaluate.run(cfg, split="test", systems=None)
    assert set(res["systems"]) == {"GT", "stub"}
    gt = res["systems"]["GT"]["all"]
    assert gt["PD"]["mean"] == 1.0 and gt["MD"]["mean"] == 0.0 and gt["n"] == 1
    stub = res["systems"]["stub"]["all"]
    assert 0.0 <= stub["PD"]["mean"] <= 1.0 and stub["align_acc"]["mean"] == 1.0 and stub["len_exact"]["mean"] == 1.0
    assert "ci95" in stub["PD"] and len(stub["PD"]["ci95"]) == 2
    assert "strict" in res["systems"]["stub"]                     # strict subset block (may be empty: n 0)
    md = open(res["paths"]["md"], encoding="utf-8").read()
    assert "| system |" in md and "stub" in md and "GT" in md
    per = io.read_jsonl(res["paths"]["per_chunk"]["stub"])
    assert per[0]["chunk_id"] == "p3_c" and "PD" in per[0]
    assert res["probe"]["gt_test_acc"] is not None


def test_bootstrap_ci_is_deterministic():
    import numpy as np
    a = evaluate.bootstrap_ci(np.array([0.1, 0.5, 0.9, 0.3]), n=200, seed=1)
    b = evaluate.bootstrap_ci(np.array([0.1, 0.5, 0.9, 0.3]), n=200, seed=1)
    assert a == b and a[0] <= 0.45 <= a[1]
