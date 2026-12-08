import numpy as np

from tools.l2m_llm import probe


def test_probe_separates_two_clusters_and_round_trips_json(tmp_path):
    rng = np.random.default_rng(0)
    X, y = [], []
    for _ in range(40):
        a = np.abs(rng.normal(0, 0.05, 12)); a[3] += 1.0; X.append(a / a.sum()); y.append("계면조")
        b = np.abs(rng.normal(0, 0.05, 12)); b[7] += 1.0; X.append(b / b.sum()); y.append("우조")
    p = probe.fit(np.array(X), y)
    assert probe.accuracy(p, np.array(X), y) == 1.0
    path = probe.save(p, str(tmp_path / "probe.json"))
    q = probe.load(path)
    assert probe.predict(q, np.array(X[:2])) == ["계면조", "우조"]
