from tools.beatgrid import splits


def rows(n_pieces, speakers=None, secs=10.0, n_bars=2):
    out = []
    for i in range(n_pieces):
        out.append({"chunk_id": f"p{i}_c", "uuid": f"p{i}", "speaker": (speakers or {}).get(i, "unknown"),
                    "song_start": 0.0, "song_end": secs, "n_bars": n_bars})
    return out


def test_every_piece_assigned_once_with_target_fractions():
    r = rows(10)
    m = splits.assign_splits(r, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=0)
    assert sorted(m) == [f"p{i}" for i in range(10)]
    assert sorted(list(m.values()).count(s) for s in ("train", "val", "test")) == [2, 2, 6]
    assert splits.assign_splits(r, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=0) == m          # deterministic


def test_singer_disjoint_keeps_a_speaker_in_one_split():
    speakers = {0: "A", 1: "A", 2: "A", 3: "B", 4: "B", 5: "B", 6: "C", 7: "C", 8: "C", 9: "C"}
    r = rows(10, speakers)
    m = splits.assign_splits(r, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=1, singer_disjoint=True)
    by_speaker = {}
    for i, spk in speakers.items():
        by_speaker.setdefault(spk, set()).add(m[f"p{i}"])
    assert all(len(v) == 1 for v in by_speaker.values())


def test_apply_sets_split_field_and_ignores_short_chunks_for_weights():
    r = rows(4) + [{"chunk_id": "p0_short", "uuid": "p0", "speaker": "unknown", "song_start": 0.0, "song_end": 1000.0, "n_bars": 1}]
    m = splits.assign_splits(r, {"train": 0.5, "val": 0.25, "test": 0.25}, seed=0, min_bars=2)
    splits.apply(r, m)
    assert all(x["split"] == m[x["uuid"]] for x in r)
    assert sorted(list(m.values()).count(s) for s in ("train", "val", "test")) == [1, 1, 2]     # the 1000 s 1-bar chunk did not skew it
