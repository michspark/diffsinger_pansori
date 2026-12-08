"""생성(compose)에 필요한 학습 결과물만 한 tar로 묶고 / 풀기. git에 없는 것만 담는다(코드·사전은 레포에 있음).

    python -m tools.l2mtx bundle --out l2m_compose.tar          # 이 컴퓨터에서
    python -m tools.l2mtx unbundle l2m_compose.tar              # 새 컴퓨터에서(레포 clone 후)

tar 안 경로: diffsinger/… → ${DIFFSINGER_ROOT}/…,  l2mtx/… → config의 paths.out_dir/…
"""
from __future__ import annotations

import io
import json
import os
import tarfile

import yaml

from . import compose
from .config import out

MANIFEST = "bundle_manifest.json"


def members(cfg, exps) -> list[tuple[str, str]]:
    """(디스크 경로, tar 안 이름) 목록."""
    ds, sy = cfg.paths.diffsinger_repo, cfg.synth
    items = []
    for key in ("ac_ckpt", "dur_ckpt", "pitch_ckpt"):
        items.append(sy[key])
    for exp in sorted({sy.ac_exp, sy.var_exp}):
        for f in ("config.yaml", "spk_map.json", "lang_map.json", "dictionary-ko.txt"):
            p = os.path.join("checkpoints", exp, f)
            if os.path.exists(os.path.join(ds, p)):
                items.append(p)
    with open(os.path.join(ds, "checkpoints", sy.ac_exp, "config.yaml"), encoding="utf-8") as fp:
        voc = os.path.dirname(yaml.safe_load(fp)["vocoder_ckpt"])
    for f in sorted(os.listdir(os.path.join(ds, voc))):
        items.append(os.path.join(voc, f))
    pairs = [(os.path.join(ds, p), "diffsinger/" + p) for p in sorted(set(items))]
    compose.speaker_register(cfg)                      # 없으면 지금 재서 남긴다(20 MB utts 대신 1 KB)
    l2 = ["spk_register.json"] + [f"03_runs/{e}/{f}" for e in exps for f in ("best.pt", "summary.json")]
    for p in l2:
        src = os.path.join(cfg.paths.out_dir, p)
        if os.path.exists(src):
            pairs.append((src, "l2mtx/" + p))
        elif p.endswith("best.pt") or p == "spk_register.json":
            raise FileNotFoundError(f"묶을 파일이 없습니다: {src}")
    return pairs


def bundle(cfg, dest: str, exps) -> None:
    pairs = members(cfg, exps)
    man = {"exps": list(exps), "files": [n for _, n in pairs],
           "bytes": sum(os.path.getsize(s) for s, _ in pairs)}
    with tarfile.open(dest, "w") as tf:
        raw = json.dumps(man, ensure_ascii=False, indent=1).encode()
        ti = tarfile.TarInfo(MANIFEST)
        ti.size = len(raw)
        tf.addfile(ti, io.BytesIO(raw))
        for src, name in pairs:
            tf.add(src, arcname=name)
    print(f"{dest}: 파일 {len(pairs)}개, {man['bytes'] / 1e9:.2f} GB")


def unbundle(cfg, src: str) -> None:
    roots = {"diffsinger": cfg.paths.diffsinger_repo, "l2mtx": out(cfg)}
    n = 0
    with tarfile.open(src) as tf:
        for m in tf.getmembers():
            if m.name == MANIFEST or not m.isfile():
                continue
            top, _, rel = m.name.partition("/")
            if top not in roots or rel.startswith("/") or ".." in rel.split("/"):
                raise ValueError(f"tar 안의 이상한 경로: {m.name}")
            dst = os.path.join(roots[top], rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with tf.extractfile(m) as r, open(dst, "wb") as w:
                while chunk := r.read(1 << 22):
                    w.write(chunk)
            n += 1
    print(f"풀기 끝: 파일 {n}개 → DiffSinger {roots['diffsinger']} · L2M 산출물 {roots['l2mtx']}")
