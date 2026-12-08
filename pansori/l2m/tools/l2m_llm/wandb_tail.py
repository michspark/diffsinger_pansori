"""학습 로그(train_log.jsonl)를 따라 읽어 wandb에 올리는 곁 프로세스.

pansori 환경의 wandb(0.14)는 현재 서버와 init이 안 맞아서, 학습 프로세스 밖의 다른 파이썬(config train.wandb_python)으로 돌린다.
표준 라이브러리와 wandb만 쓴다(학습 환경 패키지를 import하지 않도록 단독 스크립트로 실행).

  python wandb_tail.py --run-dir RUN --project P --name N --config-json RUN/wandb_config.json --parent-pid PID [--offset BYTES]

종료: RUN/summary.json이 생기면 요약을 올리고 끝, 부모 프로세스가 죽으면 crashed로 끝.
"""
from __future__ import annotations

import argparse
import json
import os
import time


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def to_wandb_row(row: dict) -> tuple[int, dict]:
    """JsonlLogger 한 줄 → (step, {train/... | eval/...}). HF WandbCallback과 같은 이름 규칙."""
    step = int(row.get("step", 0))
    out = {}
    for k, v in row.items():
        if k in ("step", "time") or not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        if k.startswith("eval_"):
            out["eval/" + k[len("eval_"):]] = v
        elif k.startswith("train_") or k == "total_flos":
            out["train/" + k[len("train_"):] if k.startswith("train_") else "train/" + k] = v
        else:
            out["train/" + k] = v
    return step, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True); ap.add_argument("--project", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--config-json", required=True); ap.add_argument("--parent-pid", type=int, required=True)
    ap.add_argument("--offset", type=int, default=0); ap.add_argument("--poll", type=float, default=2.0)
    a = ap.parse_args(argv)
    import wandb

    with open(a.config_json, encoding="utf-8") as fp:
        config = json.load(fp)
    run = wandb.init(project=a.project, name=a.name, config=config, dir=a.run_dir)
    with open(os.path.join(a.run_dir, "wandb_url.txt"), "w", encoding="utf-8") as fp:
        fp.write(run.url + "\n")
    print(f"wandb: {run.url}", flush=True)
    log_path = os.path.join(a.run_dir, "train_log.jsonl")
    summary_path = os.path.join(a.run_dir, "summary.json")
    pos, buf, last_step = a.offset, "", -1

    def drain():
        nonlocal pos, buf, last_step
        if not os.path.exists(log_path):
            return
        with open(log_path, encoding="utf-8") as fp:
            fp.seek(pos)
            buf += fp.read()
            pos = fp.tell()
        *lines, buf = buf.split("\n")
        for line in lines:
            if not line.strip():
                continue
            step, data = to_wandb_row(json.loads(line))
            step = max(step, last_step)          # wandb step은 줄면 안 된다
            run.log(data, step=step)
            last_step = step

    while True:
        drain()
        if os.path.exists(summary_path):
            time.sleep(a.poll); drain()
            with open(summary_path, encoding="utf-8") as fp:
                summ = json.load(fp)
            run.summary.update({k: v for k, v in summ.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
            run.finish()
            return 0
        if not _alive(a.parent_pid):
            drain()
            run.finish(exit_code=1)
            return 1
        time.sleep(a.poll)


if __name__ == "__main__":
    raise SystemExit(main())
