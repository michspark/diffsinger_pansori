"""transformers.Trainer로 전체 미세조정(계획 §4). runs/{run}/ 에 checkpoint-*, best/, train_log.jsonl, args.json, format.json."""
from __future__ import annotations

import dataclasses
import json
import os
import time

from . import data as datamod
from .config import Config


class JsonlLogger:
    """Trainer 로그 dict를 jsonl로. (TrainerCallback은 import 비용 때문에 train 시점에 동적으로 상속한다)"""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs:
            return
        row = {"step": int(getattr(state, "global_step", 0)), "epoch": float(getattr(state, "epoch", 0.0) or 0.0),
               "time": time.time(), **logs}
        with open(self.path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(row) + "\n")


def build_dataset(tok, rows, fmt, max_len, dur_weight: float = 1.0):
    exs = [datamod.encode_example(tok, r, fmt, max_len, dur_weight=dur_weight) for r in rows]
    stats = datamod.token_stats(tok, rows, fmt, max_len)
    ds = [{"input_ids": e["input_ids"], "labels": e["labels"], **({"loss_weights": e["loss_weights"]} if e["loss_weights"] is not None else {})}
          for e in exs]
    return ds, stats


def weighted_causal_loss(logits, labels, weights, num_items_in_batch=None):
    """토큰별 배수를 곱한 causal LM 손실. HF ForCausalLMLoss와 같은 이동·정규화(합 / num_items_in_batch, 없으면 평균)."""
    import torch.nn.functional as F
    logits = logits.float()
    sl = F.pad(labels, (0, 1), value=-100)[..., 1:].reshape(-1)
    sw = F.pad(weights, (0, 1), value=0.0)[..., 1:].reshape(-1).to(logits.device)
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), sl.to(logits.device), ignore_index=-100, reduction="none")
    tot = (ce * sw).sum()
    if num_items_in_batch is not None:
        return tot / (num_items_in_batch.to(tot.device) if hasattr(num_items_in_batch, "to") else num_items_in_batch)
    return tot / (sl != -100).sum().clamp(min=1)


def make_training_args(cfg: Config, run_dir: str, **override):
    from transformers import TrainingArguments
    t = cfg.train
    kw = dict(output_dir=run_dir, num_train_epochs=t.epochs, per_device_train_batch_size=t.per_device_batch,
              per_device_eval_batch_size=max(1, t.per_device_batch), gradient_accumulation_steps=t.grad_accum,
              learning_rate=t.learning_rate, weight_decay=t.weight_decay, warmup_ratio=t.warmup_ratio,
              lr_scheduler_type="cosine", max_grad_norm=1.0, optim="adamw_torch", bf16=True, tf32=True,
              gradient_checkpointing=t.gradient_checkpointing, eval_strategy="steps", eval_steps=t.eval_steps,
              save_strategy="steps", save_steps=t.eval_steps, save_total_limit=2, load_best_model_at_end=True,
              metric_for_best_model="eval_loss", greater_is_better=False, group_by_length=True,
              dataloader_num_workers=2, logging_steps=10, seed=t.seed, data_seed=t.seed,
              remove_unused_columns=False, disable_tqdm=True, report_to=[], run_name=os.path.basename(run_dir))
    kw.update(override)
    return TrainingArguments(**kw)


def start_wandb(cfg: Config, run_name: str, run_dir: str, extra: dict):
    """train.report_to에 wandb가 있으면 wandb_tail.py 곁 프로세스를 train.wandb_python으로 띄운다(train_log.jsonl을 따라 올림).
    pansori 환경의 wandb 0.14는 현재 서버와 init이 안 맞아서 Trainer 내장 WandbCallback은 쓰지 않는다. 반환: Popen 또는 None."""
    if "wandb" not in cfg.train.report_to:
        return None
    import subprocess
    import sys
    cj = os.path.join(run_dir, "wandb_config.json")
    with open(cj, "w", encoding="utf-8") as fp:
        json.dump({"l2m": dataclasses.asdict(cfg), **extra}, fp, ensure_ascii=False, indent=1)
    log_path = os.path.join(run_dir, "train_log.jsonl")
    offset = os.path.getsize(log_path) if os.path.exists(log_path) else 0
    for stale in ("summary.json", "wandb_url.txt"):
        if os.path.exists(os.path.join(run_dir, stale)):
            os.remove(os.path.join(run_dir, stale))
    py = cfg.train.wandb_python or sys.executable
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wandb_tail.py")
    out = open(os.path.join(run_dir, "wandb_tail.log"), "a", encoding="utf-8")
    proc = subprocess.Popen([py, "-I", script, "--run-dir", run_dir, "--project", cfg.train.wandb_project, "--name", run_name,
                             "--config-json", cj, "--parent-pid", str(os.getpid()), "--offset", str(offset)],
                            stdout=out, stderr=subprocess.STDOUT)
    url_path = os.path.join(run_dir, "wandb_url.txt")
    for _ in range(120):                       # URL이 나올 때까지 최대 60초
        if os.path.exists(url_path) or proc.poll() is not None:
            break
        time.sleep(0.5)
    if os.path.exists(url_path):
        print(f"wandb: {open(url_path, encoding='utf-8').read().strip()}", flush=True)
    else:
        print(f"wandb: 곁 프로세스가 URL을 못 냈습니다(exit {proc.poll()}). {out.name} 참고. 학습은 계속합니다.", flush=True)
    return proc


def write_format_json(cfg: Config, run_dir: str) -> str:
    os.makedirs(run_dir, exist_ok=True)
    p = os.path.join(run_dir, "format.json")
    with open(p, "w", encoding="utf-8") as fp:
        json.dump({**dataclasses.asdict(cfg.format), "model_name": cfg.paths.model_name, "max_len": cfg.train.max_len}, fp,
                  ensure_ascii=False, indent=1)
    return p


def run(cfg: Config, run_name: str, resume: bool = False, subset: int | None = None, smoke: bool = False) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, EarlyStoppingCallback, Trainer, TrainerCallback

    run_dir = os.path.join(cfg.paths.out_dir, "runs", run_name)
    os.makedirs(run_dir, exist_ok=True)
    tok = datamod.load_tokenizer(cfg.paths.model_name)
    meta = datamod.load_chunk_meta(cfg)
    train_rows = datamod.load_split(cfg, "train", meta=meta)
    val_rows = datamod.load_split(cfg, "val", min_bars=cfg.train.val_min_bars, meta=meta)
    if subset:
        train_rows = train_rows[:subset]
        val_rows = train_rows if smoke else val_rows[:max(1, subset // 10)]
    train_ds, tr_stats = build_dataset(tok, train_rows, cfg.format, cfg.train.max_len, cfg.train.dur_loss_weight)
    val_ds, va_stats = build_dataset(tok, val_rows, cfg.format, cfg.train.max_len)
    assert tr_stats["truncated"] == 0 and tr_stats["boundary_ok"] == tr_stats["n"], tr_stats
    print(f"train {len(train_ds)} examples ({tr_stats['completion_tokens_total']} completion tokens)  val {len(val_ds)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(cfg.paths.model_name, torch_dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    override = {}
    if smoke:
        override = dict(num_train_epochs=1, max_steps=40, eval_steps=10, save_steps=10, warmup_ratio=0.1,
                        gradient_accumulation_steps=1, load_best_model_at_end=False, save_total_limit=1)
    args = make_training_args(cfg, run_dir, **override)
    write_format_json(cfg, run_dir)
    with open(os.path.join(run_dir, "args.json"), "w", encoding="utf-8") as fp:
        json.dump({k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v)) for k, v in args.to_dict().items()}, fp, indent=1)

    class _Cb(TrainerCallback):
        def __init__(self, inner): self.inner = inner
        def on_log(self, args, state, control, logs=None, **kw): self.inner.on_log(args, state, control, logs=logs)

    wb = None if smoke else start_wandb(cfg, run_name, run_dir, {"train_examples": len(train_ds), "val_examples": len(val_ds),
                                                     "train_completion_tokens": tr_stats["completion_tokens_total"]})
    callbacks = [_Cb(JsonlLogger(os.path.join(run_dir, "train_log.jsonl")))]
    if not smoke and cfg.train.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=cfg.train.early_stopping_patience))
    class WeightedTrainer(Trainer):
        """train 배치에 loss_weights가 있으면 weighted_causal_loss, eval은 기본 손실(v1과 비교 가능)."""
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            w = inputs.pop("loss_weights", None)
            if w is None or not model.training:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            labels = inputs.pop("labels")
            out = model(**inputs)
            loss = weighted_causal_loss(out.logits, labels, w, num_items_in_batch)
            return (loss, out) if return_outputs else loss

    trainer = WeightedTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=datamod.Collator(tok.pad_token_id), callbacks=callbacks)
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume or None)
    best_dir = os.path.join(run_dir, "best")
    trainer.save_model(best_dir)
    tok.save_pretrained(best_dir)
    write_format_json(cfg, best_dir)
    summary = {"run": run_name, "train_examples": len(train_ds), "val_examples": len(val_ds), "global_step": trainer.state.global_step,
               "best_metric": trainer.state.best_metric, "best_checkpoint": trainer.state.best_model_checkpoint,
               "train_loss": result.training_loss, "elapsed_min": round((time.time() - t0) / 60, 1), "best_dir": best_dir,
               "wandb_url": (open(os.path.join(run_dir, "wandb_url.txt"), encoding="utf-8").read().strip()
                             if os.path.exists(os.path.join(run_dir, "wandb_url.txt")) else None)}
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if wb is not None:
        try:
            wb.wait(timeout=120)
        except Exception:
            wb.kill()
    return summary


def load_model(best_dir: str, device: str = "cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(best_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(best_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    with open(os.path.join(best_dir, "format.json"), "r", encoding="utf-8") as fp:
        fmt = json.load(fp)
    return model, tok, fmt
