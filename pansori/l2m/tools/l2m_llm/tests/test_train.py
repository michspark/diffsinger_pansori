import json

from tools.l2m_llm import data, train


def test_build_dataset_encodes_rows_and_reports_stats(corpus, tok):
    cfg = corpus.write()
    rows = data.load_split(cfg, "train")
    ds, stats = train.build_dataset(tok, rows, cfg.format, cfg.train.max_len)
    assert len(ds) == 2 and stats["truncated"] == 0 and stats["boundary_ok"] == 2
    ex = ds[0]
    assert set(ex) == {"input_ids", "labels"} and ex["labels"][0] == -100 and ex["input_ids"][-1] == tok.eos_token_id


def test_training_args_follow_config(corpus, tmp_path):
    cfg = corpus.write()
    cfg.train.epochs = 3; cfg.train.eval_steps = 5; cfg.train.per_device_batch = 1; cfg.train.grad_accum = 4
    args = train.make_training_args(cfg, str(tmp_path / "run"))
    assert args.num_train_epochs == 3 and args.eval_steps == 5 and args.save_steps == 5
    assert args.per_device_train_batch_size == 1 and args.gradient_accumulation_steps == 4
    assert args.bf16 is True and args.load_best_model_at_end is True and args.metric_for_best_model == "eval_loss"
    assert args.greater_is_better is False and args.group_by_length is True and args.report_to == []
    assert args.learning_rate == cfg.train.learning_rate and args.gradient_checkpointing is True


def test_logging_callback_appends_jsonl(tmp_path):
    cb = train.JsonlLogger(str(tmp_path / "log.jsonl"))
    cb.on_log(None, type("S", (), {"global_step": 3, "epoch": 0.5})(), None, logs={"loss": 1.23})
    cb.on_log(None, type("S", (), {"global_step": 6, "epoch": 1.0})(), None, logs={"eval_loss": 0.9})
    with open(tmp_path / "log.jsonl", encoding="utf-8") as fp:
        lines = [json.loads(l) for l in fp]
    assert lines[0]["step"] == 3 and lines[0]["loss"] == 1.23 and lines[1]["eval_loss"] == 0.9 and lines[1]["epoch"] == 1.0


def test_format_json_records_prompt_layout(corpus, tmp_path):
    cfg = corpus.write()
    cfg.format.header_fields = ["tonic", "tpb"]
    p = train.write_format_json(cfg, str(tmp_path))
    with open(p, encoding="utf-8") as fp:
        d = json.load(fp)
    assert d["header_fields"] == ["tonic", "tpb"] and d["add_ticks"] is True and d["model_name"] == "fake"
