from tools.l2m_llm.wandb_tail import to_wandb_row


def test_train_row():
    step, d = to_wandb_row({"step": 10, "epoch": 0.1, "time": 1.0, "loss": 1.5, "learning_rate": 1e-5, "grad_norm": 2.0})
    assert step == 10 and d == {"train/epoch": 0.1, "train/loss": 1.5, "train/learning_rate": 1e-5, "train/grad_norm": 2.0}


def test_eval_and_final_rows():
    _, d = to_wandb_row({"step": 41, "epoch": 0.5, "time": 1.0, "eval_loss": 0.5, "eval_runtime": 3.0})
    assert d == {"train/epoch": 0.5, "eval/loss": 0.5, "eval/runtime": 3.0}
    _, d = to_wandb_row({"step": 99, "epoch": 6.0, "time": 1.0, "train_runtime": 500.0, "train_loss": 0.6, "total_flos": 1e15})
    assert d == {"train/epoch": 6.0, "train/runtime": 500.0, "train/loss": 0.6, "train/total_flos": 1e15}
