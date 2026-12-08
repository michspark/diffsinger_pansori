"""StubModel: 균등 logits(선호 토큰에 +10). KV 캐시는 쓰지 않고 past_key_values=None을 돌려준다."""
import torch


class _Out:
    def __init__(self, logits):
        self.logits = logits
        self.past_key_values = None


class StubModel:
    def __init__(self, vocab_size=512, prefer=(), bonus=10.0):
        self.vocab_size = vocab_size
        self.prefer = set(prefer)
        self.bonus = bonus
        self.device = torch.device("cpu")
        self.calls = 0

    def eval(self):
        return self

    def __call__(self, input_ids, past_key_values=None, use_cache=True, attention_mask=None):
        self.calls += 1
        n = input_ids.shape[1]
        logits = torch.zeros(1, n, self.vocab_size)
        for t in self.prefer:
            logits[..., t] += self.bonus
        return _Out(logits)
