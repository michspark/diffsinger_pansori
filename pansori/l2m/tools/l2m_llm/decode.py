"""제약 디코딩(계획 §5): KV 캐시 루프 + 문법 trie. 강제 조각(POS)은 통째로 먹이고, 종료는 FSM이 정한다."""
from __future__ import annotations

import torch

from . import textfmt
from .config import DecodeCfg, FormatCfg
from .grammar import Fragments, Trie, TupleFSM


def pick_token(logits: torch.Tensor, allowed: list[int], greedy: bool, temperature: float, top_p: float,
               gen: torch.Generator) -> int:
    sub = logits[allowed].float().cpu()
    if greedy or len(allowed) == 1:
        return allowed[int(torch.argmax(sub))]
    probs = torch.softmax(sub / max(temperature, 1e-6), dim=0)
    if top_p < 1.0:
        order = torch.argsort(probs, descending=True)
        cum = torch.cumsum(probs[order], dim=0)
        keep = cum - probs[order] < top_p          # 누적이 top_p를 넘기 전까지(첫 토큰은 항상 포함)
        mask = torch.zeros_like(probs, dtype=torch.bool); mask[order[keep]] = True
        probs = torch.where(mask, probs, torch.zeros_like(probs))
        probs = probs / probs.sum()
    return allowed[int(torch.multinomial(probs, 1, generator=gen))]


class ConstrainedDecoder:
    def __init__(self, model, tok, fmt: FormatCfg, dcfg: DecodeCfg, device=None):
        self.model = model
        self.tok = tok
        self.fmt = fmt
        self.dcfg = dcfg
        self.device = device or getattr(model, "device", torch.device("cpu"))

    # ---- 모델 한 걸음 ----
    def _forward(self, state: dict, new_ids: list[int]) -> torch.Tensor:
        state["all"].extend(new_ids)
        if state["past"] is None:
            ids = torch.tensor([state["all"]], device=self.device)
        else:
            ids = torch.tensor([new_ids], device=self.device)
        out = self.model(input_ids=ids, past_key_values=state["past"], use_cache=True)
        state["past"] = out.past_key_values
        return out.logits[0, -1]

    @torch.no_grad()
    def generate(self, prompt: str, lyrics: list[str], target_ticks: int, greedy: bool = False, seed: int | None = None) -> dict:
        frags = Fragments.build(self.tok, lyrics, self.dcfg.max_dur, self.fmt.lead_space)
        fsm = TupleFSM(frags, lyrics, target_ticks, self.dcfg.max_dur, self.dcfg.max_tuples, rem_field=self.fmt.rem_field)
        gen = torch.Generator(device="cpu"); gen.manual_seed(self.dcfg.seed if seed is None else int(seed))
        state = {"all": [], "past": None}
        logits = self._forward(state, list(self.tok.encode(prompt, add_special_tokens=False)))
        n_steps = n_forced = 0
        while not fsm.done:
            opts = fsm.options()
            if not opts:
                break
            if fsm.forced:
                payload, toks = opts[0]
                logits = self._forward(state, list(toks))
                fsm.apply(payload); n_forced += 1
                continue
            trie = Trie(opts)
            node = trie.root
            while True:
                children = trie.children(node)
                tid = pick_token(logits, list(children.keys()), greedy, self.dcfg.temperature, self.dcfg.top_p, gen)
                node = children[tid]
                logits = self._forward(state, [tid]); n_steps += 1
                if trie.is_leaf(node):
                    fsm.apply(trie.payload(node))
                    break
        parsed = textfmt.parse_generation(fsm.text, lyrics, target_ticks)
        return {**parsed, "text": textfmt.strip_rem(fsm.text), "raw_text": fsm.text, "truncated": fsm.truncated, "ok": parsed["ok"] and not fsm.truncated,
                "n_steps": n_steps, "n_forced": n_forced, "padded_ticks": fsm.ticks_after_lyrics}

    @torch.no_grad()
    def free_generate(self, prompt: str, lyrics: list[str], target_ticks: int, model=None, seed: int | None = None,
                      max_new_tokens: int = 2400) -> dict:
        """무제약 생성(ablation): HF generate, EOS 정지, 관대한 파싱."""
        m = model or self.model
        torch.manual_seed(self.dcfg.seed if seed is None else int(seed))
        ids = torch.tensor([self.tok.encode(prompt, add_special_tokens=False)], device=self.device)
        out = m.generate(input_ids=ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=self.dcfg.temperature,
                         top_p=self.dcfg.top_p, eos_token_id=self.tok.eos_token_id, pad_token_id=self.tok.pad_token_id)
        text = self.tok.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=True)
        parsed = textfmt.parse_generation(text, lyrics, target_ticks)
        return {**parsed, "text": textfmt.strip_rem(text), "raw_text": text, "truncated": False, "n_steps": int(out.shape[1] - ids.shape[1]), "n_forced": 0, "padded_ticks": 0}
