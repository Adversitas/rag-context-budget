"""Local LLM reader (Qwen2.5 instruct, greedy decoding) with per-call latency."""

from __future__ import annotations

import time
from dataclasses import dataclass

SYSTEM = (
    "You answer questions using only the given context. Reply with the short answer only: "
    "a name, a date, a number, a few words, or yes/no. No explanation."
)


def build_messages(context: str, question: str) -> list[dict]:
    user = f"Context:\n{context}\n\nQuestion: {question}" if context else f"Question: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


@dataclass
class ReaderOutput:
    text: str
    prompt_tokens: int
    latency_ms: float


class QwenReader:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens: int = 12):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float16, device_map="cuda"
        ).eval()
        self.max_new_tokens = max_new_tokens

    def count(self, text: str) -> int:
        """Token count of a context string with this reader's tokenizer."""
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def answer_many(self, items: list[tuple[str, str]], batch_size: int = 8) -> list[ReaderOutput]:
        """Greedy answers for (context, question) pairs, batched with left padding.

        Used for the accuracy grid. Latency is not meaningful per item here (latency_ms=0);
        it is measured separately, one call at a time, by `answer`.
        """
        torch = self.torch
        self.tok.padding_side = "left"
        prompts = [
            self.tok.apply_chat_template(
                build_messages(c, q), tokenize=False, add_generation_prompt=True
            )
            for c, q in items
        ]
        lengths = [len(self.tok(p)["input_ids"]) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: lengths[i])
        outputs: list[ReaderOutput | None] = [None] * len(prompts)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(
                self.model.device
            )
            with torch.inference_mode():
                out = self.model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.tok.eos_token_id,
                )
            width = enc["input_ids"].shape[1]
            for row, i in enumerate(idx):
                text = self.tok.decode(out[row, width:], skip_special_tokens=True)
                outputs[i] = ReaderOutput(text=text, prompt_tokens=lengths[i], latency_ms=0.0)
        return outputs  # type: ignore[return-value]

    def answer(self, context: str, question: str) -> ReaderOutput:
        torch = self.torch
        prompt = self.tok.apply_chat_template(
            build_messages(context, question), tokenize=False, add_generation_prompt=True
        )
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tok.eos_token_id,
            )
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        n_in = enc["input_ids"].shape[1]
        text = self.tok.decode(out[0, n_in:], skip_special_tokens=True)
        return ReaderOutput(text=text, prompt_tokens=int(n_in), latency_ms=ms)
