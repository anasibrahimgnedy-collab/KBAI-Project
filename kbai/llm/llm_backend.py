"""Shared LLM adapter: `llm(prompt: str) -> str` plus usage accounting.

The whole system uses ONE callable so that Direct LLM, Traditional RAG and Agentic RAG
can be compared with the same model. Any function can be wrapped in LLMClient; the
bundled HFChatLLM runs a pretrained Hugging Face chat model locally (inference only).

Select the model with the KB_LLM environment variable or create_llm(spec):
    hf:Qwen/Qwen3-1.7B        local Hugging Face chat model (default: DEFAULT_LLM)
"""
from __future__ import annotations

import os
import re
import threading
import time

DEFAULT_LLM = 'hf:Qwen/Qwen3-1.7B'
_THINK = re.compile(r'<think>.*?</think>', re.DOTALL | re.IGNORECASE)


def strip_reasoning(text):
    """Remove model 'thinking' blocks so they never reach parsers or the UI."""
    text = _THINK.sub('', text)
    if '</think>' in text:                    # unterminated opening tag was cut by the template
        text = text.split('</think>', 1)[1]
    return text.strip()


class LLMClient:
    """Wrap any `fn(prompt) -> str`; counts calls, tokens (when the backend reports them) and time."""

    def __init__(self, fn, name='llm'):
        if not callable(fn):
            raise TypeError('fn must be callable.')
        self.fn, self.name = fn, name
        self._lock = threading.Lock()
        self.reset_usage()

    def reset_usage(self):
        self.calls = self.prompt_tokens = self.completion_tokens = 0
        self.seconds = 0.0

    def usage(self):
        return {'llm_calls': self.calls, 'prompt_tokens': self.prompt_tokens,
                'completion_tokens': self.completion_tokens, 'llm_seconds': round(self.seconds, 3)}

    def __call__(self, prompt):
        start = time.perf_counter()
        try:
            return self.fn(prompt)
        finally:
            usage = getattr(self.fn, 'last_usage', None) or (0, 0)
            with self._lock:
                self.calls += 1
                self.prompt_tokens += usage[0]
                self.completion_tokens += usage[1]
                self.seconds += time.perf_counter() - start


class HFChatLLM:
    """Local Hugging Face causal chat model, greedy decoding (deterministic), CPU or GPU."""

    def __init__(self, model_name, max_new_tokens=400, device=None):
        self.model_name, self.max_new_tokens, self.device = model_name, max_new_tokens, device
        self._model = self._tokenizer = None
        self._lock = threading.Lock()
        self.last_usage = (0, 0)

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.device = self.device or ('cuda' if torch.cuda.is_available() else 'cpu')
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name, dtype=torch.float16 if self.device == 'cuda' else torch.float32
            ).to(self.device).eval()
        return self._model, self._tokenizer

    def __call__(self, prompt):
        import torch
        with self._lock:                      # one generation at a time per model instance
            model, tok = self._load()
            kwargs = {'enable_thinking': False}
            try:
                text = tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                               add_generation_prompt=True, **kwargs)
            except TypeError:
                text = tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                               add_generation_prompt=True)
            inputs = tok(text, return_tensors='pt').to(self.device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            new = out[0, inputs['input_ids'].shape[1]:]
            self.last_usage = (int(inputs['input_ids'].shape[1]), int(new.shape[0]))
            return strip_reasoning(tok.decode(new, skip_special_tokens=True))


def create_llm(spec=None):
    """spec: 'hf:<model id>' (default from KB_LLM or DEFAULT_LLM). Returns an LLMClient."""
    spec = spec or os.environ.get('KB_LLM') or DEFAULT_LLM
    kind, _, name = spec.partition(':')
    if kind != 'hf' or not name:
        raise ValueError("LLM spec must look like 'hf:<model id>'. To use another backend, wrap a "
                         'function in LLMClient(fn).')
    return LLMClient(HFChatLLM(name), name=spec)
