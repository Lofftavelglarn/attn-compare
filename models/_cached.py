"""Single-token state updates shared by the SSM blocks."""

import torch
from torch.nn import functional as F
from core.model import Transformer


class CachedModel(Transformer):
    def _step_token(self, token, caches):
        x = self.transformer.drop(self.transformer.wte(token))
        for block, cache in zip(self.transformer.h, caches):
            x = x + block.mixer.step(block.norm(x), cache)
        return self.lm_head(self.transformer.ln_f(x))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        if idx.size(1) == 0:
            raise ValueError("Autoregressive generation requires a nonempty prompt")
        caches = [
            block.mixer.allocate_inference_cache(idx.size(0))
            for block in self.transformer.h
        ]
        logits = None
        for position in range(idx.size(1)):
            logits = self._step_token(idx[:, position : position + 1], caches)
        for step in range(max_new_tokens):
            scores = logits[:, -1] / temperature
            if top_k is not None:
                values, _ = torch.topk(scores, min(top_k, scores.size(-1)))
                scores[scores < values[:, [-1]]] = -float("inf")
            next_token = torch.multinomial(F.softmax(scores, dim=-1), 1)
            idx = torch.cat((idx, next_token), dim=1)
            if step + 1 < max_new_tokens:
                logits = self._step_token(next_token, caches)
        return idx
