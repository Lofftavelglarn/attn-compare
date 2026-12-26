"""Optional controls for grouping assignments, balancing counts and hard sorting."""

import hashlib
import random

import numpy as np

from .sorting import StringSortingTask
from .base import DatasetItem
from .ruler import RulerTask
from .selective_count import SelectiveCountTask


class GroupedRulerTask(RulerTask):
    def __init__(self, *args, assignment_layout=None, **kwargs):
        super().__init__(*args, **kwargs)
        if assignment_layout not in (None, "grouped_target"):
            raise ValueError("Unsupported RULER assignment layout")
        self.grouped_target = assignment_layout == "grouped_target"

    def _sample_one(self):
        item = super()._sample_one()
        if not self.grouped_target:
            return item
        starts = np.flatnonzero(item.prompt == self.EQUALS_ID) - 1
        is_target = np.isin(item.prompt[starts], item.answer)
        target_slots = np.flatnonzero(is_target)
        first = target_slots[0]
        reordered = np.arange(len(starts))
        grouped_slots = np.arange(first, first + len(target_slots))
        remaining = np.ones(len(starts), dtype=bool)
        remaining[grouped_slots] = False
        reordered[grouped_slots] = target_slots
        reordered[remaining] = np.flatnonzero(~is_target)
        offsets = np.arange(4)
        prompt = item.prompt.copy()
        prompt[starts[:, None] + offsets] = item.prompt[
            starts[reordered, None] + offsets
        ]
        return DatasetItem(
            prompt,
            item.answer,
            metadata={**item.metadata, "assignment_layout": "grouped_target"},
        )


class BalancedCountTask(SelectiveCountTask):
    def __init__(self, *args, target_count_range=None, **kwargs):
        super().__init__(*args, **kwargs)
        if target_count_range is not None:
            low, high = target_count_range
            if not 1 <= low <= high <= self.seq_len:
                raise ValueError("target_count_range must lie inside 1..seq_len")
        self.target_count_range = target_count_range

    def _sample_one(self):
        if self.target_count_range is None:
            return super()._sample_one()
        low, high = self.target_count_range
        count = int(self.rng.integers(low, high + 1))
        query = int(self.rng.integers(self.n_symbols))
        other = self.rng.integers(
            self.n_symbols - 1, size=self.seq_len - 1, dtype=np.int64
        )
        other += other >= query
        positions = self.rng.choice(self.seq_len - 1, size=count - 1, replace=False)
        other[positions] = query
        symbols = np.append(other, query)
        return DatasetItem(
            self.SYMBOL_LOW + symbols,
            np.array([self.CLASS_LOW + count], dtype=np.int64),
            metadata={
                "query_symbol": query,
                "final_count": count,
                "seq_len": self.seq_len,
                "n_symbols": self.n_symbols,
            },
        )


class MixedSort(StringSortingTask):
    def sample_train(self, n=1):
        batch = super().sample_train(n)
        for i, sample in enumerate(batch):
            # A stable independent coin per prompt leaves the base RNG and resume untouched.
            digest = hashlib.blake2b(
                sample.prompt.tobytes(), digest_size=16, person=b"study22-sort"
            ).digest()
            if digest[0] >= 128:
                continue
            rng = random.Random(int.from_bytes(digest[1:], "little"))
            words = sample.metadata["items"].copy()
            a, b = rng.sample(range(len(words)), 2)
            u, v = words[a], words[b]
            p = rng.randint(1, min(4, len(u) - 1, len(v) - 1))
            ch = v[p]
            if ch == u[p]:
                ch = rng.choice([z for z in self.char_to_id if z != ch])
            words[b] = u[:p] + ch + v[p + 1 :]
            ordered = sorted(words)
            changed = DatasetItem(
                prompt=np.append(self._encode_items(words), self.SORT_ID),
                answer=np.append(self._encode_items(ordered), self.EOS_ID),
                metadata=dict(
                    n_items=len(words),
                    items=words,
                    sorted_items=ordered,
                    prefix=p,
                    pair=(a, b),
                ),
            )
            if self._prompt_key(changed) not in self._val_prompts:
                batch[i] = changed
        return batch
