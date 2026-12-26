import unittest
import torch
from benchmarks.design import jobs
from benchmarks.transfer import cases, pool
from core.config import _build_config
from models import get_model
from reproduce import plan
from tasks import get_task


class Reproduction(unittest.TestCase):
    def test_plans(self):
        dirs = set()
        seen = set()
        for suite, total in [("main", 960), ("controls", 1549), ("extensions", 87)]:
            rows = list(plan(suite))
            self.assertEqual(len(rows), total)
            for tag, cfg, tf32 in rows:
                path = cfg["paths"]["run_dir"]
                self.assertNotIn(path, dirs)
                dirs.add(path)
                typed = _build_config(cfg)
                if suite == "main":
                    self.assertEqual(typed.train.seed, typed.train.data_seed)
                    self.assertEqual(typed.hardware.dtype, "bfloat16")
                    self.assertEqual(typed.train.max_iters, 50000)
                task = typed.task
                key = (task.name, str(task.params))
                if key not in seen:
                    seen.add(key)
                    t = get_task(task.name, dict(task.params, seed=42))
                    x, y = t.collate(t.generate_val(2), typed.model.block_size)
                    self.assertEqual(x.shape, y.shape)

    def test_forward(self):
        for name in [
            "lstm",
            "gru",
            "lstm_reference",
            "gru_reference",
            "attention_design",
            "positional",
            "mamba2",
            "mamba3",
        ]:
            with self.subTest(model=name):
                config, build = get_model(name)
                kwargs = {}
                if name.startswith("mamba"):
                    kwargs["ssm_kernel"] = "torch"
                if name == "attention_design":
                    kwargs.update(pattern="local", window_size=4, n_global_tokens=1)
                model = build(
                    config(name=name, vocab_size=32, n_layer=1, block_size=16, **kwargs)
                )
                x = torch.randint(32, (2, 8))
                logits, loss = model(x, x)
                self.assertEqual(tuple(logits.shape), (2, 8, 32))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_probes(self):
        self.assertEqual(sum(1 for g in range(3) for _ in jobs(g)), 1476)
        self.assertEqual(len(cases()), 46)
        for args in cases():
            pool(*args, N=2)
