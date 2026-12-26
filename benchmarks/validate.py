import json
import math

import torch
from .device import require_device

require_device()
from .attention import ATT, build, cached, mix

torch.manual_seed(127)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
for h in (64, 128):
    for mode in ATT:
        for t in (512, 2560):
            x = [
                torch.randn(
                    1, 2, t, h, device="cuda", dtype=torch.bfloat16, requires_grad=True
                )
                for _ in range(3)
            ]
            y = mix(mode, *x)
            g = torch.randn_like(y)
            grads = torch.autograd.grad(y, x, g)
            q, k, v = [u.detach().float().requires_grad_() for u in x]
            i = torch.arange(t, device="cuda")[:, None]
            j = i.T
            allowed = j <= i
            if mode == "window":
                allowed &= j >= i - 255
            if mode == "sparse":
                allowed &= (j >= i - 255) | ((j // 128) % 16 == 0)
            ref = (
                (q @ k.transpose(-1, -2) / math.sqrt(h)).masked_fill(
                    ~allowed, -torch.inf
                )
            ).softmax(-1) @ v
            gold = torch.autograd.grad(ref, (q, k, v), g.float())
            errs = [
                float((r - u.float()).norm() / r.norm())
                for r, u in zip((ref, *gold), (y, *grads))
            ]
            assert max(errs) < 0.015, errs
            print(json.dumps(dict(mode=mode, h=h, t=t, qkv=[*errs])))
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            m = build(mode, 128, h, 2, 2560).eval()
            x = torch.randint(8192, (1, 2560), device="cuda")
            ref = m(x, x)[0]
            z = x.clone()
            z[:, 2304:] = 1
            assert torch.equal(m(z, z)[0][:, :2304], ref[:, :2304])
            out, c = cached(m, x[:, :2048], extra=512)
            steps = [out]
            for p in range(2048, 2560):
                out, c = cached(m, x[:, p : p + 1], c, p)
                steps.append(out)
            err = (torch.cat(steps, 1).float() - ref[:, 2047:].float()).norm(
                dim=-1
            ) / ref[:, 2047:].float().norm(dim=-1)
            print(json.dumps(dict(mode=mode, h=h, max_cache=float(err.max()))))
            assert err.max() < 0.04
