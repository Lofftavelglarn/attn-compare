"""Compare the actual KV64 model to the stock attention_design implementation."""

import json

import torch
from .device import require_device

require_device()
from .attention import (
    ATT,
    Config,
    DesignedAttention,
    SDPBackend,
    Transformer,
    build,
    sdpa_kernel,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
for mode in ATT:
    torch.manual_seed(42)
    model = build(mode, 128, 64, 3, 512)
    cfg = Config(
        n_layer=3,
        n_head=2,
        n_embd=128,
        vocab_size=8192,
        block_size=512,
        pattern="local" if mode in ("window", "sparse") else "full",
        window_size=256,
        n_global_tokens=128 if mode == "sparse" else 0,
    )
    ref = Transformer(cfg, attention=DesignedAttention).cuda()
    ref.load_state_dict(model.state_dict(), strict=True)
    ids = torch.randint(8192, (4, 512), device="cuda")
    y = torch.full_like(ids, -1)
    y[:, 128::6] = ids[:, 129::6]
    with sdpa_kernel(SDPBackend.MATH):
        a, loss = ref(ids, y)
        loss.backward()
    with torch.autocast("cuda", torch.bfloat16):
        z, test = model(ids, y)
    test.backward()

    def rel(u, v):
        return float(
            (u.detach() - v.detach().float()).norm()
            / u.detach().norm().clamp_min(1e-10)
        )

    err = rel(a, z)
    grads = {
        name: rel(p.grad, model.get_parameter(name).grad)
        for name, p in ref.named_parameters()
    }
    print(
        json.dumps(
            dict(
                mode=mode,
                output=err,
                loss=float(test.detach()),
                max_grad=max(grads.values()),
                per_tensor=grads,
            )
        )
    )
    assert err < 0.03 and all(0 <= v < 0.08 for v in grads.values())
