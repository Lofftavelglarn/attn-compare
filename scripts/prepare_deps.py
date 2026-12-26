"""Prepare external code locally. Never patch site-packages."""

import argparse
from hashlib import sha256
from pathlib import Path
from importlib.util import find_spec
import shutil
import re

DEST = Path(__file__).resolve().parents[1] / ".deps"
HASHES = {
    "gdn2.py": "5d93765adcb4e9bf755e7d4160a01d4e2ee8438ec55759d17903223dd18b0324",
    "gdn2_ops/chunk_gdn2.py": "da5ea0f1e2f34b24d667dce5445ab9abc5c212e6ec9dc1f31e0873bdca44e37c",
    "gdn2_ops/fused_recurrent_gdn2.py": "3f3fc7ccb58ca8d5aeb6afcf47f5729ddb43dbd387014e3f19cd359ade54c6a5",
}


def upstream(root):
    package = DEST / "gdn2_upstream"
    files = {}
    for name, digest in HASHES.items():
        src = next(
            (
                p
                for p in root.rglob(Path(name).name)
                if sha256(p.read_bytes()).hexdigest() == digest
            ),
            None,
        )
        if src is None:
            raise ValueError(f"Missing or unexpected version of {name}")
        files[name] = src
    files["LICENSE"] = next(root.glob("LICENSE*"))
    for name, src in files.items():
        dest = package / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        (dest.parent / "__init__.py").touch()
        shutil.copyfile(src, dest)


def carry():
    root = Path(next(iter(find_spec("flashrnn").submodule_search_locations)))
    source = (root / "flashrnn/triton_fused/slstm_fw.py").read_bytes()
    if (
        sha256(source).hexdigest()
        != "4b25ef542b80ab0e0ac7cf17b3cde891a0efcb5932866d9fc7dfef6577bb894c"
    ):
        raise ValueError("Expected the flashrnn 1.0.8 forward kernel")
    code = source.decode().replace(
        "from .triton_utils import",
        "from flashrnn.flashrnn.triton_fused.triton_utils import",
    )
    code, n = re.subn(
        r"(tl\.store\(mat[HCNM]trans_\w+, mat[HCNM]trans(?:_next)?)\.to\(DTYPE\)",
        r"\1",
        code,
    )
    alloc = "[NH, T + 1, NS, effective_B, DH], device=device, dtype="
    if n != 8 or code.count(alloc + "dtype") != 1:
        raise ValueError("Unexpected state layout")
    code = code.replace(alloc + "dtype", alloc + "torch.float32")
    DEST.mkdir(exist_ok=True)
    (DEST / "slstm_carry.py").write_text(
        "# Modified for inference with unrounded FP32 state stores.\n" + code
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gdn2", type=Path)
    parser.add_argument("--carry", action="store_true")
    args = parser.parse_args()
    if args.gdn2:
        upstream(args.gdn2)
    if args.carry:
        carry()
