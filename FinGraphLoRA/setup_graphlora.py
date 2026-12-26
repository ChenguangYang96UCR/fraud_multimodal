"""Fetch a pinned, unmodified copy of the official GNN implementation."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

REV = "aa9ab3dec32cee143c27fdbf07806d33356690db"
URL = (
    f"https://raw.githubusercontent.com/AllminerLab/GraphLoRA/{REV}/model/GNN_model.py"
)
SHA = "a4bdec6671aaffadfaea110004b3394a4527e92a3b7903ce9c9756dcdcaa614f"
path = Path(__file__).parent / "fin/upstream.py"
if __name__ == "__main__":
    data = path.read_bytes() if path.exists() else urlopen(URL, timeout=60).read()
    if sha256(data).hexdigest() != SHA:
        raise ValueError("Unexpected upstream version")
    path.write_bytes(data)
    print("GraphLoRA verified:", REV)
