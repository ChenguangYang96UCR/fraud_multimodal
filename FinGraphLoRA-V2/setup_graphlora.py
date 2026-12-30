"""Verify the bundled official GraphLoRA implementation without network access."""

from hashlib import sha256
from pathlib import Path

REV = "aa9ab3dec32cee143c27fdbf07806d33356690db"
SOURCE = f"https://github.com/AllminerLab/GraphLoRA/blob/{REV}/model/GNN_model.py"
SHA = "a4bdec6671aaffadfaea110004b3394a4527e92a3b7903ce9c9756dcdcaa614f"
path = Path(__file__).resolve().parent / "fin/upstream.py"

if __name__ == "__main__":
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Restore fin/upstream.py from the FinGraphLoRA archive.")
    if sha256(path.read_bytes()).hexdigest() != SHA:
        raise SystemExit(f"Checksum mismatch for {path}. Expected the unmodified source from {SOURCE}")
    print("GraphLoRA verified offline:", REV)
