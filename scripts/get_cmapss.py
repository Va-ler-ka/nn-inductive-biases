"""Загрузка FD001 из зеркала ЛР3 без перезаписи имеющихся файлов."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

SOURCE = "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master"
FILES = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}


def prepare(root=Path("data/CMAPSS")):
    root.mkdir(exist_ok=True, parents=True)
    for name, digest in FILES.items():
        dest = root / name
        if dest.exists():
            data = dest.read_bytes()
        else:
            with urlopen(f"{SOURCE}/{name}", timeout=90) as response:
                data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"{name}: контрольная сумма не совпала")
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(data)
        print(name, len(data))


if __name__ == "__main__":
    prepare()
