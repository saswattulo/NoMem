"""Exploratory cached Potion fallback; not official Model2Vec."""
import json, struct, unicodedata
from functools import lru_cache
import numpy as np
from nomem.embed import Embedder
from nomem.textnorm import clean

class LocalPotion(Embedder):
    def __init__(self, path):
        cfg = json.loads((path / "tokenizer.json").read_text())["model"]
        assert cfg["type"] == "WordPiece"
        self.vocab = cfg["vocab"]
        self.unk = self.vocab[cfg["unk_token"]]
        with (path / "model.safetensors").open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            meta = json.loads(f.read(n))["embeddings"]
            assert meta["dtype"] == "F32"
            start, end = meta["data_offsets"]
            f.seek(8+n+start)
            self.mat = np.frombuffer(f.read(end-start), dtype="<f4").reshape(meta["shape"])
    @lru_cache(maxsize=65536)
    def piece(self, word):
        if len(word)>100:
            return ()
        ids = []
        i = 0
        while i<len(word):
            for j in range(len(word), i, -1):
                tok = ("" if i==0 else "##")+word[i:j]
                if tok in self.vocab:
                    ids.append(self.vocab[tok])
                    i=j
                    break
            else:
                return ()
        return tuple(ids)
    def encode(self, texts):
        result = []
        for text in texts:
            text = unicodedata.normalize("NFD",clean(text).lower())
            parts = []
            current = []
            for ch in text:
                cat = unicodedata.category(ch)
                if cat=="Mn" or cat in ("Cc","Cf") and not ch.isspace():
                    continue
                if ch.isspace() or cat.startswith("P") or ord(ch)<128 and not ch.isalnum():
                    if current:
                        parts.append("".join(current)); current=[]
                    if not ch.isspace():
                        parts.append(ch)
                else:
                    current.append(ch)
            if current: parts.append("".join(current))
            ids = [i for w in parts for i in self.piece(w) if i != self.unk]
            vec = self.mat[ids].mean(axis=0) if ids else np.zeros(self.mat.shape[1],dtype=np.float32)
            norm = np.linalg.norm(vec)
            result.append((vec/norm if norm else vec).tolist())
        return result
