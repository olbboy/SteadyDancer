"""Disk cache for T5 prompt embeddings.

Loading the 11 GB umt5-xxl encoder takes longer than the encoding itself, and the negative
prompt never changes. Embeddings are stored per (encoder id, text) so a second run with the
same prompts never loads T5 at all.
"""
import hashlib
import os
import tempfile

from safetensors.torch import load_file, save_file

__all__ = ["TextEmbeddingCache", "default_cache_dir"]


def default_cache_dir():
    base = os.environ.get("STEADYDANCER_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "steadydancer")
    return os.path.join(base, "text-embeddings")


class TextEmbeddingCache:

    def __init__(self, root, model_id):
        self.root = str(root)
        self.model_id = model_id

    def _path(self, text):
        digest = hashlib.sha256(f"{self.model_id}\0{text}".encode("utf-8")).hexdigest()
        return os.path.join(self.root, digest[:2], f"{digest}.safetensors")

    def encode(self, texts, encode_fn):
        """Return one embedding per text, calling ``encode_fn(missing_texts)`` only for misses."""
        results = [None] * len(texts)
        missing = []
        for i, text in enumerate(texts):
            path = self._path(text)
            if os.path.exists(path):
                results[i] = load_file(path)["embedding"]
            else:
                missing.append(i)
        if missing:
            fresh = encode_fn([texts[i] for i in missing])
            for i, emb in zip(missing, fresh):
                emb = emb.detach().to("cpu").contiguous()
                path = self._path(texts[i])
                os.makedirs(os.path.dirname(path), exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
                os.close(fd)
                try:
                    save_file({"embedding": emb}, tmp)
                    os.replace(tmp, path)  # atomic: concurrent runs never see a half-written file
                except BaseException:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
                    raise
                results[i] = emb
        return results
