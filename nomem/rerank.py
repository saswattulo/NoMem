"""Optional second-pass reranking with a small cross-encoder (no LLM).

The first pass (keyword, vector, entity, time and slot rankers) is fast but
judges each message on its own words. A cross-encoder reads the question and
a message together and scores how well the message answers it. It is too slow
to run over every message, so it only reorders the first pass's top
``depth`` matches, and its order is blended with the first pass's rather than
replacing it.

Install with ``pip install "nomem-ai[rerank]"`` (onnxruntime, tokenizers,
huggingface_hub). The default model is ``cross-encoder/ms-marco-MiniLM-L6-v2``
(22M parameters, int8 ONNX, about 23 MB, downloaded once from Hugging Face).
On LoCoMo it adds about 190 ms per query at ``depth=50`` on 4 CPU cores
(AVX-512 VNNI; about 380 ms with the AVX2 build).

    from nomem import NoMem
    from nomem.rerank import CrossEncoderReranker

    mem = NoMem(reranker=CrossEncoderReranker())
"""
from __future__ import annotations

import platform
from dataclasses import replace
from typing import Optional, Sequence

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


def _cpu_flags() -> set:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def _default_onnx_file() -> str:
    """The int8 build that runs best on this CPU (AVX-512 VNNI is ~2x AVX2)."""
    arch = platform.machine().lower()
    if arch in ("arm64", "aarch64"):
        return "onnx/model_qint8_arm64.onnx"
    flags = _cpu_flags()
    if "avx512_vnni" in flags:
        return "onnx/model_qint8_avx512_vnni.onnx"
    if "avx512f" in flags:
        return "onnx/model_qint8_avx512.onnx"
    return "onnx/model_quint8_avx2.onnx"


class CrossEncoderReranker:
    """Reorder the top ``depth`` search hits with a cross-encoder.

    Args:
        model: Hugging Face repo id, or a local folder holding
            ``tokenizer.json`` and the ONNX file.
        depth: How many first-pass hits to rescore. More finds matches buried
            deeper but costs time roughly in proportion (50 is about 200 ms).
        onnx_file: Path of the ONNX model inside ``model``. Defaults to the
            int8 build for this CPU (ARM64, x86 AVX-512 VNNI, AVX-512 or AVX2).
        max_length: Tokens per (question, message) pair; longer is cut.
        threads: ONNX Runtime intra-op threads (``None`` = its default).
        rrf_k: Blending constant. Each hit's new score is
            ``1/(rrf_k + first_pass_rank) + 1/(rrf_k + cross_encoder_rank)``,
            so a strong first-pass match is not thrown away by one bad score.
    """

    def __init__(self, model: str = DEFAULT_MODEL, *, depth: int = 50,
                 onnx_file: Optional[str] = None, max_length: int = 256,
                 threads: Optional[int] = None, rrf_k: int = 60):
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as e:  # pragma: no cover - exercised without the extra
            raise ImportError('CrossEncoderReranker needs: pip install "nomem-ai[rerank]"') from e
        self._np = np
        self.model = model
        self.depth = depth
        self.rrf_k = rrf_k
        tok_path, onnx_path = self._files(model, onnx_file or _default_onnx_file())
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(max_length)
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self.session.get_inputs()}

    @staticmethod
    def _files(model: str, onnx_file: str) -> tuple[str, str]:
        from pathlib import Path
        local = Path(model)
        if local.is_dir():
            return str(local / "tokenizer.json"), str(local / onnx_file)
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:  # pragma: no cover
            raise ImportError('CrossEncoderReranker needs: pip install "nomem-ai[rerank]"') from e
        return hf_hub_download(model, "tokenizer.json"), hf_hub_download(model, onnx_file)

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        """Relevance of each text to ``query`` (higher is better)."""
        if not texts:
            return []
        np = self._np
        enc = self.tokenizer.encode_batch([(query, t) for t in texts])
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
        out = self.session.run(None, feed)[0]
        return [float(x) for x in out.reshape(len(texts), -1)[:, 0]]

    def rerank(self, query: str, hits: list) -> list:
        """``hits`` reordered: the top ``depth`` blended with the cross-encoder."""
        head, tail = hits[: self.depth], hits[self.depth:]
        if len(head) < 2:
            return list(hits)
        sc = self.scores(query, [h.message.content for h in head])
        ce_rank = {j: r for r, j in enumerate(sorted(range(len(head)), key=lambda j: -sc[j]))}
        k = self.rrf_k
        blended = [(1 / (k + j) + 1 / (k + ce_rank[j]), j) for j in range(len(head))]
        blended.sort(key=lambda t: (-t[0], t[1]))
        out = [replace(head[j], score=s, reasons=head[j].reasons + [f"rerank {sc[j]:.2f}"])
               for s, j in blended]
        return out + tail
