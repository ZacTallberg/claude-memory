"""Local embedding provider for a sentence-transformers model exported to ONNX WITH its head.

FastEmbed's custom-model path mean-pools the graph's FIRST output (`last_hidden_state`). For a
model whose sentence-transformers pipeline carries more than pooling -- EmbeddingGemma declares
Transformer -> Pooling -> Dense(768->3072) -> Dense(3072->768) -> Normalize -- that silently
skips the projection heads and yields vectors nearly orthogonal to the real embeddings (measured
on this fleet's Turing docint, cos 0.0024). Exports such as onnx-community/embeddinggemma-300m-ONNX
carry the whole pipeline as a second output, `sentence_embedding`; this provider reads THAT, so
pooling, heads and normalisation are the model's own.

It reuses FastEmbedProvider's serialized inference lane, query batching, Matryoshka truncation
and L2 normalisation; only model loading and inference differ.

Config (config.toml [embeddings]):
    provider = "onnx"
    model = "embeddinggemma-300m-onnx"    # a directory under <repo>/models, or an absolute path
    onnx_file = "onnx/model_quantized.onnx"
    max_length = 512                       # document token ceiling
    query_prefix / doc_prefix              # the model's own task prompts
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

from ..config import Config
from ..log import get_logger
from . import model_cache_dir
from .local_fastembed import FastEmbedProvider

log = get_logger(__name__)

OUTPUT = "sentence_embedding"


def resolve_model_dir(model: str) -> Path:
    p = Path(os.path.expanduser(model))
    if p.is_absolute():
        return p
    return Path(model_cache_dir()) / model


class _OnnxSentenceModel:
    """The three calls FastEmbedProvider makes on a model: embed, passage_embed, query_embed."""

    def __init__(self, model_dir: Path, onnx_file: str, max_length: int, threads: int | None,
                 pooling: str = "graph"):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        graph = model_dir / onnx_file
        if not graph.is_file():
            raise FileNotFoundError(f"ONNX graph not found: {graph}")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = int(threads)
            opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(graph), sess_options=opts,
                                             providers=["CPUExecutionProvider"])
        outputs = [o.name for o in self._session.get_outputs()]
        if pooling not in ("graph", "cls", "mean"):
            raise ValueError(f"unknown pooling {pooling!r}; use graph, cls or mean")
        self._pooling = pooling
        self._hidden = next((n for n in ("last_hidden_state", "token_embeddings") if n in outputs), None)
        if pooling != "graph":
            if self._hidden is None:
                raise ValueError(f"{graph.name} exposes {outputs}, no token-level output to pool")
        elif OUTPUT not in outputs:
            # Fail closed: mean-pooling a hidden state here would reproduce the headless defect.
            raise ValueError(f"{graph.name} exposes {outputs}, not {OUTPUT!r}; this provider "
                             "requires an export that includes the sentence-transformers head")
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tok.enable_truncation(max_length=int(max_length))
        pad_id = self._tok.token_to_id("<pad>")
        self._tok.enable_padding(pad_id=0 if pad_id is None else pad_id, pad_token="<pad>")
        self._lock = threading.Lock()   # one ORT run at a time; the provider lane already serializes

    def embed(self, texts):
        texts = list(texts)
        if not texts:
            return []
        enc = self._tok.encode_batch(texts)
        feed = {"input_ids": np.asarray([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in enc], dtype=np.int64)}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
        with self._lock:
            if self._pooling == "graph":
                out = self._session.run([OUTPUT], feed)[0]
            else:
                hidden = self._session.run([self._hidden], feed)[0]
                if self._pooling == "cls":
                    out = hidden[:, 0, :]
                else:
                    mask = feed["attention_mask"][..., None].astype(np.float32)
                    out = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        return [np.asarray(v, dtype=np.float32) for v in out]

    # Task prompts are applied by the provider (query_prefix / doc_prefix), so both are embed().
    passage_embed = embed
    query_embed = embed


class OnnxSentenceProvider(FastEmbedProvider):
    def __init__(self, cfg: Config):   # noqa: D107 - see module docstring
        em = cfg.embeddings
        self.cfg = cfg
        self.model_name = em.model
        model_dir = resolve_model_dir(em.model)
        self._model = _OnnxSentenceModel(model_dir, em.onnx_file, em.max_length, em.threads or None,
                                         pooling=em.pooling)
        probe = np.asarray(self._model.embed([(em.doc_prefix or "") + "probe"])[0], dtype=np.float32)
        self._native_dim = int(probe.shape[0])
        want = int(em.dim)
        if want > self._native_dim:
            raise ValueError(f"configured embeddings.dim={want} exceeds model native dim "
                             f"{self._native_dim} for {self.model_name!r}")
        self.dim = want
        self.name = f"onnx:{self.model_name}:{Path(em.onnx_file).name}:{em.pooling}:{self.dim}"
        self._qpref = em.query_prefix
        self._dpref = em.doc_prefix
        self._lane = threading.Condition()
        self._lane_busy = False
        self._waiting_queries = 0
        self._document_microbatch_size = em.document_microbatch_size
        self._query_batch_lock = threading.Lock()
        self._query_batch: list[dict] = []
        self._query_batch_active = False
        log.info("OnnxSentenceProvider ready model=%s file=%s native_dim=%d use_dim=%d",
                 self.model_name, em.onnx_file, self._native_dim, self.dim)
