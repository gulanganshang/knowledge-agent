# -*- coding: utf-8 -*-
"""
vectorstore.py —— RAG 链路第 2 步：向量化 + 向量检索

教学分层（便于理解生产架构）：
1. Embedding：把文本转成固定维度向量。本文件内置一个"词频哈希向量器"用于无依赖演示；
   生产环境替换成 bge-m3 / text-embedding 等真实模型（见底部 embedding 接口注释）。
2. VectorStore：存放向量并做相似度检索。这里用内存 + 余弦相似度；
   可平滑替换为 FAISS / Milvus / Chroma。
3. 混合检索：向量（语义）+ BM25 关键词（精确匹配），再用 RRF 融合两路结果。

面试常问：纯向量检索擅长语义近义，但专有名词/精确短语容易漏；纯关键词擅长精确匹配，
但理解不了同义表达。混合检索可以互补。
"""

from __future__ import annotations
import math
import re
import zlib
from collections import Counter
from dataclasses import dataclass

from ingest import Chunk


# ---------- 简易中文分词（按 2-gram 切字 + 英文/数字整词） ----------
# 停用词：疑问、连接、泛指等无实义字，避免“公司/办公/哪里”这类词造成误命中
_STOP_CHARS = set("的在了是有什么哪里怎么哪些吗呢啊我你他她它和与及或")


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens: list[str] = []
    # 英文、数字整词
    tokens += re.findall(r"[a-z0-9]+", text)
    # 中文按二元 gram 切分，过滤含停用字的 gram
    han = [ch for ch in re.findall(r"[\u4e00-\u9fa5]", text) if ch not in _STOP_CHARS]
    tokens += ["".join(pair) for pair in zip(han, han[1:])]
    return tokens


# 说明：本分词为教学简化版（二元 gram），短query、口语化表达容易漏词；
# 生产环境用 jieba / 真实 Embedding 解决，不要把这里的分词效果当成生产水平。

# ---------- 词频哈希向量器（演示用，非真实语义向量） ----------
class HashEmbedder:
    """
    把文本映射到固定维度的稀疏向量。仅用于本地跑通流程。
    替换为真实 Embedding 时，只需保持 embed(text) -> list[float] 的接口不变。
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            # 用 crc32 而不是内置 hash()：Python 3 的字符串 hash 每进程加盐，
            # 换一次运行向量就会变，检索结果不可复现。
            idx = zlib.crc32(tok.encode("utf-8")) % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ---------- BM25 风格的关键词打分（演示简化版） ----------
@dataclass
class BM25Index:
    docs: list[Chunk]
    doc_tokens: list[list[str]]
    tf: list[Counter]

    @classmethod
    def build(cls, chunks: list[Chunk]) -> "BM25Index":
        doc_tokens = [tokenize(c.text) for c in chunks]
        tf = [Counter(toks) for toks in doc_tokens]
        return cls(docs=chunks, doc_tokens=doc_tokens, tf=tf)

    def score(self, query: str) -> list[tuple[float, Chunk]]:
        q_tokens = tokenize(query)
        scores: list[float] = []
        for counter in self.tf:
            # 简化 BM25：词频求和
            scores.append(sum(counter.get(t, 0) for t in q_tokens))
        ranked = sorted(
            zip(scores, self.docs), key=lambda x: x[0], reverse=True
        )
        return [(s, d) for s, d in ranked if s > 0]


# ---------- 向量库 ----------
class VectorStore:
    def __init__(self, embedder: HashEmbedder | None = None):
        self.embedder = embedder or HashEmbedder()
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []
        self.bm25: BM25Index | None = None

    def add(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.vectors = [self.embedder.embed(c.text) for c in chunks]
        self.bm25 = BM25Index.build(chunks)

    def semantic_search(self, query: str, top_k: int = 3) -> list[tuple[float, Chunk]]:
        qv = self.embedder.embed(query)
        scored = [(cosine(qv, v), c) for v, c in zip(self.vectors, self.chunks)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

    @staticmethod
    def rrf_fuse(
        *ranked_lists: list[tuple[float, Chunk]], k: int = 60
    ) -> list[Chunk]:
        """RRF（倒数排名融合）：多路检索结果按排名加权合并，避免两路量纲不一致。"""
        score: dict[str, float] = {}
        merged: dict[str, Chunk] = {}
        for ranked in ranked_lists:
            for rank, (_, chunk) in enumerate(ranked):
                score[chunk.chunk_id] = score.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank + 1)
                merged[chunk.chunk_id] = chunk
        ordered = sorted(score, key=lambda cid: score[cid], reverse=True)
        return [merged[cid] for cid in ordered]

    def hybrid_search(
        self, query: str, top_k: int = 3, min_keyword_hits: int = 2
    ) -> list[Chunk]:
        semantic = self.semantic_search(query, top_k=top_k)
        keyword = self.bm25.score(query) if self.bm25 else []
        fused = self.rrf_fuse(semantic, keyword)
        # 相关性门槛：片段至少命中 2 个查询实义词才召回；仅命中“公司/办公”等泛指词视为无依据，
        # 返回空以触发拒答。生产环境用真实 Embedding 相似度阈值 + rerank 分数替代本规则。
        q_tokens = set(tokenize(query))
        hit = [
            c for c in fused
            if len(q_tokens & set(tokenize(c.text))) >= min_keyword_hits
        ]
        return hit[:top_k] if hit else []


# ---------- 真实 Embedding 替换示例（生产环境用，默认不启用） ----------
# from langchain_huggingface import HuggingFaceEmbeddings
# class RealEmbedder:
#     def __init__(self):
#         self.model = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")
#     def embed(self, text: str) -> list[float]:
#         return self.model.embed_query(text)
