# -*- coding: utf-8 -*-
"""
ingest.py —— RAG 链路第 1 步：文档加载与切分（Chunking）

对应概念：
- Load：读取原始文档（这里是 Markdown）
- Split：把长文档切成带 overlap 的小块（chunk），每块保留来源信息
- 后续 embed.py 会把这些小块转成向量入库

教学要点：
- chunk 太大：检索上下文噪声多、还可能超出模型上下文窗口
- chunk 太小：语义不完整，回答容易断章取义
- overlap（重叠）：避免把一句完整的话从中间切断
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import re


@dataclass
class Chunk:
    """一个文档片段，text 是内容，metadata 记录来源，便于回答时溯源引用。"""
    chunk_id: str
    text: str
    source: str
    section: str
    metadata: dict = field(default_factory=dict)


def load_markdown(path: str | Path) -> str:
    """读取 Markdown 原文。真实场景这里会换成 PDF / Word / HTML 解析器。"""
    return Path(path).read_text(encoding="utf-8")


def split_by_section(text: str) -> list[tuple[str, str]]:
    """按二级标题（## ）切分，得到 (小节标题, 小节正文) 列表。"""
    # 去掉一级标题行
    text = re.sub(r"^# .*\n", "", text, count=1)
    parts = re.split(r"\n## ", text)
    sections: list[tuple[str, str]] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        lines = part.split("\n", 1)
        title = lines[0].strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        sections.append((title, body))
    return sections


def chunk_text(text: str, max_chars: int = 120, overlap: int = 30) -> list[str]:
    """
    按句子切分并组装成固定长度的 chunk，块之间保留 overlap 字符。
    教学用的简化版；生产环境一般按 token 数切分（如 LangChain 的 RecursiveCharacterTextSplitter）。
    """
    sentences = [s.strip() for s in re.split(r"(?<=[。！？\n])", text) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) <= max_chars:
            current += sent
        else:
            if current:
                chunks.append(current)
            # 用前一块的尾部做 overlap，保持上下文衔接
            current = current[-overlap:] + sent if overlap else sent
    if current:
        chunks.append(current)
    return chunks


def build_chunks(md_path: str | Path, max_chars: int = 120, overlap: int = 30) -> list[Chunk]:
    """完整入口：文档 -> 小节 -> chunk -> 带元数据的 Chunk 列表。"""
    raw = load_markdown(md_path)
    chunks: list[Chunk] = []
    idx = 0
    for title, body in split_by_section(raw):
        for piece in chunk_text(body, max_chars=max_chars, overlap=overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"c{idx:03d}",
                    text=piece,
                    source=Path(md_path).name,
                    section=title,
                    metadata={"section": title},
                )
            )
            idx += 1
    return chunks


if __name__ == "__main__":
    demo = build_chunks(Path(__file__).parent / "data" / "knowledge.md")
    for c in demo:
        print(f"[{c.chunk_id}] {c.section} | {c.text[:50]}")
    print(f"\n共生成 {len(demo)} 个 chunk")
