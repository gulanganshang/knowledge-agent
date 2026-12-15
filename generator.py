# -*- coding: utf-8 -*-
"""
generator.py —— RAG 链路第 3 步：上下文增强生成（Augmented Generation）

职责：
1. 把检索到的 chunk 拼成带编号的上下文；
2. 构造 Prompt（要求模型只依据上下文回答，无依据时拒答，并标注引用来源）；
3. 调用大模型生成答案；本地没有模型时走确定性回退，保证 demo 可直接运行。

设计要点（面试可讲）：
- 幻觉控制：Prompt 明确"上下文不足就说不知道"，不要让模型自由发挥；
- 溯源：答案引用 chunk 编号，对应到具体小节与文档；
- 模型可替换：LLM 适配层只暴露 answer(prompt) -> str，接 Ollama / OpenAI 兼容接口即可。
"""

from __future__ import annotations
from dataclasses import dataclass

from ingest import Chunk


@dataclass
class Answer:
    text: str
    sources: list[Chunk]
    prompt: str
    model_used: str


PROMPT_TEMPLATE = """你是企业内部知识库助手。请只依据下面的【参考资料】回答用户问题。
如果参考资料中没有相关信息，请直接回答"未在知识库中找到相关依据"，不要编造。
回答末尾用 [编号] 标注引用的参考资料。

【参考资料】
{context}

【用户问题】
{question}

【回答】"""


def build_context(chunks: list[Chunk]) -> str:
    lines = []
    for i, c in enumerate(chunks, start=1):
        lines.append(f"[{i}]（来源：{c.source} / {c.section}）{c.text}")
    return "\n".join(lines)


def fallback_answer(question: str, chunks: list[Chunk]) -> str:
    """无大模型时的确定性回退：直接拼接最相关的 chunk 原文，演示检索链路是否打通。"""
    if not chunks:
        return "未在知识库中找到相关依据。"
    parts = [f"（依据 {c.section}）{c.text}" for c in chunks]
    return "；".join(parts) + "。"


def _context_from_prompt(prompt: str) -> str:
    """从 prompt 中解析出【参考资料】原文，供回退模式使用。"""
    return prompt.split("【参考资料】", 1)[-1].split("【用户问题】", 1)[0].strip()


class LLMAdapter:
    """
    大模型适配层。默认本地模式（fallback）。
    接真实模型时，把 USE_REAL 置 True 并实现 call_real；
    可对接 Ollama（本地 Qwen/Llama）或任意 OpenAI 兼容接口。
    """

    USE_REAL = False

    def call(self, prompt: str) -> tuple[str, str]:
        if self.USE_REAL:
            text = self.call_real(prompt)
            return text, "real-llm"
        return fallback_answer_from_prompt(prompt), "local-fallback"

    def call_real(self, prompt: str) -> str:
        # 示例（取消注释并配置后使用）：
        # import urllib.request, json
        # req = urllib.request.Request(
        #     "http://localhost:11434/api/generate",
        #     data=json.dumps({"model": "qwen2.5:7b", "prompt": prompt, "stream": False}).encode(),
        #     headers={"Content-Type": "application/json"},
        # )
        # with urllib.request.urlopen(req) as resp:
        #     return json.loads(resp.read())["response"]
        raise NotImplementedError("请在 call_real 中接入你的大模型")


def fallback_answer_from_chunks(chunks: list[Chunk]) -> str:
    if not chunks:
        return "未在知识库中找到相关依据。"
    parts = [f"（依据 {c.section}）{c.text}" for c in chunks]
    return "；".join(parts) + "。"


def generate(question: str, chunks: list[Chunk], llm: LLMAdapter | None = None) -> Answer:
    context = build_context(chunks)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    llm = llm or LLMAdapter()
    if llm.USE_REAL:
        text, model_used = llm.call(prompt)
    else:
        # 回退模式：不经过模型，直接基于召回片段组织答案，避免把 prompt 原样吐出
        text, model_used = fallback_answer_from_chunks(chunks), "local-fallback"
    return Answer(text=text.strip(), sources=chunks, prompt=prompt, model_used=model_used)
