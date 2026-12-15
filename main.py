# -*- coding: utf-8 -*-
"""
main.py —— 入口：加载知识库 -> 建向量库 -> Agent 问答

运行方式：
    python3 main.py
    或交互模式：
    python3 main.py --interactive

目录对应 RAG/Agent 流程：
    ingest.py      文档加载与切分
    vectorstore.py 向量化、混合检索
    generator.py   上下文增强生成
    agent.py       Agent 编排与反思循环
"""

from __future__ import annotations
import argparse
from pathlib import Path

from ingest import build_chunks
from vectorstore import VectorStore
from agent import RAGAgent

DATA_FILE = Path(__file__).parent / "data" / "knowledge.md"


def build_agent() -> RAGAgent:
    chunks = build_chunks(DATA_FILE)
    store = VectorStore()
    store.add(chunks)
    print(f"已入库 {len(chunks)} 个文档片段\n")
    return RAGAgent(store)


def ask(agent: RAGAgent, question: str) -> None:
    answer = agent.run(question)
    print("=" * 60)
    print(f"问题：{question}")
    print("-" * 60)
    for step in agent.trace.steps:
        print("  " + step)
    print("-" * 60)
    print(f"回答：{answer.text}")
    if answer.sources:
        print("引用来源：")
        for i, c in enumerate(answer.sources, start=1):
            print(f"  [{i}] {c.source} / {c.section}")
    print("=" * 60 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Knowledge Agent：RAG 检索 + Agent 编排")
    parser.add_argument("--interactive", action="store_true", help="交互问答模式")
    args = parser.parse_args()

    agent = build_agent()

    if args.interactive:
        print("输入问题开始提问，输入 q 退出。\n")
        while True:
            q = input("问题：").strip()
            if q.lower() in {"q", "exit", "quit"}:
                break
            if q:
                ask(agent, q)
        return

    # 演示问题：覆盖精确命中、近义表达、无依据拒答三种情况
    demo_questions = [
        "年假需要提前多久申请？",
        "差旅报销有什么要求？",          # 与语料用词一致，检索命中
        "公司的办公地址在哪里？",        # 知识库无依据，应拒答
        "CloudCare 支持哪些功能？",      # 英文产品名 + 中文描述
    ]
    for q in demo_questions:
        ask(agent, q)


if __name__ == "__main__":
    main()
