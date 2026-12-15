# -*- coding: utf-8 -*-
"""
agent.py —— Agent 编排层（ReAct：Reason + Act）

一个最小可理解的 Agent 循环：
  1. 理解问题：判断问题类型，决定调用哪些工具；
  2. 行动（Act）：调用检索工具（RAG 知识库）；
  3. 观察（Observe）：拿到检索结果；
  4. 生成：基于观察到的上下文回答；
  5. 校验（Reflect）：检查答案是否有依据，记录引用或标记拒答（本 demo 不重检、无回边）。

对应生产概念：
- 工具（Tool）：检索知识库、（可扩展）联网搜索、数据库查询、计算器等；
- 状态（State）：问题、检索结果、中间消息在节点间传递；
- 框架：生产环境可用 LangGraph 把这些节点串成状态图，本文件用普通函数模拟，便于理解。
"""

from __future__ import annotations
from dataclasses import dataclass, field

from ingest import Chunk
from vectorstore import VectorStore
from generator import Answer, generate, LLMAdapter


@dataclass
class AgentTrace:
    """记录每一步的思考与动作，便于学习时看清 Agent 内部流程。"""
    steps: list[str] = field(default_factory=list)

    def log(self, stage: str, detail: str) -> None:
        self.steps.append(f"[{stage}] {detail}")


class KnowledgeTool:
    """RAG 检索工具：把 VectorStore 封装成 Agent 可调用的工具。"""

    def __init__(self, store: VectorStore, top_k: int = 3):
        self.store = store
        self.top_k = top_k

    def run(self, question: str) -> list[Chunk]:
        return self.store.hybrid_search(question, top_k=self.top_k)


class RAGAgent:
    def __init__(self, store: VectorStore, llm: LLMAdapter | None = None, top_k: int = 3):
        self.tool = KnowledgeTool(store, top_k=top_k)
        self.llm = llm or LLMAdapter()
        self.trace = AgentTrace()

    def _needs_retrieval(self, question: str) -> bool:
        """简单的意图判断：这里默认所有问题都查知识库；
        生产环境由模型输出结构化决策（是否调用工具、调用哪个工具）。"""
        self.trace.log("Reason", f"判断问题「{question}」需要检索知识库")
        return True

    def run(self, question: str) -> Answer:
        self.trace = AgentTrace()

        # 1. 决策
        if not self._needs_retrieval(question):
            self.trace.log("Act", "无需工具，直接回答")
            answer = generate(question, [], self.llm)
            return answer

        # 2. 行动：调用检索工具
        self.trace.log("Act", "调用知识库检索工具（混合检索：语义 + 关键词）")
        chunks = self.tool.run(question)
        self.trace.log("Observe", f"召回 {len(chunks)} 个片段："
                       + ", ".join(c.section for c in chunks))

        # 3. 生成
        answer = generate(question, chunks, self.llm)
        self.trace.log("Generate", f"使用模型 {answer.model_used} 生成答案")

        # 4. 反思/校验：没有召回依据则拒答
        if not chunks:
            self.trace.log("Reflect", "无召回依据，按规则拒答，避免幻觉")
        else:
            self.trace.log("Reflect", f"校验通过，引用 {len(answer.sources)} 条来源")

        return answer
