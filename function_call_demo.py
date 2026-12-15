# -*- coding: utf-8 -*-
"""
function_call_demo.py —— Function Calling 闭环演示

链路：声明工具（JSON Schema）→ 模型输出 tool_calls（只有意图）→ 应用校验参数并执行
      → 结果作为 tool 消息回填 → 模型基于结果给最终答案

与 mcp_server.py 的关系：
- MCP 解决「工具怎么被发现和接入」；
- Function Calling 解决「模型怎么表达要调用哪个工具」；
- 两者复用同一份 inputSchema，所以这里直接 import TOOLS。

本地没有大模型时用规则化 Planner 代替（链路完全一致，可先跑通）；
接 Ollama 后只需替换 Planner.plan()，其余代码不动。

运行：python3 function_call_demo.py
"""

from __future__ import annotations

import json

from mcp_server import TOOLS, call_tool, validate_arguments

MAX_STEPS = 3


def build_tool_specs() -> list:
    """把 MCP 的工具注册表转成 OpenAI 兼容的 tools 定义。"""
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["inputSchema"],
            },
        }
        for tool in TOOLS
    ]


class RulePlanner:
    """
    规则化 Planner：模拟"模型输出调用意图"这一步，便于无模型时验证链路。
    接真实模型时，用模型返回的 tool_calls 替换 plan() 的输出即可。
    """

    def __init__(self, bad_first_call: bool = False) -> None:
        self.bad_first_call = bad_first_call

    def plan(self, question: str, messages: list) -> dict:
        # 已经拿到工具结果 → 组织最终答案，不再调用工具
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if tool_msgs:
            last = tool_msgs[-1]["content"]
            if last.startswith("参数校验失败"):
                # 模型读到错误信息后修正参数重试，这就是"错误回填"的价值
                return {
                    "finish_reason": "tool_calls",
                    "tool_calls": [
                        {"id": "call_retry", "name": "search_knowledge",
                         "arguments": {"query": question, "top_k": 3}}
                    ],
                }
            return {"finish_reason": "stop", "content": self._compose(last)}

        name = "search_knowledge" if "哪些" in question else "answer_question"
        arguments = {"query": question} if name == "search_knowledge" else {"question": question}

        # 模拟模型第一次给错参数（越界），用于演示 isError 回填后自我修正
        if self.bad_first_call:
            self.bad_first_call = False
            return {
                "finish_reason": "tool_calls",
                "tool_calls": [
                    {"id": "call_bad", "name": "search_knowledge",
                     "arguments": {"query": question, "top_k": 99}}
                ],
            }

        return {
            "finish_reason": "tool_calls",
            "tool_calls": [{"id": "call_1", "name": name, "arguments": arguments}],
        }

    @staticmethod
    def _compose(tool_message: str) -> str:
        try:
            payload = json.loads(tool_message)
        except json.JSONDecodeError:
            return tool_message
        if "answer" in payload:
            if payload.get("refused"):
                return "未在知识库中找到相关依据。"
            cites = "、".join(c["section"] for c in payload["citations"]) or "无"
            return f"{payload['answer']}（引用：{cites}）"
        if payload.get("empty"):
            return "未在知识库中找到相关依据。"
        sections = "、".join(h["section"] for h in payload["hits"])
        return f"命中 {payload['count']} 个片段，来自：{sections}"


def run(question: str, planner: RulePlanner) -> str:
    print(f"\n{'=' * 66}\n用户：{question}\n{'=' * 66}")
    messages = [{"role": "user", "content": question}]

    for step in range(1, MAX_STEPS + 1):
        decision = planner.plan(question, messages)

        if decision["finish_reason"] == "stop":
            print(f"[第 {step} 轮] 模型返回最终答案")
            print(f"  {decision['content']}")
            return decision["content"]

        print(f"[第 {step} 轮] 模型只返回调用意图（不执行）：")
        for call in decision["tool_calls"]:
            print(f"  tool_calls → {call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})")
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": call["id"], "name": call["name"]}],
                }
            )

            tool = next(t for t in TOOLS if t["name"] == call["name"])
            try:
                arguments = validate_arguments(tool["inputSchema"], call["arguments"])
                print(f"  参数校验通过：{json.dumps(arguments, ensure_ascii=False)}")
                result = call_tool({"name": call["name"], "arguments": arguments})
                text = result["content"][0]["text"]
                print(f"  应用执行工具完成，结果长度 {len(text)} 字符")
            except Exception as exc:  # 参数错误回填给模型，让它自我修正
                text = f"参数校验失败：{exc}"
                print(f"  {text}（作为 tool 消息回填，模型可修正后重试）")

            messages.append({"role": "tool", "content": text, "tool_call_id": call["id"]})

    return "达到最大步数仍未得出结论，按规则中止（防止死循环）"


def main() -> None:
    specs = build_tool_specs()
    print("① 声明给模型的工具（由 MCP 的 inputSchema 直接转换）：")
    for spec in specs:
        fn = spec["function"]
        print(f"  - {fn['name']}：{fn['parameters'].get('required', [])}")

    run("CloudCare 支持哪些功能？", RulePlanner())
    run("差旅报销有什么要求？", RulePlanner())
    run("公司的办公地址在哪里？", RulePlanner())

    print("\n② 模型给错参数时的自愈过程：")
    run("年假需要提前多久申请？", RulePlanner(bad_first_call=True))


if __name__ == "__main__":
    main()
