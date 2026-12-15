# -*- coding: utf-8 -*-
"""
mcp_client_demo.py —— 模拟 MCP 客户端，验证 mcp_server.py 的接入是否正常

完整走一遍真实客户端会做的事：
    握手（initialize）→ 声明已初始化（notification）→ 列工具（tools/list）
    → 调用工具（tools/call）→ 参数校验与错误回包验证

运行：python3 mcp_client_demo.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SERVER = Path(__file__).parent / "mcp_server.py"


class MCPClient:
    """极简 MCP 客户端：拉起子进程，按行收发 JSON-RPC 消息。"""

    def __init__(self, server_path: Path) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(server_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._next_id = 0

    def _write(self, payload: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def notify(self, method: str, params: dict | None = None) -> None:
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._write(message)

    def request(self, method: str, params: dict | None = None) -> dict:
        self._next_id += 1
        message = {"jsonrpc": "2.0", "id": self._next_id, "method": method}
        if params is not None:
            message["params"] = params
        self._write(message)

        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("服务端已退出，没有返回响应")
            response = json.loads(line)
            if response.get("id") == self._next_id:
                return response

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.terminate()
        self.proc.wait(timeout=5)


def show(title: str, value: object) -> None:
    print(f"\n{title}")
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main() -> None:
    client = MCPClient(SERVER)
    try:
        # 1. 握手
        init = client.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "demo-client", "version": "0.1.0"},
            },
        )
        show("① initialize / 握手结果", init["result"]["serverInfo"])
        print("  协议版本：", init["result"]["protocolVersion"])
        print("  能力声明：", init["result"]["capabilities"])

        # 2. 通知服务端初始化完成（notification，无 id）
        client.notify("notifications/initialized")

        # 3. 列出工具
        tools = client.request("tools/list")["result"]["tools"]
        print("\n② tools/list / 已注册工具")
        for tool in tools:
            required = tool["inputSchema"].get("required", [])
            print(f"  - {tool['name']}（必填：{', '.join(required) or '无'}）")

        # 4. 正常调用：检索
        hit = client.request(
            "tools/call",
            {"name": "search_knowledge", "arguments": {"query": "差旅报销有什么要求？"}},
        )
        payload = json.loads(hit["result"]["content"][0]["text"])
        print(f"\n③ tools/call search_knowledge → 命中 {payload['count']} 条")
        for item in payload["hits"]:
            print(f"  [{item['chunk_id']}] {item['section']}：{item['text'][:40]}…")

        # 5. 无依据：应返回 empty=true，交给上层拒答
        miss = client.request(
            "tools/call",
            {"name": "search_knowledge", "arguments": {"query": "公司的办公地址在哪里？"}},
        )
        miss_payload = json.loads(miss["result"]["content"][0]["text"])
        print(f"\n④ 无依据问题 → count={miss_payload['count']}, empty={miss_payload['empty']}")

        # 6. 第二个工具：完整问答
        answer = client.request(
            "tools/call",
            {"name": "answer_question", "arguments": {"question": "CloudCare 支持哪些功能？"}},
        )
        answer_payload = json.loads(answer["result"]["content"][0]["text"])
        print("\n⑤ tools/call answer_question")
        print("  答案：", answer_payload["answer"][:60] + "…")
        print("  引用：", [c["section"] for c in answer_payload["citations"]])

        # 7. 参数校验：越界、未知字段、缺必填
        print("\n⑥ 调用验证（参数非法时应返回 isError，而不是把异常抛给协议层）")
        bad_cases = [
            {"name": "search_knowledge", "arguments": {"query": "年假", "top_k": 99}},
            {"name": "search_knowledge", "arguments": {"query": "年假", "foo": 1}},
            {"name": "search_knowledge", "arguments": {}},
        ]
        for case in bad_cases:
            resp = client.request("tools/call", case)
            print(f"  {json.dumps(case['arguments'], ensure_ascii=False)}"
                  f" → isError={resp['result']['isError']}，{resp['result']['content'][0]['text']}")

        # 8. 未知工具：应返回 JSON-RPC 错误码
        unknown = client.request(
            "tools/call", {"name": "no_such_tool", "arguments": {}}
        )
        print(f"\n⑦ 未知工具 → error {unknown['error']['code']}：{unknown['error']['message']}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
