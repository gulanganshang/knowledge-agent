# -*- coding: utf-8 -*-
"""
mcp_server.py —— 把知识库问答封装成 MCP Server（stdio 传输）

对应岗位要求：MCP 工具的接入与调试 —— 工具注册、参数定义、调用验证。

为什么手写协议：MCP 本质是 JSON-RPC 2.0 + stdio（每行一条消息），标准库就能实现，
这样能把"工具注册 → 参数定义 → 调用验证"三步看得清清楚楚。生产环境换成官方
SDK（mcp / fastmcp）时，工具实现与 inputSchema 都不需要改。

三条协议约束（最容易踩坑的地方）：
1. stdout 只能输出协议消息，日志一律写 stderr，否则客户端解析直接失败；
2. 每条消息是一行 JSON，写完必须 flush；
3. 收到 notification（没有 id）不需要、也不允许回包。

启动方式：一般由 MCP 客户端拉起，不需要手动运行；
自测：python3 mcp_client_demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ingest import build_chunks
from vectorstore import VectorStore
from agent import RAGAgent

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "rag-knowledge-mcp", "version": "0.1.0"}
DATA_FILE = Path(__file__).parent / "data" / "knowledge.md"

# ---------- 工具注册表 ----------
# name + description + inputSchema 就是 MCP 对客户端暴露的全部信息，
# 客户端会把这份 schema 转成模型的 function 定义去生成调用参数。
TOOLS: list[dict] = [
    {
        "name": "search_knowledge",
        "description": (
            "在企业内部知识库中检索相关片段。适用于制度、流程、产品等事实性问题；"
            "返回片段正文与来源小节，可用于回答时引用溯源。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "检索语句，建议保留完整语义，不要只抽取关键词",
                },
                "top_k": {
                    "type": "integer",
                    "description": "返回片段数量，默认 3",
                    "minimum": 1,
                    "maximum": 10,
                    "default": 3,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "answer_question",
        "description": (
            "对知识库做一次完整 RAG 问答：检索 + 生成 + 引用校验。"
            "问题简短、需要直接结论与引用来源时使用；知识库无依据时会返回拒答结果。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "用户的完整问题",
                }
            },
            "required": ["question"],
            "additionalProperties": False,
        },
    },
]

_TOOL_MAP = {t["name"]: t for t in TOOLS}


class ToolArgumentError(Exception):
    """工具入参不符合 inputSchema。"""


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


# ---------- 参数校验 ----------
def validate_arguments(schema: dict, arguments: dict) -> dict:
    """按 inputSchema 做最小校验：必填、类型、数值范围、未知字段、默认值填充。"""
    if not isinstance(arguments, dict):
        raise ToolArgumentError("arguments 必须是对象")

    props = schema.get("properties", {})
    missing = [name for name in schema.get("required", []) if name not in arguments]
    if missing:
        raise ToolArgumentError("缺少必填参数：" + ", ".join(missing))

    if schema.get("additionalProperties") is False:
        unknown = [name for name in arguments if name not in props]
        if unknown:
            raise ToolArgumentError("不支持的参数：" + ", ".join(unknown))

    cleaned = {}
    for name, spec in props.items():
        if name not in arguments:
            if "default" in spec:
                cleaned[name] = spec["default"]
            continue

        value = arguments[name]
        expected = spec.get("type")
        if expected == "string" and not isinstance(value, str):
            raise ToolArgumentError(f"参数 {name} 应为字符串")
        if expected == "integer" and (not isinstance(value, int) or isinstance(value, bool)):
            raise ToolArgumentError(f"参数 {name} 应为整数")
        if expected == "integer":
            if "minimum" in spec and value < spec["minimum"]:
                raise ToolArgumentError(f"参数 {name} 不能小于 {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]:
                raise ToolArgumentError(f"参数 {name} 不能大于 {spec['maximum']}")
        cleaned[name] = value

    return cleaned


# ---------- 工具实现 ----------
class KnowledgeService:
    """工具的真实实现。索引懒加载：首次调用工具时才建库，冷启动更快。"""

    def __init__(self) -> None:
        self.store: VectorStore | None = None
        self.agent: RAGAgent | None = None

    def _ensure_ready(self) -> None:
        if self.store is None:
            chunks = build_chunks(DATA_FILE)
            self.store = VectorStore()
            self.store.add(chunks)
            self.agent = RAGAgent(self.store)
            print(f"[mcp] 知识库已加载：{len(chunks)} 个片段", file=sys.stderr)

    def search_knowledge(self, query: str, top_k: int = 3) -> dict:
        self._ensure_ready()
        assert self.store is not None
        chunks = self.store.hybrid_search(query, top_k=top_k)
        return {
            "query": query,
            "count": len(chunks),
            "hits": [
                {
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "section": c.section,
                    "text": c.text,
                }
                for c in chunks
            ],
            "empty": not chunks,
        }

    def answer_question(self, question: str) -> dict:
        self._ensure_ready()
        assert self.agent is not None
        answer = self.agent.run(question)
        return {
            "question": question,
            "answer": answer.text,
            "refused": not answer.sources,
            "model_used": answer.model_used,
            "citations": [
                {"index": i, "source": c.source, "section": c.section}
                for i, c in enumerate(answer.sources, start=1)
            ],
            "trace": self.agent.trace.steps,
        }


SERVICE = KnowledgeService()
HANDLERS = {
    "search_knowledge": SERVICE.search_knowledge,
    "answer_question": SERVICE.answer_question,
}


def call_tool(params: dict) -> dict:
    name = params.get("name")
    if name not in _TOOL_MAP:
        raise RpcError(-32602, f"未知工具：{name}")

    try:
        arguments = validate_arguments(_TOOL_MAP[name]["inputSchema"], params.get("arguments") or {})
        payload = HANDLERS[name](**arguments)
    except ToolArgumentError as exc:
        # 参数错误按协议返回 isError，让客户端/模型自行修正参数后重试
        return {
            "content": [{"type": "text", "text": f"参数校验失败：{exc}"}],
            "isError": True,
        }
    except Exception as exc:  # 工具内部异常同样走 isError，不污染协议层
        return {
            "content": [{"type": "text", "text": f"工具执行异常：{exc}"}],
            "isError": True,
        }

    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        "isError": False,
    }


def handle_request(method: str, params: dict) -> dict:
    if method == "initialize":
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
        }
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        return call_tool(params)
    if method == "ping":
        return {}
    raise RpcError(-32601, f"不支持的方法：{method}")


# ---------- JSON-RPC over stdio ----------
def send(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue

        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            send({"jsonrpc": "2.0", "id": None,
                  "error": {"code": -32700, "message": "Parse error：消息不是合法 JSON"}})
            continue

        request_id = message.get("id")
        method = message.get("method")

        # notification：没有 id，按协议不能回包
        if request_id is None:
            continue

        try:
            result = handle_request(method, message.get("params") or {})
            send({"jsonrpc": "2.0", "id": request_id, "result": result})
        except RpcError as exc:
            send({"jsonrpc": "2.0", "id": request_id,
                  "error": {"code": exc.code, "message": exc.message}})
        except Exception as exc:
            send({"jsonrpc": "2.0", "id": request_id,
                  "error": {"code": -32603, "message": f"内部错误：{exc}"}})


if __name__ == "__main__":
    main()
