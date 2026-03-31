"""
MCP client bridge（纯 HTTP + JSON）

目标：
1) 在当前项目的运行环境里（可能没有安装 `mcp` SDK，Python 3.9）依然可以调用 MCP server
2) 复用你的 `mcp_server/env_report_server.py` 暴露的 tools（如：reverse_geocode / get_weather_by_city）

实现方式：
- 采用 MCP StreamableHTTP transport：POST 到 `${MCP_URL}`（默认 http://127.0.0.1:8000/mcp）
- 每个会话需要：
  - initialize（获取 mcp-session-id 响应头）
  - notifications/initialized
  - tools/call
"""

from __future__ import annotations

import json
import os
import threading
import urllib.request
from typing import Any, Dict, Optional, Tuple
from urllib.error import HTTPError, URLError

from utils.logger_handler import logger

MCP_URL = os.getenv("MCP_URL", "http://127.0.0.1:8000/mcp").strip()

# MCP protocol version（与 mcp SDK 的默认一致）
MCP_PROTOCOL_VERSION = os.getenv("MCP_PROTOCOL_VERSION", "2025-11-25").strip()

# Client info（server 侧通常只需要它存在）
MCP_CLIENT_INFO = {"name": "mcp_client_bridge", "version": "0.1.0"}

_lock = threading.RLock()
_session_id: Optional[str] = None
_initialized: bool = False
_request_id: int = 1


def _next_id() -> int:
    global _request_id
    v = _request_id
    _request_id += 1
    return v


def _post_json(body: Dict[str, Any], headers: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        MCP_URL,
        data=data,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        charset = resp.headers.get_content_charset() or "utf-8"
        text = resp.read().decode(charset, errors="replace").strip()
        if not text:
            # MCP notification 可能返回空 body（例如 202 Accepted）
            return resp.status, {}
        return resp.status, json.loads(text)


def _initialize_session() -> None:
    global _session_id, _initialized

    init_id = _next_id()
    body = {
        "jsonrpc": "2.0",
        "id": init_id,
        "method": "initialize",
        "params": {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": MCP_CLIENT_INFO,
        },
    }

    base_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    # 初始化：需要读取响应头 session
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(MCP_URL, data=data, headers=base_headers, method="POST")
    with urllib.request.urlopen(req, timeout=12) as resp:
        sid = resp.headers.get("mcp-session-id")
        _session_id = sid

        charset = resp.headers.get_content_charset() or "utf-8"
        text = resp.read().decode(charset, errors="replace")
        _ = json.loads(text)

    if not _session_id:
        raise RuntimeError("MCP initialize 成功但未拿到 mcp-session-id")

    # 初始化通知：该 notification body 不带 params
    notif_body = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    _post_json(notif_body, {**base_headers, "mcp-session-id": _session_id})
    _initialized = True


def ensure_mcp_session() -> None:
    """
    确保当前进程里有一个有效的 MCP session。
    """
    global _session_id, _initialized
    with _lock:
        if _initialized and _session_id:
            return
        _initialize_session()


def mcp_call_tool(tool_name: str, arguments: Dict[str, Any] | None = None) -> str:
    """
    调用 MCP server 的 tools/call。

    返回值：
    - 优先返回 tool response 的 content[0].text（便于 get_user_location 走 ast.literal_eval）
    - 若没有 content，则返回结构化内容的 json 字符串
    - 若调用失败，返回可读的错误字符串（上层工具可根据情况决定降级策略）
    """
    arguments = arguments or {}
    with _lock:
        try:
            ensure_mcp_session()
        except Exception as e:
            logger.error(f"[mcp_client_bridge] MCP connect/init failed: {e}")
            return f"MCP连接失败: {e}"

        call_body = {
            "jsonrpc": "2.0",
            "id": _next_id(),
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "mcp-session-id": _session_id or "",
        }

        try:
            _, data = _post_json(call_body, headers=headers)
        except (HTTPError, URLError) as e:
            # 失效时重建 session 再试一次
            logger.warning(f"[mcp_client_bridge] MCP call 网络错误，尝试重建 session: {e}")
            _reset_session()
            ensure_mcp_session()
            headers["mcp-session-id"] = _session_id or ""
            _, data = _post_json(call_body, headers=headers)

    result = data.get("result") or {}
    if result.get("isError"):
        return f"MCP工具调用失败: {result.get('content') or result}"

    content = result.get("content") or []
    if content and isinstance(content, list):
        first = content[0] or {}
        if isinstance(first, dict) and first.get("type") == "text" and "text" in first:
            return str(first.get("text", ""))

    structured = result.get("structuredContent")
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)

    return str(result)


def _reset_session() -> None:
    global _session_id, _initialized
    _session_id = None
    _initialized = False

