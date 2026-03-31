"""
Agent 可调用工具集（Tools）。

在 ReAct 模式中，大模型并不直接“访问知识库/数据库/API”，而是：
- 先在提示词约束下决定是否要调用工具（Action）
- 工具负责提供确定性数据（Observation）
- 模型再基于工具结果生成最终回答

本文件主要演示三类工具：
1) RAG 检索总结：`rag_summarize`
2) 环境/用户信息：`get_weather` / `get_user_location` / `get_user_id` / `get_current_month`
3) 外部业务数据：`fetch_external_data`（从 CSV 模拟外部系统记录）
"""

import os
import random
import json
import ast
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import URLError, HTTPError

from langchain_core.tools import tool

from rag.rag_service import RagSummarizeService
from utils.config_handler import agent_conf
from utils.logger_handler import logger
from utils.mcp_client_bridge import mcp_call_tool
from utils.path_tool import get_abs_path

rag = RagSummarizeService()

user_ids = ["1001", "1002", "1003", "1004", "1005", "1006", "1007", "1008", "1009", "1010",]
month_arr = ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06",
             "2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12", ]

external_data = {}
runtime_geo_context: dict[str, str] = {}


def set_runtime_geo_context(geo_context: dict | None = None) -> None:
    """
    在每次请求开始前由上游注入本轮会话的实时GPS信息，
    供 get_user_location 在模型未传参时兜底使用。
    """
    global runtime_geo_context
    geo = geo_context or {}
    runtime_geo_context = {
        "lat": str(geo.get("lat", "")).strip(),
        "lng": str(geo.get("lng", "")).strip(),
        "accuracy": str(geo.get("accuracy", "")).strip(),
        "source": str(geo.get("source", "")).strip(),
    }


def _gaode_key() -> str:
    return os.getenv("GAODE_WEB_API_KEY", "").strip()


def _gaode_get_json(path: str, params: dict[str, str]) -> dict:
    key = _gaode_key()
    if not key:
        return {"ok": False, "error": "高德API Key未配置，请设置环境变量 GAODE_WEB_API_KEY"}

    query = dict(params)
    query["key"] = key
    url = f"https://restapi.amap.com{path}?{urlencode(query)}"

    try:
        with urlopen(url, timeout=8) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
            data = json.loads(body)
    except HTTPError as e:
        return {"ok": False, "error": f"高德接口HTTP错误: {e.code}"}
    except URLError:
        return {"ok": False, "error": "高德接口网络错误或超时"}
    except Exception as e:
        return {"ok": False, "error": f"高德接口调用失败: {str(e)}"}

    if str(data.get("status")) != "1":
        return {
            "ok": False,
            "error": f"高德接口返回失败: {data.get('info', 'unknown error')}",
        }

    return {"ok": True, "data": data}


def _reverse_geocode_data(lat: str, lng: str) -> str:
    """
    内部函数：经纬度转地址（高德逆地理编码）。

    走 MCP server：由 `mcp_server/env_report_server.py` 去请求高德接口。
    """
    lat = str(lat).strip()
    lng = str(lng).strip()
    if not lat or not lng:
        return "lat/lng不能为空"

    # 注意：MCP server 里 reverse_geocode 的输入是 lat/lng
    return mcp_call_tool("reverse_geocode", {"lat": lat, "lng": lng})


@tool(description="从向量存储中检索参考资料")
def rag_summarize(query: str) -> str:
    # RAG 工具：将 query 交给 RagSummarizeService
    # - 内部会检索向量库 topK 文档
    # - 拼成 context
    # - 使用 RAG 专用 prompt 约束模型“只基于资料总结”
    return rag.rag_summarize(query)


@tool(description="获取指定城市的天气，以消息字符串的形式返回")
def get_weather(city: str) -> str:
    # 该工具用于演示“模型需要外部环境信息时如何调用工具”
    # 这里用固定字符串模拟真实天气 API 返回，便于本地跑通链路。
    return f"城市{city}天气为晴天，气温26摄氏度，空气湿度50%，南风1级，AQI21，最近6小时降雨概率极低"


@tool(description="地址转经纬度（高德地理编码）")
def geocode_address(address: str, city: str = "") -> str:
    if not address.strip():
        return "address不能为空"

    # MCP server：geocode_address(address, city="")
    args = {"address": address.strip(), "city": city.strip() if city else ""}
    return mcp_call_tool("geocode_address", args)


@tool(description="经纬度转地址（高德逆地理编码）")
def reverse_geocode(lat: str, lng: str) -> str:
    return _reverse_geocode_data(lat=lat, lng=lng)


@tool(description="查询城市天气（高德天气 API）")
def get_weather_by_city(city: str, extensions: str = "base") -> str:
    city = city.strip()
    if not city:
        return "city不能为空"

    mode = extensions if extensions in ("base", "all") else "base"
    # MCP server：get_weather_by_city(city, extensions="base")
    return mcp_call_tool("get_weather_by_city", {"city": city, "extensions": mode})


@tool(description="获取用户所在城市名称。若提供lat/lng则使用高德逆地理编码返回真实城市；否则返回空字符串（要求授权浏览器定位或手动输入经纬度）。")
def get_user_location(lat: str = "", lng: str = "") -> str:
    lat = str(lat).strip()
    lng = str(lng).strip()

    # 模型未传 lat/lng 时，自动读取本轮实时GPS上下文兜底。
    if (not lat or not lng) and runtime_geo_context:
        lat = lat or runtime_geo_context.get("lat", "")
        lng = lng or runtime_geo_context.get("lng", "")

    if lat and lng:
        reverse_result = _reverse_geocode_data(lat=lat, lng=lng)
        if isinstance(reverse_result, str):
            try:
                parsed = ast.literal_eval(reverse_result)
                if isinstance(parsed, dict):
                    city = parsed.get("city", "")
                    # Amap 可能返回 city=[] 的空列表
                    if isinstance(city, list):
                        city = city[0] if city else ""
                    if not city:
                        # 兜底：用省份名（例如“北京市”），比区县更适合用于天气查询
                        city = parsed.get("province", "") or parsed.get("district", "")
                    return city or ""
            except Exception:
                # MCP 失败或返回非字典内容时，返回空字符串让模型走兜底
                logger.warning(f"[get_user_location] 逆地理解析失败：{reverse_result}")
                return ""

        # 非字符串的极端情况
        return ""

    # 无GPS时：不要猜城市，返回空字符串给模型触发“请求授权/手动输入”分支。
    return ""


@tool(description="获取用户的ID，以纯字符串形式返回")
def get_user_id() -> str:
    # 示例：随机返回 user_id，用于演示“个性化报告”的用户定位。
    return random.choice(user_ids)


@tool(description="获取当前月份，以纯字符串形式返回")
def get_current_month() -> str:
    # 示例：随机返回 month，用于演示“报告按月查询”。
    return random.choice(month_arr)


def generate_external_data():
    """
    {
        "user_id": {
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            ...
        },
        "user_id": {
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            ...
        },
        "user_id": {
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            ...
        },
        ...
    }
    :return:
    """
    # external_data 作为“进程级缓存”：
    # - 首次调用从 CSV 读取并构建索引
    # - 后续调用直接从内存读取，避免重复 IO
    if not external_data: # 如果external_data为空
        external_data_path = get_abs_path(agent_conf["external_data_path"]) # 获取外部数据路径

        if not os.path.exists(external_data_path): # 如果外部数据文件不存在
            raise FileNotFoundError(f"外部数据文件{external_data_path}不存在")

        with open(external_data_path, "r", encoding="utf-8") as f: # 打开外部数据文件
            # CSV 首行是表头，跳过；其余每行是一个 (user_id, month) 记录
            for line in f.readlines()[1:]: # 读取文件内容
                arr: list[str] = line.strip().split(",") # 分割行

                user_id: str = arr[0].replace('"', "")
                feature: str = arr[1].replace('"', "") # 特征
                efficiency: str = arr[2].replace('"', "") # 效率
                consumables: str = arr[3].replace('"', "") # 耗材
                comparison: str = arr[4].replace('"', "") # 对比
                time: str = arr[5].replace('"', "") # 时间

                if user_id not in external_data:
                    external_data[user_id] = {} # 构建二级索引：external_data[user_id][month] -> 结构化记录

                # 构建二级索引：external_data[user_id][month] -> 结构化记录
                external_data[user_id][time] = {
                    "特征": feature,
                    "效率": efficiency,
                    "耗材": consumables,
                    "对比": comparison,
                }


@tool(description="从外部系统中获取指定用户在指定月份的使用记录，以纯字符串形式返回， 如果未检索到返回空字符串")
def fetch_external_data(user_id: str, month: str) -> str:
    # 注意：此工具的真实意义是“从外部系统取业务数据”，这里用 CSV 模拟。
    # 在 prompt 里会把它放进“报告生成固定链路”，让模型先准备好 user_id/month 再调用它。
    generate_external_data()

    try:
        return external_data[user_id][month]
    except KeyError:
        logger.warning(f"[fetch_external_data]未能检索到用户：{user_id}在{month}的使用记录数据")
        return ""


@tool(description="无入参，无返回值，调用后触发中间件自动为报告生成的场景动态注入上下文信息，为后续提示词切换提供上下文信息")
def fill_context_for_report():
    # 该工具本身不负责业务逻辑，它是“信号触发器”：
    # - 被调用后，middleware.monitor_tool 会把 runtime.context["report"] = True
    # - dynamic_prompt 中间件据此切换到报告写作 Prompt（report_prompt.txt）
    return "fill_context_for_report已调用"
