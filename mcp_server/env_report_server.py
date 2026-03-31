"""
MCP 环境与报告服务（env-report-mcp）

通过 Model Context Protocol (MCP) 暴露你项目里现有的几类能力：
- 环境相关工具：获取用户所在城市、获取天气、获取当前月份
- 用户相关工具：获取用户 ID
- 外部业务数据：根据 user_id + month 获取扫地机器人使用记录

当前版本直接复用本项目现有的 CSV 数据与工具逻辑，后续可以平滑替换为真实 API 或数据库。

运行方式示例（开发环境）：
    python -m mcp_server.env_report_server

默认使用 `streamable-http` 作为传输协议，监听在 http://localhost:8000/mcp
"""

import os
import random
import json
from datetime import datetime
from typing import Dict, Any
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import URLError, HTTPError

from mcp.server.fastmcp import FastMCP

from utils.config_handler import agent_conf
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


mcp = FastMCP("Env & Report MCP Server", json_response=True)


# 进程级缓存：避免对同一个 CSV 文件重复读取与解析
_external_data_cache: Dict[str, Dict[str, Dict[str, str]]] = {}


def _gaode_key() -> str:
    """
    读取高德 Web API Key。
    """
    return os.getenv("GAODE_WEB_API_KEY", "").strip()


def _gaode_get_json(path: str, params: Dict[str, str]) -> Dict[str, Any]:
    """
    调用高德 Web API，返回 JSON 字典。
    统一做超时与异常兜底，避免工具层抛出未处理异常。
    """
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

    # 高德状态：status="1" 为成功
    if str(data.get("status")) != "1":
        return {
            "ok": False,
            "error": f"高德接口返回失败: {data.get('info', 'unknown error')}",
            "raw": data,
        }

    return {"ok": True, "data": data}


def _load_external_data() -> Dict[str, Dict[str, Dict[str, str]]]:
    """
    加载外部使用记录 CSV，构建二级索引：
    external_data[user_id][month] -> {"特征": ..., "效率": ..., "耗材": ..., "对比": ...}
    """
    global _external_data_cache

    if _external_data_cache:
        return _external_data_cache

    external_data_path = get_abs_path(agent_conf["external_data_path"])

    if not os.path.exists(external_data_path):
        raise FileNotFoundError(f"外部数据文件{external_data_path}不存在")

    external_data: Dict[str, Dict[str, Dict[str, str]]] = {}

    with open(external_data_path, "r", encoding="utf-8") as f:
        # 首行为表头，从第二行开始解析
        for line in f.readlines()[1:]:
            arr = line.strip().split(",")
            if len(arr) < 6:
                continue

            user_id = arr[0].replace('"', "")
            feature = arr[1].replace('"', "")
            efficiency = arr[2].replace('"', "")
            consumables = arr[3].replace('"', "")
            comparison = arr[4].replace('"', "")
            time = arr[5].replace('"', "")

            if user_id not in external_data:
                external_data[user_id] = {}

            external_data[user_id][time] = {
                "特征": feature,
                "效率": efficiency,
                "耗材": consumables,
                "对比": comparison,
            }

    _external_data_cache = external_data
    logger.info("[env-report-mcp] 外部使用记录加载完成")
    return _external_data_cache


@mcp.tool()
def get_user_location() -> str:
    """
    获取用户所在城市名称。

    当前版本使用示例数据随机返回，后续可以替换为：
    - 前端传入的真实城市
    - 基于 IP 的地理位置解析
    """
    return random.choice(["深圳", "合肥", "杭州"])


@mcp.tool()
def get_weather(city: str) -> str:
    """
    获取指定城市的天气情况，返回自然语言总结。

    这里保持与现有 agent_tools 中逻辑一致，使用模拟数据：
    - 便于在本地快速联调链路
    - 后续可平滑替换为真实天气 API
    """
    return (
        f"城市{city}天气为晴天，气温26摄氏度，空气湿度50%，"
        f"南风1级，AQI21，最近6小时降雨概率极低"
    )


@mcp.tool()
def geocode_address(address: str, city: str = "") -> Dict[str, Any] | str:
    """
    地址转经纬度（高德地理编码）。
    参数：
    - address: 详细地址或地名
    - city: 可选，城市名用于提高解析准确率
    """
    if not address.strip():
        return "address不能为空"

    params = {"address": address.strip()}
    if city.strip():
        params["city"] = city.strip()

    resp = _gaode_get_json("/v3/geocode/geo", params)
    if not resp.get("ok"):
        return resp.get("error", "geocode_address调用失败")

    geocodes = resp["data"].get("geocodes", [])
    if not geocodes:
        return "未检索到有效地理编码结果"

    top = geocodes[0]
    location = top.get("location", "")
    lng, lat = ("", "")
    if "," in location:
        lng, lat = location.split(",", 1)

    return {
        "formatted_address": top.get("formatted_address", ""),
        "province": top.get("province", ""),
        "city": top.get("city", ""),
        "district": top.get("district", ""),
        "adcode": top.get("adcode", ""),
        "location": location,
        "lng": lng,
        "lat": lat,
    }


@mcp.tool()
def reverse_geocode(lat: str, lng: str) -> Dict[str, Any] | str:
    """
    经纬度转地址（高德逆地理编码）。
    参数：
    - lat: 纬度
    - lng: 经度
    """
    lat = str(lat).strip()
    lng = str(lng).strip()
    if not lat or not lng:
        return "lat/lng不能为空"

    resp = _gaode_get_json("/v3/geocode/regeo", {"location": f"{lng},{lat}"})
    if not resp.get("ok"):
        return resp.get("error", "reverse_geocode调用失败")

    regeocode = resp["data"].get("regeocode", {}) or {}
    comp = regeocode.get("addressComponent", {}) or {}
    return {
        "formatted_address": regeocode.get("formatted_address", ""),
        "province": comp.get("province", ""),
        "city": comp.get("city", ""),
        "district": comp.get("district", ""),
        "township": comp.get("township", ""),
        "adcode": comp.get("adcode", ""),
    }


@mcp.tool()
def get_weather_by_city(city: str, extensions: str = "base") -> Dict[str, Any] | str:
    """
    查询城市天气（高德天气 API）。
    参数：
    - city: 城市名（如 深圳）
    - extensions: base(实况) / all(预报)
    """
    city = city.strip()
    if not city:
        return "city不能为空"

    # 先做地理编码拿 adcode
    geo_resp = _gaode_get_json("/v3/geocode/geo", {"address": city, "city": city})
    if not geo_resp.get("ok"):
        return geo_resp.get("error", "地理编码失败")

    geocodes = geo_resp["data"].get("geocodes", [])
    if not geocodes:
        return "未找到该城市对应的adcode"
    adcode = geocodes[0].get("adcode", "")
    if not adcode:
        return "未找到该城市对应的adcode"

    weather_resp = _gaode_get_json(
        "/v3/weather/weatherInfo",
        {"city": adcode, "extensions": extensions if extensions in ("base", "all") else "base"},
    )
    if not weather_resp.get("ok"):
        return weather_resp.get("error", "天气查询失败")

    data = weather_resp["data"]
    if extensions == "all":
        forecasts = data.get("forecasts", [])
        if not forecasts:
            return "未检索到天气预报信息"
        forecast = forecasts[0]
        return {
            "city": forecast.get("city", city),
            "adcode": forecast.get("adcode", adcode),
            "reporttime": forecast.get("reporttime", ""),
            "casts": forecast.get("casts", []),
        }

    lives = data.get("lives", [])
    if not lives:
        return "未检索到天气实况信息"
    live = lives[0]
    return {
        "city": live.get("city", city),
        "adcode": live.get("adcode", adcode),
        "weather": live.get("weather", ""),
        "temperature": live.get("temperature", ""),
        "winddirection": live.get("winddirection", ""),
        "windpower": live.get("windpower", ""),
        "humidity": live.get("humidity", ""),
        "reporttime": live.get("reporttime", ""),
    }


@mcp.tool()
def get_current_month() -> str:
    """
    获取系统当前月份，格式为 YYYY-MM，例如 2025-06。
    """
    return datetime.now().strftime("%Y-%m")


@mcp.tool()
def get_user_id() -> str:
    """
    获取当前用户的 ID。

    当前版本与 agent_tools 中保持一致，返回示例 ID（随机）：
    - 后续可以替换为登录系统/鉴权中获取到的真实用户 ID。
    """
    sample_user_ids = [
        "1001",
        "1002",
        "1003",
        "1004",
        "1005",
        "1006",
        "1007",
        "1008",
        "1009",
        "1010",
    ]
    return random.choice(sample_user_ids)


@mcp.tool()
def get_user_usage(user_id: str, month: str) -> Dict[str, Any] | str:
    """
    获取指定用户在指定月份的扫地/扫拖机器人使用记录。

    参数：
    - user_id: 用户唯一标识，数字字符串，例如 "1001"
    - month: 月份，格式为 YYYY-MM，例如 "2025-06"

    返回：
    - 若存在记录：结构化字典 {"特征": ..., "效率": ..., "耗材": ..., "对比": ...}
    - 若不存在记录：返回空字符串 ""
    """
    data = _load_external_data()

    try:
        return data[user_id][month]
    except KeyError:
        logger.warning(
            f"[env-report-mcp] 未找到用户 {user_id} 在 {month} 的使用记录"
        )
        return ""


if __name__ == "__main__":
    # 使用 streamable-http 作为传输协议，默认监听 0.0.0.0:8000
    # MCP Inspector 或其它客户端可通过 http://localhost:8000/mcp 接入。
    mcp.run(transport="streamable-http")

