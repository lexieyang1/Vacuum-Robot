"""
Streamlit Web 入口：对话 UI + 流式展示。

本文件只负责“界面与会话状态”，不做任何 LLM/RAG/Agent 逻辑：
- 智能体在 `agent/react_agent.py` 创建
- RAG/工具/提示词切换在 `agent/tools/*`、`rag/*` 中实现
"""

import time
import importlib

import streamlit as st
streamlit_geolocation = None
try:
    _geo_module = importlib.import_module("streamlit_geolocation")
    streamlit_geolocation = getattr(_geo_module, "streamlit_geolocation", None)
except Exception:
    streamlit_geolocation = None

from agent.react_agent import ReactAgent
from memory.long_term_memory_service import LongTermMemoryService
from utils.db_handler import DBHandler


st.title("智扫通机器人智能客服")
st.divider()


DB = DBHandler()
SHORT_TERM_N = 10
LONG_TERM_EVERY_ROUNDS = 5


def _get_last_n_round_messages(history_messages: list[dict[str, str]], n: int):
    """
    从历史 messages 中提取最近 n 轮“完整配对消息”（user -> assistant）。
    返回用于注入给 agent 的 messages（不包含当前轮 user）。
    """
    pairs: list[list[dict[str, str]]] = []
    i = 0
    while i + 1 < len(history_messages):
        if history_messages[i].get("role") == "user" and history_messages[i + 1].get(
            "role"
        ) == "assistant":
            pairs.append([history_messages[i], history_messages[i + 1]])
            i += 2
        else:
            i += 1

    last_pairs = pairs[-n:]
    injected: list[dict[str, str]] = []
    for user_msg, assistant_msg in last_pairs:
        injected.append(user_msg)
        injected.append(assistant_msg)
    return injected


with st.sidebar:
    st.subheader("登录（示例）")
    st.caption("后续接真实登录：只需要替换 user_id 的获取方式。")
    user_id_input = st.text_input("请输入 user_id（如 1001）", value="")
    if st.button("进入会话"):
        user_id_input = user_id_input.strip()
        if not user_id_input:
            st.warning("user_id 不能为空")
        else:
            st.session_state["user_id"] = user_id_input
            st.session_state["loaded_user_id"] = None
            st.rerun()

    st.divider()
    st.subheader("位置授权")
    st.caption("优先使用浏览器GPS定位；若失败，可手动输入经纬度。")

    if "geo" not in st.session_state:
        st.session_state["geo"] = {}

    if streamlit_geolocation is None:
        st.info("未安装 streamlit-geolocation，暂时只能手动输入经纬度。")
    else:
        location = streamlit_geolocation()
        if (
            isinstance(location, dict)
            and location.get("latitude") is not None
            and location.get("longitude") is not None
        ):
            st.session_state["geo"] = {
                "lat": str(location.get("latitude")),
                "lng": str(location.get("longitude")),
                "accuracy": location.get("accuracy"),
                "source": "browser_geolocation",
            }

    manual_lat = st.text_input("手动纬度 lat（可选）", value="")
    manual_lng = st.text_input("手动经度 lng（可选）", value="")
    if st.button("保存手动经纬度"):
        if manual_lat.strip() and manual_lng.strip():
            st.session_state["geo"] = {
                "lat": manual_lat.strip(),
                "lng": manual_lng.strip(),
                "source": "manual_input",
            }
            st.success("手动经纬度已保存")
        else:
            st.warning("请同时输入 lat 和 lng")

    geo = st.session_state.get("geo", {})
    if geo.get("lat") and geo.get("lng"):
        st.caption(
            f"当前定位: lat={geo.get('lat')}, lng={geo.get('lng')}, source={geo.get('source')}"
        )
    else:
        st.caption("未获取到定位，将无法精准识别你所在城市")


if "agent" not in st.session_state:
    st.session_state["agent"] = ReactAgent()

if "long_term_memory" not in st.session_state:
    st.session_state["long_term_memory"] = LongTermMemoryService()

user_id = st.session_state.get("user_id")
if not user_id:
    st.stop()

user_id = str(user_id)

if "message" not in st.session_state:
    st.session_state["message"] = []

# 首次/切换 user_id：从 DB 拉取最近消息用于 UI 回放
if st.session_state.get("loaded_user_id") != user_id:
    history_all = DB.get_history(user_id)
    # UI 显示最近的 20 条消息，避免过长
    st.session_state["message"] = history_all[-20:]
    st.session_state["loaded_user_id"] = user_id


# 将历史消息渲染到页面（相当于“聊天记录”）
for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])


# 用户输入框。Streamlit 会在用户提交后触发脚本 rerun。
prompt = st.chat_input()

if prompt:
    prompt = prompt.strip()
    if not prompt:
        st.stop()

    # 1) 先渲染用户输入，并保存到 UI + DB（短期历史读取依赖 DB）
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role": "user", "content": prompt})
    DB.save_message(session_id=user_id, role="user", content=prompt)

    # 2) 读取短期历史：最近 N 轮完整配对
    history_all = DB.get_history(user_id)
    injected_messages = _get_last_n_round_messages(history_all, SHORT_TERM_N)

    # 3) 读取长期记忆：基于当前 query 检索并注入 system prompt 背景参考
    memory_context = st.session_state["long_term_memory"].retrieve_memory_context(
        user_id=user_id, query=prompt, top_k=3
    )

    # 4) 用于收集 Agent 的流式输出 chunk，以便最终把“完整回答”写入 message 历史
    response_messages: list[str] = []

    with st.spinner("智能客服思考中..."):
        res_stream = st.session_state["agent"].execute_stream(
            query=prompt,
            messages=injected_messages,
            memory_context=memory_context,
            geo_context=st.session_state.get("geo", {}),
        )

        def capture(generator, cache_list: list[str]):
            """
            将“按 chunk 流式输出”改造成“逐字符流式输出”，同时缓存最终完整回答。
            """
            for chunk in generator:
                cache_list.append(chunk)
                for char in chunk:
                    time.sleep(0.01)  # 模拟打字效果
                    yield char

        st.chat_message("assistant").write_stream(
            capture(res_stream, response_messages)
        )

        final_answer = response_messages[-1].strip() if response_messages else ""

    # 5) 保存 assistant 到 DB + UI
    DB.save_message(session_id=user_id, role="assistant", content=final_answer)
    st.session_state["message"].append(
        {"role": "assistant", "content": final_answer}
    )

    # 6) 长期记忆抽取：每隔 5 轮（跨所有会话累计）
    assistant_round_count = DB.count_messages(user_id, "assistant")
    if assistant_round_count % LONG_TERM_EVERY_ROUNDS == 0:
        last_triggered = DB.get_last_triggered_round(user_id)
        if assistant_round_count > last_triggered:
            # 先记录触发轮次，避免 Streamlit rerun 导致重复触发
            DB.set_last_triggered_round(user_id, assistant_round_count)

            conversation_history = DB.get_history(user_id)  # 全量对话
            st.session_state["long_term_memory"].async_extract_and_write(
                user_id=user_id,
                conversation_history=conversation_history,
                source_round=assistant_round_count,
                db_handler=DB,
            )

    st.rerun()
