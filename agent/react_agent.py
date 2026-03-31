"""
ReAct Agent 封装：把“模型 + 系统提示词 + 工具 + 中间件”组合成可调用对象。

该项目的核心思想是：
- UI 端只负责输入/输出（见 `app.py`）
- Agent 端负责“决策”（是否调用工具、调用什么工具、如何组织最终回答）
- 工具端提供确定性能力（RAG 检索、外部数据查询等）
- 中间件端提供可观测性与策略切换（日志、动态 prompt routing）
"""

from langchain.agents import create_agent

from agent.tools.agent_tools import (
    fetch_external_data,
    fill_context_for_report,
    geocode_address,
    get_current_month,
    get_user_id,
    get_user_location,
    get_weather,
    get_weather_by_city,
    rag_summarize,
    reverse_geocode,
    set_runtime_geo_context,
)
from agent.tools.middleware import log_before_model, monitor_tool, report_prompt_switch
from model.factory import chat_model
from utils.prompt_loader import load_system_prompts


class ReactAgent:
    def __init__(self):
        # create_agent 会构建一个可“工具调用 + 多轮推理”的 Agent（内部通常基于图执行/状态机）
        # - model：底层大模型（本项目为 DashScope/通义 Qwen）
        # - system_prompt：主提示词，定义 ReAct 推理范式与工具使用规则
        # - tools：可被模型调用的函数集合（用 @tool 注册）
        # - middleware：对工具调用/模型调用进行增强（监控、动态 prompt 等）
        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_system_prompts(),
            tools=[rag_summarize, get_weather, get_user_location, get_user_id,
                   get_current_month, fetch_external_data, fill_context_for_report,
                   geocode_address, reverse_geocode, get_weather_by_city],
            middleware=[monitor_tool, log_before_model, report_prompt_switch],
        )

    def execute_stream(
        self,
        query: str,
        messages: list[dict] | None = None,
        memory_context: str = "",
        geo_context: dict | None = None,
    ):
        # Agent 输入格式：messages 列表（与 Chat API 的“角色消息”一致）
        # messages 用于注入短期历史；memory_context 用于注入长期记忆参考。
        history_messages = messages or []
        input_dict = {"messages": history_messages + [{"role": "user", "content": query}]}

        # context 会进入 runtime.context，贯穿本次请求生命周期：
        # - 这里初始化 report=False
        # - 若模型走“报告生成链路”，会调用 fill_context_for_report 工具
        # - middleware 会在工具调用后把 runtime.context["report"]=True
        # - dynamic_prompt 中间件据此切换到 report prompt
        # 同步实时GPS到工具层兜底上下文，防止模型遗漏 lat/lng 参数。
        set_runtime_geo_context(geo_context)

        for chunk in self.agent.stream(
            input_dict,
            stream_mode="values",
            context={
                "report": False,
                "memory_context": memory_context,
                "geo_context": geo_context or {},
            },
        ):
            latest_message = chunk["messages"][-1] # 最新消息
            if latest_message.content: # 如果最新消息有内容
                # stream_mode="values" 下，chunk["messages"] 会不断增长。
                # 这里直接把“最新 assistant 内容”向上游 yield，供 UI 流式渲染。
                yield latest_message.content.strip() + "\n" # 返回最新消息的内容


if __name__ == '__main__':
    agent = ReactAgent() # 创建智能体

    for chunk in agent.execute_stream("给我生成我的使用报告"): # 执行流式输出
        print(chunk, end="", flush=True)
