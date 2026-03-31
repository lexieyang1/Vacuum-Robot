"""
Agent Middleware：对“工具调用/模型调用/提示词构建”做横切增强。

中间件通常承担两类职责：
1) 可观测性（Observability）：日志、监控、链路追踪、错误处理
2) 策略控制（Policy/Strategy）：动态提示词、路由、限流、审计

本项目中间件实现了：
- 工具调用监控：记录工具名、入参、成功/失败
- 模型调用前日志：打印当前消息数与最后一条消息
- 动态 Prompt Routing：根据 runtime.context 的标记，切换“客服提示词/报告提示词”
"""

from typing import Callable

from langchain.agents import AgentState
from langchain.agents.middleware import ModelRequest, before_model, dynamic_prompt, wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage 
from langgraph.runtime import Runtime 
from langgraph.types import Command

from utils.logger_handler import logger
from utils.prompt_loader import load_report_prompts, load_system_prompts


@wrap_tool_call
def monitor_tool(
        # 请求的数据封装
        request: ToolCallRequest,
        # 执行的函数本身
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:             # 工具执行的监控
    # 统一记录工具调用情况：这对调试“模型为什么走了某条工具链路”非常关键
    logger.info(f"[tool monitor]执行工具：{request.tool_call['name']}")
    logger.info(f"[tool monitor]传入参数：{request.tool_call['args']}")

    try:
        result = handler(request)
        logger.info(f"[tool monitor]工具{request.tool_call['name']}调用成功")

        if request.tool_call['name'] == "fill_context_for_report":
            # 报告模式开关：
            # - fill_context_for_report 工具被调用，说明模型已经识别为“报告生成”意图
            # - 在 runtime.context 打标，供 dynamic_prompt 中间件切换系统提示词
            request.runtime.context["report"] = True

        return result
    except Exception as e:
        logger.error(f"工具{request.tool_call['name']}调用失败，原因：{str(e)}")
        raise e


@before_model
def log_before_model(
        state: AgentState,          # 整个Agent智能体中的状态记录
        runtime: Runtime,           # 记录了整个执行过程中的上下文信息
):         # 在模型执行前输出日志
    # 每次调用模型前输出关键信息：
    # - messages 数量：帮助判断“是否发生了多轮工具调用/多次思考”
    # - 最后一条消息：快速定位 prompt/工具返回是否符合预期
    logger.info(f"[log_before_model]即将调用模型，带有{len(state['messages'])}条消息。")

    logger.debug(f"[log_before_model]{type(state['messages'][-1]).__name__} | {state['messages'][-1].content.strip()}")

    return None


@dynamic_prompt                 # 每一次在生成提示词之前，调用此函数
def report_prompt_switch(request: ModelRequest):     # 动态切换提示词
    # Prompt Routing（提示词路由）：
    # - 默认使用主系统提示词（客服/工具调用范式）
    # - 当 runtime.context["report"]=True 时，切换到报告写作提示词
    # 这种方式比在业务代码里 if/else 拼 prompt 更可维护（策略集中、横切关注点统一管理）。
    is_report = request.runtime.context.get("report", False)
    memory_context = request.runtime.context.get("memory_context", "")
    geo_context = request.runtime.context.get("geo_context", {}) or {}

    if is_report:               # 是报告生成场景，返回报告生成提示词内容
        base_prompt = load_report_prompts()
    else:
        base_prompt = load_system_prompts()

    final_prompt = base_prompt
    if geo_context.get("lat") and geo_context.get("lng"):
        final_prompt += (
            "\n\n【当前用户实时GPS信息（优先使用）】\n"
            f"lat={geo_context.get('lat')}\n"
            f"lng={geo_context.get('lng')}\n"
            f"accuracy={geo_context.get('accuracy', '')}\n"
            "说明：这是用户本次会话的实时定位信息，若需要判断用户位置，优先基于该GPS信息。"
            "\n【实时GPS信息结束】"
        )

    if memory_context:
        final_prompt += (
            "\n\n【长期记忆参考（仅供参考，不改变你的工具链强约束）】\n"
            + memory_context
            + "\n\n【长期记忆参考结束】"
        )

    return final_prompt
