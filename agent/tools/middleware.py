import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from typing import Callable
from langchain.agents.middleware import wrap_tool_call, before_model, AgentState, dynamic_prompt, ModelRequest
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from langgraph.runtime import Runtime
from utils.logger_handler import logger
from utils.prompt_loader import load_system_prompts, load_itinerary_prompts
from dotenv import load_dotenv

load_dotenv()


@wrap_tool_call
def monitor_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    # 包装每次工具调用：记录日志；当工具是 fill_context_for_itinerary 时置位行程场景上下文
    logger.info(f"[tool monitor]执行工具：{request.tool_call['name']}")
    logger.info(f"[tool monitor]传入参数：{request.tool_call['args']}")

    try:
        result = handler(request)
        logger.info(f"[tool monitor]工具：{request.tool_call['name']}调用成功")
        if request.tool_call['name'] == "fill_context_for_itinerary":
            request.runtime.context["itinerary"] = True
        return result
    except Exception as e:
        logger.error(f"工具{request.tool_call['name']}调用失败，原因{str(e)}")
        raise e


@before_model
def log_before_model(
    state: AgentState,
    runtime: Runtime,
):
    # 每次调用模型前记录消息条数与最后一条消息内容，便于调试
    logger.info(f"[log_before_model]即将调用模型，带有{len(state['messages'])}条消息")
    logger.debug(f"[log_before_model]{type(state['messages'][-1]).__name__} | {state['messages'][-1].content.strip()}")

    return None


@dynamic_prompt  # 每次在生成提示词之前调用此函数
def itinerary_prompt_switch(request: ModelRequest):
    # 根据运行时上下文是否已进入行程场景，动态返回行程单提示词或主提示词
    is_itinerary = request.runtime.context.get("itinerary", False)
    if is_itinerary:
        return load_itinerary_prompts()

    return load_system_prompts()
