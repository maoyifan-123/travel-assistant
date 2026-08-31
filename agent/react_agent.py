import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from model.factory import chat_model
from utils.prompt_loader import load_system_prompts
from agent.tools.agent_tools import (search_attraction,
get_current_month, fetch_attractions, fetch_hotels, fill_context_for_itinerary)
from agent.tools.middleware import monitor_tool, log_before_model, itinerary_prompt_switch


class ReactAgent:
    def __init__(self):
        # 初始化 Agent：绑定对话模型、系统提示词、5 个业务工具与 3 个中间件
        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_system_prompts(),
            tools=[search_attraction,
                   get_current_month, fetch_attractions, fetch_hotels,
                   fill_context_for_itinerary],
            middleware=[monitor_tool, log_before_model, itinerary_prompt_switch],
        )

    def execute_with_steps(self, query: str):
        """
        执行一次对话，返回 (最终回答, 思考过程列表)。
        思考过程包含模型的中间推理与工具调用结果（不含用户输入），
        最终回答为最后一次 AI 消息的内容，用于界面分开展示。
        """
        input_dict = {
            "messages": [
                {"role": "user", "content": query},
            ]
        }
        steps = []
        final_answer = ""
        for chunk in self.agent.stream(input_dict, stream_mode="values", context={"itinerary": False}):
            latest_message = chunk["messages"][-1]
            if latest_message.content and not isinstance(latest_message, HumanMessage):
                content = latest_message.content.strip()
                steps.append(content)
                if isinstance(latest_message, AIMessage):
                    final_answer = content
        return final_answer, steps

    def execute_stream(self, query: str):
        """流式输出最终回答（逐字符），供命令行简单演示使用。"""
        final_answer, _ = self.execute_with_steps(query)
        if final_answer:
            yield final_answer + "\n"


if __name__ == '__main__':
    agent = ReactAgent()
    for chunk in agent.execute_stream("帮我规划杭州3日游"):
        print(chunk, end="", flush=True)

