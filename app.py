import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st
from agent.react_agent import ReactAgent

from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="智游浙江 · AI旅游行程规划助手", page_icon="🧳", layout="centered")
st.title("🧳 智游浙江 · AI 旅游行程规划助手")
st.caption("浙江 8 大城市 | 攻略问答 · 智能行程规划（在输入框直接描述你的需求即可）")


def char_stream(text: str, delay: float = 0.01):
    """逐字播放最终回答，制造打字机效果。"""
    for ch in text:
        yield ch
        time.sleep(delay)


# ---------- 会话状态 ----------
if "agent" not in st.session_state:
    st.session_state["agent"] = ReactAgent()

if "message" not in st.session_state:
    st.session_state["message"] = []

for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

# ---------- 用户输入 ----------
prompt = st.chat_input("例如：帮我规划杭州3日游；西湖有哪些必去景点；舟山适合什么季节去")
if prompt:
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role": "user", "content": prompt})

    with st.spinner("智能助手思考中..."):
        answer, steps = st.session_state["agent"].execute_with_steps(prompt)

    if answer:
        with st.chat_message("assistant"):
            st.write_stream(char_stream(answer), cursor="▍")
        st.session_state["message"].append({"role": "assistant", "content": answer})
    else:
        st.chat_message("assistant").write("抱歉，我没有生成有效回答，请换个说法再试一次。")

    # 思考过程折叠展示（含工具调用记录）
    if steps:
        with st.expander("🤖 查看思考过程（工具调用记录）"):
            st.text("\n\n".join(steps))
