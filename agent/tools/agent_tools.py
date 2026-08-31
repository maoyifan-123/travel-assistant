import os
import sys
import csv
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from langchain_core.tools import tool
from rag.rag_service import TravelRagService
from utils.config_handler import agent_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger

rag = TravelRagService()

attractions_data = {}
hotels_data = {}


def _load_attractions():
    # 从 CSV 惰性加载景点数据到内存字典（按城市分组，首次调用后缓存）
    if attractions_data:
        return
    path = get_abs_path(agent_conf["attractions_data_path"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"景点数据文件{path}不存在")
    with open(path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            city = row["城市"]
            attractions_data.setdefault(city, []).append({
                "景点": row["景点"],
                "评分": row["评分"],
                "门票(元)": row["门票(元)"],
                "建议游玩时长(小时)": row["建议游玩时长(小时)"],
                "最佳季节": row["最佳季节"],
                "特色/交通": row["特色/交通"],
            })


def _load_hotels():
    # 从 CSV 惰性加载酒店数据到内存字典（按城市分组，首次调用后缓存）
    if hotels_data:
        return
    path = get_abs_path(agent_conf["hotels_data_path"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"酒店数据文件{path}不存在")
    with open(path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            city = row["城市"]
            hotels_data.setdefault(city, []).append({
                "酒店": row["酒店"],
                "价格区间(元/晚)": row["价格区间(元/晚)"],
                "评分": row["评分"],
                "特点": row["特点"],
            })


@tool(description="从浙江旅游知识库检索景点介绍、特色美食、交通方式、最佳季节、注意事项等专业资料，入参为检索词query")
def search_attraction(query: str) -> str:
    # 攻略检索：调用 RAG 服务，从 FAISS 知识库检索并总结专业资料
    return rag.search_attraction(query)




@tool(description="获取当前月份，以纯字符串形式返回，格式为YYYY-MM")
def get_current_month() -> str:
    # 获取系统真实当前月份，用于判断出行季节
    return datetime.now().strftime("%Y-%m")


@tool(description="获取指定城市的主要景点信息（名称、评分、门票、建议游玩时长、最佳季节、特色与交通），以纯字符串形式返回，如果未检索到则返回空字符串")
def fetch_attractions(city: str) -> str:
    # 获取指定城市景点列表；城市不存在时返回空字符串
    _load_attractions()
    try:
        return str(attractions_data[city])
    except KeyError:
        logger.warning(f"[fetch_attractions]未能检索到城市：{city}的景点数据")
        return ""


@tool(description="获取指定城市的推荐酒店信息（名称、价格区间、评分、特点），以纯字符串形式返回，如果未检索到则返回空字符串")
def fetch_hotels(city: str) -> str:
    # 获取指定城市推荐酒店列表；城市不存在时返回空字符串
    _load_hotels()
    try:
        return str(hotels_data[city])
    except KeyError:
        logger.warning(f"[fetch_hotels]未能检索到城市：{city}的酒店数据")
        return ""


@tool(description="无入参，无返回值，调用后触发中间件自动为行程规划场景动态注入上下文信息，为后续提示词切换提供上下文信息")
def fill_context_for_itinerary():
    # 空工具：本身不干实事，仅作为信号触发中间件切换到行程规划场景
    return "fill_context_for_itinerary已调用"
