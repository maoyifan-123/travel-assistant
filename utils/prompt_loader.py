from utils.config_handler import prompts_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger


def load_system_prompts():
    # 加载主系统提示词（通用问答 + 行程规划的 ReAct 思考准则）
    try:
        system_prompt_path = get_abs_path(prompts_conf["main_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_system_prompts]在yaml配置项中没有main_prompt_path配置项")
        raise e

    try:
        return open(system_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_system_prompts]解析系统提示词出错，{str(e)}")
        raise e


def load_rag_prompts():
    # 加载 RAG 总结提示词（约束模型基于参考资料回答）
    try:
        rag_prompt_path = get_abs_path(prompts_conf["rag_summarize_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_rag_prompts]在yaml配置项中没有rag_summarize_prompt_path配置项")
        raise e

    try:
        return open(rag_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_rag_prompts]解析RAG总结提示词出错，{str(e)}")
        raise e


def load_itinerary_prompts():
    # 加载行程单生成提示词（规定行程单的 Markdown 结构）
    try:
        itinerary_prompt_path = get_abs_path(prompts_conf["itinerary_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_itinerary_prompts]在yaml配置项中没有itinerary_prompt_path配置项")
        raise e

    try:
        return open(itinerary_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_itinerary_prompts]解析行程单提示词出错，{str(e)}")
        raise e
