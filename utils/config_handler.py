import yaml
from utils.path_tool import get_abs_path

def load_rag_config(config_path: str=get_abs_path("config/rag.yml"), encoding:str="utf-8"):
    # 加载模型相关配置（模型名）
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

def load_faiss_config(config_path: str=get_abs_path("config/faiss.yml"), encoding:str="utf-8"):
    # 加载 FAISS 索引与分片相关配置
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

def load_prompts_config(config_path: str=get_abs_path("config/prompts.yml"), encoding:str="utf-8"):
    # 加载提示词文件路径配置
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

def load_agent_config(config_path: str=get_abs_path("config/agent.yml"), encoding:str="utf-8"):
    # 加载 Agent 相关配置（景点/酒店数据路径）
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

rag_conf = load_rag_config()
faiss_conf = load_faiss_config()
prompts_conf = load_prompts_config()
agent_conf = load_agent_config()
