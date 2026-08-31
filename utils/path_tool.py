"""
为整个工程提供一个绝对路径
"""
import os

def get_project_root() -> str:
    """
    获取工程所在的根目录
    """
    current_file = os.path.abspath(__file__)
    current_dir = os.path.dirname(current_file)
    project_root = os.path.dirname(current_dir)
    return project_root

def get_abs_path(relative_path: str) -> str:
    # 将相对路径拼接为工程根目录下的绝对路径
    project_root = get_project_root()
    return os.path.join(project_root, relative_path)
