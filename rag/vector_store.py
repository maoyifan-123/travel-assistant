import os
import sys
import pickle

import faiss
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_community.vectorstores import FAISS
from utils.config_handler import faiss_conf
from model.factory import embed_model
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.path_tool import get_abs_path
from utils.file_handler import pdf_loader, txt_loader, listdir_with_allowed_type, get_file_md5_hex
from utils.logger_handler import logger
from langchain_core.documents import Document

class VectorStoreService:
    def __init__(self):
        # 初始化：配置索引路径；若本地已有索引则加载，否则置空；并初始化文本分片器
        self.index_path = get_abs_path(faiss_conf["index_path"])
        self.index_name = faiss_conf["index_name"]
        if os.path.exists(os.path.join(self.index_path, f"{self.index_name}.faiss")):
            self.vector_store = self._load()
        else:
            self.vector_store = None
        self.spiter = RecursiveCharacterTextSplitter(
            chunk_size=faiss_conf["chunk_size"],
            chunk_overlap=faiss_conf["chunk_overlap"],
            separators=faiss_conf["separators"],
            length_function=len,
        )
    def _load(self):
        # 从磁盘加载 FAISS 索引与 pickle 元数据，重建向量库对象
        index_file = os.path.join(self.index_path, f"{self.index_name}.faiss")
        meta_file = os.path.join(self.index_path, f"{self.index_name}.pkl")
        index = faiss.deserialize_index(np.frombuffer(open(index_file, "rb").read(), dtype=np.uint8))
        with open(meta_file, "rb") as f:
            docstore, index_to_docstore_id = pickle.load(f)
        return FAISS(
            embedding_function=embed_model,
            index=index,
            docstore=docstore,
            index_to_docstore_id=index_to_docstore_id,
        )

    def _save(self):
        # 将 FAISS 索引与文档元数据序列化保存到磁盘
        os.makedirs(self.index_path, exist_ok=True)
        index_file = os.path.join(self.index_path, f"{self.index_name}.faiss")
        meta_file = os.path.join(self.index_path, f"{self.index_name}.pkl")
        with open(index_file, "wb") as f:
            f.write(faiss.serialize_index(self.vector_store.index).tobytes())
        with open(meta_file, "wb") as f:
            pickle.dump((self.vector_store.docstore, self.vector_store.index_to_docstore_id), f)

    def get_retriever(self):
        # 返回向量检索器（top-k 由配置决定）
        if self.vector_store is None:
            raise RuntimeError("知识库为空，请先调用 load_document() 加载文档")
        return self.vector_store.as_retriever(search_kwargs={"k":faiss_conf["k"]})
    def load_document(self):
        # 增量入库：遍历知识库文件，用 MD5 去重，只对新增/修改文档分片并建索引
        def check_md5_hex(md5_for_check: str):
            # 检查文件 MD5 是否已入库
            if not os.path.exists(get_abs_path(faiss_conf["md5_hex_store"])):
                open(get_abs_path(faiss_conf["md5_hex_store"]), "w", encoding="utf-8").close()
                return False

            with open(get_abs_path(faiss_conf["md5_hex_store"]), "r", encoding="utf-8") as f:
                for line in f.readlines():
                    line = line.strip()
                    if line == md5_for_check:
                        return True
                return False
        def save_md5_hex(md5_for_check: str):
            # 将已入库文件的 MD5 追加写入记录文件
            with open(get_abs_path(faiss_conf["md5_hex_store"]), "a", encoding="utf-8") as f:
                f.write(md5_for_check + "\n")

        def get_file_documents(read_path: str):
            # 根据文件后缀选择对应的加载器（txt 或 pdf）
            if read_path.endswith("txt"):
                return txt_loader(read_path)
            if read_path.endswith("pdf"):
                return pdf_loader(read_path)
            return[]

        allowed_files_path: list[str] = listdir_with_allowed_type(
            get_abs_path(faiss_conf["data_path"]),
            tuple(faiss_conf["allow_knowledge_file_type"])
            )

        for path in allowed_files_path:
            md5_hex = get_file_md5_hex(path)
            if check_md5_hex(md5_hex):
                logger.info(f"[加载知识库]{path}内容已经存在知识库内，跳过")
                continue
            try:
                documents: list[Document] = get_file_documents(path)

                if not documents:
                    logger.warning(f"[加载知识库]{path}内没有有效文本内容，跳过")
                    continue
                split_document: list[Document] = self.spiter.split_documents(documents)
                if not split_document:
                    logger.warning(f"[加载知识库]{path}分片后没有有效文本内容，跳过")
                    continue
                if self.vector_store is None:
                    self.vector_store = FAISS.from_documents(split_document, embed_model)
                else:
                    self.vector_store.add_documents(split_document)
                self._save()
                save_md5_hex(md5_hex)
                logger.info(f"[加载知识库]{path}内容加载成功")
            except Exception as e:
                logger.error(f"[加载知识库]{path}加载失败：{str(e)}", exc_info=True)
                continue

if __name__ == '__main__':
    vs = VectorStoreService()

    vs.load_document()

    retriever = vs.get_retriever()

    res = retriever.invoke("迷路")
    for r in res:
        print(r.page_content)
        print("-"*20)
