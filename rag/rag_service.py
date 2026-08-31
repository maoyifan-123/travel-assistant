import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag.vector_store import VectorStoreService
from utils.prompt_loader import load_rag_prompts
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document


def print_prompt(prompt):
    # 调试辅助：打印提示词内容并原样返回
    print("="*20)
    print(prompt.to_string())
    print("="*20)
    return prompt


class TravelRagService(object):
    def __init__(self):
        # 初始化：加载向量检索器、RAG 提示词模板与对话模型，并组装 LCEL 链
        self.vector_store = VectorStoreService()
        self.retriever = self.vector_store.get_retriever()
        self.prompt_text = load_rag_prompts()
        self.promot_template = PromptTemplate.from_template(self.prompt_text)
        self.model = chat_model
        self.chain = self._init_chain()

    def _init_chain(self):
        # 用 LCEL 管道串联：提示词 → 模型 → 字符串输出解析器
        chain = self.promot_template | print_prompt | self.model | StrOutputParser()
        return chain

    def retriever_docs(self, query: str) -> list[Document]:
        # 调用向量检索器，返回与 query 最相关的 top-k 文档
        return self.retriever.invoke(query)

    def search_attraction(self, query: str) -> str:
        # RAG 主流程：检索文档 → 拼装参考资料上下文 → 交给模型总结回答
        context_docs = self.retriever_docs(query)
        context = ""
        counter = 0
        for doc in context_docs:
            counter += 1
            context += f"【参考资料{counter}】：参考资料：{doc.page_content} | 参考元数据：{doc.metadata}\n "
        return self.chain.invoke(
            {
                "input": query,
                "context": context,
            }
        )


if __name__ == '__main__':
    rag = TravelRagService()
    print(rag.search_attraction("杭州西湖有哪些必去景点"))
