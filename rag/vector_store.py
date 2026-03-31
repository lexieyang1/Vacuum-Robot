import os

"""
向量库服务（Vector Store）。

职责：
1) 初始化 Chroma（持久化目录 + collection）
2) 提供 retriever（topK 相似度检索）
3) 负责知识库文件入库：加载 → 切分 → embedding → 写入 Chroma
4) 用 MD5 记录做增量入库去重，避免重复向量化/重复写入
"""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model.factory import embed_model
from utils.config_handler import chroma_conf
from utils.file_handler import get_file_md5_hex, listdir_with_allowed_type, pdf_loader, txt_loader
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


class VectorStoreService:
    def __init__(self):
        # Chroma 持久化向量库：
        # - persist_directory 决定向量数据落盘位置（默认 chroma_db）
        # - collection_name 类似“表名/索引名”，便于多集合管理
        # - embedding_function 决定文本如何转向量（本项目用 DashScope embedding）
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=embed_model, # 嵌入模型
            persist_directory=chroma_conf["persist_directory"], # 持久化目录
        )

        # 文本切分器：RecursiveCharacterTextSplitter
        # - chunk_size / chunk_overlap / separators 都来自 config/chroma.yml
        # - 这些参数会直接影响召回质量与上下文长度（面试常问）
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"], # 分片大小
            chunk_overlap=chroma_conf["chunk_overlap"], # 分片重叠
            separators=chroma_conf["separators"],
            length_function=len, # 长度函数
        )

    def get_retriever(self, k: int | None = None): # 获取检索器
        """
        as_retriever 会把向量库包装成检索器；k 表示取相似度 topK 文档。

        允许按需覆盖 k（用于 rerank 的候选召回阶段）。
        """
        search_kwargs = {"k": chroma_conf["k"] if k is None else k}
        return self.vector_store.as_retriever(search_kwargs=search_kwargs) # 返回检索器

    def load_document(self): # 加载知识库
        """
        从数据文件夹内读取数据文件，转为向量存入向量库
        要计算文件的MD5做去重
        :return: None
        """

        def check_md5_hex(md5_for_check: str):
            # 去重文件记录：md5_hex_store 是一个简单的文本文件（每行一个 md5）
            # 适用于 demo/小项目；生产中可换成数据库/元数据表。
            if not os.path.exists(get_abs_path(chroma_conf["md5_hex_store"])):
                # 创建文件
                open(get_abs_path(chroma_conf["md5_hex_store"]), "w", encoding="utf-8").close()
                return False            # md5 没处理过

            with open(get_abs_path(chroma_conf["md5_hex_store"]), "r", encoding="utf-8") as f:
                for line in f.readlines():
                    line = line.strip()
                    if line == md5_for_check:
                        return True     # md5 处理过

                return False            # md5 没处理过

        def save_md5_hex(md5_for_check: str):
            # 写入“已处理文件”的 md5，下一次入库可跳过
            with open(get_abs_path(chroma_conf["md5_hex_store"]), "a", encoding="utf-8") as f:
                f.write(md5_for_check + "\n")

        def get_file_documents(read_path: str):
            # 根据文件类型选择 loader，将文件内容转成 LangChain Document 列表
            if read_path.endswith("txt"):
                return txt_loader(read_path)

            if read_path.endswith("pdf"):
                return pdf_loader(read_path)

            return []

        # 获取 data_path 下允许的知识文件（txt/pdf），allow_knowledge_file_type 在 config/chroma.yml
        allowed_files_path: list[str] = listdir_with_allowed_type(
            get_abs_path(chroma_conf["data_path"]),
            tuple(chroma_conf["allow_knowledge_file_type"]),
        )

        # 如果当前向量库为空，说明需要做一次完整装载（避免 md5 记录存在但向量库丢失的情况）
        collection_empty = False
        try:
            collection_empty = self.vector_store._collection.count() == 0
        except Exception:
            # 若底层 count 不可用，保守按非空处理
            collection_empty = False

        for path in allowed_files_path:
            # 获取文件的MD5
            md5_hex = get_file_md5_hex(path)

            # 仅在“向量库非空”时使用 md5 跳过；向量库为空则强制重建入库
            if (not collection_empty) and check_md5_hex(md5_hex):
                logger.info(f"[加载知识库]{path}内容已经存在知识库内，跳过")
                continue

            try:
                # 1) 加载为 Document
                documents: list[Document] = get_file_documents(path)

                if not documents:
                    logger.warning(f"[加载知识库]{path}内没有有效文本内容，跳过")
                    continue

                # 2) 切分为更适合检索的 chunk（RAG 常见工程步骤）
                split_document: list[Document] = self.spliter.split_documents(documents)

                if not split_document:
                    logger.warning(f"[加载知识库]{path}分片后没有有效文本内容，跳过")
                    continue

                # 将内容存入向量库
                # - add_documents 内部会对每个 chunk 调 embedding，写入 Chroma
                self.vector_store.add_documents(split_document)

                # 记录这个已经处理好的文件的md5，避免下次重复加载
                save_md5_hex(md5_hex)

                logger.info(f"[加载知识库]{path} 内容加载成功")
            except Exception as e:
                # exc_info为True会记录详细的报错堆栈，如果为False仅记录报错信息本身
                logger.error(f"[加载知识库]{path}加载失败：{str(e)}", exc_info=True)
                continue


if __name__ == '__main__':
    vs = VectorStoreService() # 向量库服务

    vs.load_document() # 加载知识库

    retriever = vs.get_retriever() # 获取检索器 

    res = retriever.invoke("迷路") # 执行检索
    for r in res: # 遍历检索结果
        print(r.page_content)
        print("-"*20)


