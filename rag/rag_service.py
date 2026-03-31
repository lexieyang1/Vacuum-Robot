"""
RAG 总结服务（Retrieval-Augmented Generation）。

目标：当用户问题需要专业资料支撑时：
1) 先到向量库检索相关参考资料（Retrieval）
2) 把检索结果拼成 context
3) 用“RAG 专用提示词”约束模型：只基于参考资料总结回答（Generation）

注意：本项目把 RAG 能力封装成一个工具 `rag_summarize`（见 `agent/tools/agent_tools.py`），
由 ReAct Agent 决定何时调用。
"""
import json
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    EnsembleRetriever,
)
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

from rag.vector_store import VectorStoreService
from utils.config_handler import chroma_conf
from utils.prompt_loader import load_rag_prompts, load_rag_rerank_prompt
from utils.logger_handler import logger
from model.factory import chat_model


class RagSummarizeService(object):
    def __init__(self):
        # 1) 向量库 + retriever（负责 topK 检索） 负责在知识库（Chroma 向量数据库）中通过计算“语义相似度”，找出与用户提问最匹配的前 K 个文档（Document）片段。
        self.vector_store = VectorStoreService()

        # 2) RAG 专用提示词：强约束“仅基于参考资料总结”，降低幻觉风险
        self.prompt_text = load_rag_prompts()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)

        # 3) RAG 重排提示词：对候选文档做 LLM 相关性排序（提升检索质量）
        self.rerank_prompt_text = load_rag_rerank_prompt()
        self.rerank_prompt_template = PromptTemplate.from_template(self.rerank_prompt_text)
        self.rewrite_prompt_template = PromptTemplate.from_template(
            (
                "你是检索查询改写助手。请将用户问题改写为更适合知识库检索的一句话查询，"
                "保留核心意图、实体和约束，不要扩写无关信息。\n"
                "用户问题：{query}\n"
                "改写后的检索查询："
            )
        )

        # 3) 大模型与 LCEL Chain（prompt → model → 输出解析）
        self.model = chat_model
        self.chain = self._init_chain()
        self.rerank_chain = self._init_rerank_chain()
        self.rewrite_chain = self._init_rewrite_chain()
        self.final_k = int(chroma_conf.get("k", 3))
        self.candidate_k = int(
            chroma_conf.get("candidate_k", max(10, self.final_k * 6))
        )
        # 防御性处理：候选数至少不小于 final_k
        self.candidate_k = max(self.final_k, self.candidate_k)
        self.hybrid_weights = chroma_conf.get("hybrid_weights", [0.5, 0.5])
        if (
            not isinstance(self.hybrid_weights, list)
            or len(self.hybrid_weights) != 2
        ):
            self.hybrid_weights = [0.5, 0.5]
        self.cross_encoder_model_name = str(
            chroma_conf.get("cross_encoder_model_name", "BAAI/bge-reranker-base")
        )
        self.hybrid_retriever = self._init_hybrid_retriever()
        self.compression_retriever = self._init_compression_retriever()

    def _init_chain(self):
        # LCEL 写法：| 表示把上一个组件的输出作为下一个组件的输入
        # - PromptTemplate：把 {input}/{context} 填入模板
        # - model：LLM 生成
        # - StrOutputParser：把模型输出解析为纯字符串
        chain = self.prompt_template | self.model | StrOutputParser()
        return chain

    def _init_rerank_chain(self):
        # rerank 过程尽量降低随机性
        try:
            rerank_llm = self.model.bind(temperature=0)
        except Exception:
            rerank_llm = self.model
        return self.rerank_prompt_template | rerank_llm | StrOutputParser()

    def _init_rewrite_chain(self):
        try:
            rewrite_llm = self.model.bind(temperature=0)
        except Exception:
            rewrite_llm = self.model
        return self.rewrite_prompt_template | rewrite_llm | StrOutputParser()

    def _load_all_documents_from_chroma(self) -> list[Document]:
        """
        从 Chroma 当前集合读取全部文档，用于构建 BM25 稀疏检索器。
        """
        try:
            data = self.vector_store.vector_store.get(include=["documents", "metadatas"])
            docs = data.get("documents", []) or []
            metas = data.get("metadatas", []) or []
            results: list[Document] = []
            for i, page_content in enumerate(docs):
                if not page_content:
                    continue
                meta = metas[i] if i < len(metas) and metas[i] else {}
                results.append(Document(page_content=page_content, metadata=meta))
            return results
        except Exception as e:
            logger.warning(f"[RagSummarizeService] load chroma docs failed: {str(e)}")
            return []

    def _init_hybrid_retriever(self):
        """
        Hybrid Search:
        - Dense: Chroma retriever
        - Sparse: BM25Retriever
        - EnsembleRetriever 融合两者
        """
        dense_retriever = self.vector_store.get_retriever(k=self.candidate_k)
        all_docs = self._load_all_documents_from_chroma()
        if not all_docs:
            logger.warning("[RagSummarizeService] no docs in chroma, fallback to dense only")
            return dense_retriever

        try:
            bm25_retriever = BM25Retriever.from_documents(all_docs)
            bm25_retriever.k = self.candidate_k
            return EnsembleRetriever(
                retrievers=[dense_retriever, bm25_retriever],
                weights=self.hybrid_weights,
            )
        except Exception as e:
            logger.warning(f"[RagSummarizeService] BM25 init failed, fallback to dense only: {str(e)}")
            return dense_retriever

    def _init_compression_retriever(self):
        """
        Rerank:
        ContextualCompressionRetriever + CrossEncoderReranker
        如果本地 cross-encoder 依赖不足则降级为 hybrid retriever。
        """
        try:
            cross_encoder = HuggingFaceCrossEncoder(
                model_name=self.cross_encoder_model_name
            )
            compressor = CrossEncoderReranker(model=cross_encoder, top_n=self.final_k)
            return ContextualCompressionRetriever(
                base_compressor=compressor,
                base_retriever=self.hybrid_retriever,
            )
        except Exception as e:
            logger.warning(
                f"[RagSummarizeService] cross-encoder reranker unavailable, fallback to hybrid: {str(e)}"
            )
            return None

    def _safe_parse_rerank_order(self, text: str, candidates_len: int) -> list[int]:
        """
        解析 rerank JSON 输出。
        失败则返回候选的原始顺序 [0..candidates_len-1]。
        """
        try:
            data: Any = json.loads(text)
            order = data.get("order", [])
            if not isinstance(order, list):
                raise ValueError("order is not a list")
            order_ints: list[int] = []
            for x in order:
                if isinstance(x, int):
                    order_ints.append(x)
                elif isinstance(x, str):
                    s = x.strip()
                    if s.isdigit():
                        order_ints.append(int(s))
            # 去重但保序
            deduped: list[int] = []
            seen: set[int] = set()
            for idx in order_ints:
                if 0 <= idx < candidates_len and idx not in seen:
                    deduped.append(idx)
                    seen.add(idx)

            # 如果模型只返回部分排序，则用原始顺序补全剩余候选
            if len(deduped) < candidates_len:
                for i in range(candidates_len):
                    if i not in seen:
                        deduped.append(i)

            return deduped[:candidates_len]
        except Exception:
            return list(range(candidates_len))

    def retriever_docs(self, query: str) -> list[Document]:
        # Query Rewrite：先改写检索查询，减少口语表达导致的召回偏差
        rewritten_query = self.rewrite_chain.invoke({"query": query}).strip() or query

        # 首选 ContextualCompressionRetriever（cross-encoder rerank）
        if self.compression_retriever is not None:
            try:
                docs = self.compression_retriever.invoke(rewritten_query)
                if docs:
                    return docs[: self.final_k]
            except Exception as e:
                logger.warning(f"[RagSummarizeService] compression retrieval failed: {str(e)}")

        # 次选 Hybrid（Ensemble）
        try:
            docs = self.hybrid_retriever.invoke(rewritten_query)
            if docs:
                return docs[: self.candidate_k]
        except Exception as e:
            logger.warning(f"[RagSummarizeService] hybrid retrieval failed: {str(e)}")

        # 最后兜底 Dense
        return self.vector_store.get_retriever(k=self.candidate_k).invoke(rewritten_query)

    def rag_summarize(self, query: str) -> str:
        # 1) Query rewrite + Hybrid + (optional) compression rerank
        context_candidates = self.retriever_docs(query)

        if not context_candidates:
            context = ""
        else:
            # 2) 兜底 LLM rerank：
            # 当 compression retriever 不可用时，使用已有 LLM rerank 对候选再排序一次
            reranked_docs = context_candidates[: self.final_k]
            if self.compression_retriever is None and len(context_candidates) > self.final_k:
                candidates_text = ""
                for i, doc in enumerate(context_candidates):
                    snippet = doc.page_content[:600]
                    candidates_text += f"{i}. {snippet}\n"
                rerank_output = self.rerank_chain.invoke(
                    {"query": query, "candidates": candidates_text.strip()}
                )
                order = self._safe_parse_rerank_order(rerank_output, len(context_candidates))
                reranked_docs = [context_candidates[i] for i in order[: self.final_k]]

            # 3) 拼接用于最终生成的 context（带 metadata 便于模型理解来源）
            context = ""
            for counter, doc in enumerate(reranked_docs, start=1):
                context += (
                    f"【参考资料{counter}】: 参考资料：{doc.page_content} | 参考元数据：{doc.metadata}\n"
                )

        # 4) 交给 Chain：模板填充 + 模型生成 + 输出解析
        return self.chain.invoke({"input": query, "context": context})


if __name__ == '__main__':
    rag = RagSummarizeService()

    print(rag.rag_summarize("小户型适合哪些扫地机器人"))
