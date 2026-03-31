import hashlib
import json
import threading
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from model.factory import chat_model, embed_model
from utils.logger_handler import logger
from utils.path_tool import get_abs_path
from utils.prompt_loader import (
    load_memory_compress_prompt,
    load_memory_extract_prompt,
)


class LongTermMemoryService:
    """
    长期记忆：将用户对话抽取为 pref/device/fault 三类事实，
    写入 Chroma；检索时按用户 user_id 过滤并注入到 system prompt。
    """

    def __init__(
        self,
        user_memory_collection: str = "user_memory",
        user_memory_persist_dir: str = "chroma_user_memory",
        top_k: int = 3,
    ):
        self.top_k = top_k
        self.user_memory_collection = user_memory_collection
        self.user_memory_persist_dir = get_abs_path(user_memory_persist_dir)

        self.vector_store = Chroma(
            collection_name=self.user_memory_collection,
            embedding_function=embed_model,
            persist_directory=self.user_memory_persist_dir,
        )

        self.compress_prompt_text = load_memory_compress_prompt()
        self.compress_prompt_template = PromptTemplate.from_template(
            self.compress_prompt_text
        )

        self.extract_prompt_text = load_memory_extract_prompt()
        self.extract_prompt_template = PromptTemplate.from_template(
            self.extract_prompt_text
        )

        # 压缩与抽取都尽量降低随机性，提升稳定性
        try:
            llm = chat_model.bind(temperature=0)
        except Exception:
            llm = chat_model

        self.compress_chain = (
            self.compress_prompt_template | llm | StrOutputParser()
        )
        self.extract_chain = self.extract_prompt_template | llm | StrOutputParser()

    def _conversation_to_text(self, conversation_messages: list[dict[str, str]]) -> str:
        # 仅用于给 LLM 看的证据汇总；尽量保持原始表述片段
        parts: list[str] = []
        for msg in conversation_messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            parts.append(f"[{role}] {content}")
        return "\n".join(parts)

    def compress_conversation(self, conversation_messages: list[dict[str, str]]) -> str:
        conversation_text = self._conversation_to_text(conversation_messages)
        return self.compress_chain.invoke({"conversation": conversation_text})

    def _safe_parse_facts(self, text: str) -> list[dict[str, Any]]:
        try:
            data = json.loads(text)
            facts = data.get("facts", [])
            if not isinstance(facts, list):
                return []
            cleaned: list[dict[str, Any]] = []
            for f in facts:
                if not isinstance(f, dict):
                    continue
                # 只保留必要字段
                cleaned.append(
                    {
                        "fact_type": f.get("fact_type"),
                        "fact_text": f.get("fact_text"),
                        "confidence": f.get("confidence"),
                    }
                )
            return cleaned
        except Exception:
            return []

    def extract_facts_from_evidence(self, evidence_summary: str) -> list[dict[str, Any]]:
        raw = self.extract_chain.invoke({"evidence_summary": evidence_summary})
        facts = self._safe_parse_facts(raw)
        return facts

    def _fact_key(self, user_id: str, fact_type: str, fact_text: str) -> str:
        h = hashlib.sha256()
        h.update(f"{user_id}|{fact_type}|{fact_text}".encode("utf-8"))
        return h.hexdigest()

    def write_facts(self, user_id: str, facts: list[dict[str, Any]], source_round: int) -> None:
        # 阈值过滤（写入侧）
        filtered: list[dict[str, Any]] = []
        for f in facts:
            fact_type = f.get("fact_type")
            fact_text = f.get("fact_text")
            confidence = f.get("confidence")

            if not fact_type or not fact_text:
                continue
            if fact_type not in ("pref", "device", "fault"):
                continue

            try:
                conf = float(confidence)
            except Exception:
                continue

            if fact_type == "pref" and conf < 0.6:
                continue
            if fact_type in ("device", "fault") and conf < 0.8:
                continue

            filtered.append(
                {
                    "fact_type": fact_type,
                    "fact_text": fact_text,
                    "confidence": conf,
                }
            )

        if not filtered:
            return

        documents: list[Document] = []
        ids: list[str] = []
        for f in filtered:
            fact_type = f["fact_type"]
            fact_text = f["fact_text"]
            conf = f["confidence"]

            fact_id = self._fact_key(user_id, fact_type, fact_text)
            ids.append(fact_id)
            documents.append(
                Document(
                    page_content=fact_text,
                    metadata={
                        "user_id": user_id,
                        "fact_type": fact_type,
                        "confidence": str(conf),
                        "source_round": str(source_round),
                    },
                )
            )

        # Chroma 使用 ids 做 upsert（同 id 覆盖）
        self.vector_store.add_documents(documents=documents, ids=ids)
        logger.info(f"[LongTermMemoryService] write_facts done: {len(filtered)}")

    def retrieve_memory_context(
        self, user_id: str, query: str, top_k: int | None = None
    ) -> str:
        k = top_k if top_k is not None else self.top_k
        try:
            results = self.vector_store.similarity_search_with_score(
                query, k=k, filter={"user_id": user_id}
            )
        except Exception as e:
            logger.error(f"[LongTermMemoryService] retrieve failed: {str(e)}")
            return ""

        if not results:
            return ""

        # similarity_search_with_score 的 score 是距离：数值越低越相似
        # 但我们不依赖 score 绝对值，只保留顺序即可
        pref_texts: list[str] = []
        device_texts: list[str] = []
        fault_texts: list[str] = []

        for doc, _score in results:
            meta = doc.metadata or {}
            fact_type = meta.get("fact_type", "")
            fact_text = doc.page_content

            if fact_type == "pref":
                pref_texts.append(fact_text)
            elif fact_type == "device":
                device_texts.append(fact_text)
            elif fact_type == "fault":
                fault_texts.append(fact_text)

        # 只注入 fact_type + fact_text（按你的 A 选择）
        lines: list[str] = []
        if pref_texts:
            lines.append("偏好：")
            lines.extend([f"- {t}" for t in pref_texts[:k]])
        if device_texts:
            lines.append("设备型号/配置：")
            lines.extend([f"- {t}" for t in device_texts[:k]])
        if fault_texts:
            lines.append("高频故障事实：")
            lines.extend([f"- {t}" for t in fault_texts[:k]])

        return "\n".join(lines)

    def async_extract_and_write(
        self,
        user_id: str,
        conversation_history: list[dict[str, str]],
        source_round: int,
        db_handler: Any,
    ) -> None:
        """
        异步执行：全量对话压缩 -> 抽取 facts -> 写入长期记忆向量库
        """

        def _job():
            try:
                evidence = self.compress_conversation(conversation_history)
                facts = self.extract_facts_from_evidence(evidence)
                self.write_facts(user_id=user_id, facts=facts, source_round=source_round)
                # 写入成功后，记录成功轮次（与触发轮次分离）
                if db_handler is not None:
                    db_handler.set_last_success_round(user_id, source_round)
            except Exception as e:
                logger.error(f"[LongTermMemoryService] async job failed: {str(e)}")

        t = threading.Thread(target=_job, daemon=True)
        t.start()

