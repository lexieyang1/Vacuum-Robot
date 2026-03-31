import sqlite3
import json
from datetime import datetime
from utils.path_tool import get_abs_path
from utils.logger_handler import logger

class DBHandler:
    def __init__(self, db_path="data/chat_history.db"):
        # 确保数据库文件存储在 data 目录下
        self.db_path = get_abs_path(db_path)
        self._init_db()

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        """初始化数据库表"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                # session_id 用于区分不同用户的对话
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT,
                        role TEXT,
                        content TEXT,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                conn.commit()

                # 记录长期记忆抽取进度，避免 Streamlit rerun 导致重复抽取写入
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS memory_extraction_state (
                        user_id TEXT PRIMARY KEY,
                        last_extracted_round INTEGER DEFAULT 0,
                        last_triggered_round INTEGER DEFAULT 0,
                        last_success_round INTEGER DEFAULT 0
                    )
                ''')
                conn.commit()

                # 兼容已存在旧表结构的场景：补齐新增字段
                cursor.execute("PRAGMA table_info(memory_extraction_state)")
                columns = {row[1] for row in cursor.fetchall()}
                if "last_triggered_round" not in columns:
                    cursor.execute(
                        "ALTER TABLE memory_extraction_state ADD COLUMN last_triggered_round INTEGER DEFAULT 0"
                    )
                if "last_success_round" not in columns:
                    cursor.execute(
                        "ALTER TABLE memory_extraction_state ADD COLUMN last_success_round INTEGER DEFAULT 0"
                    )
                conn.commit()
        except Exception as e:
            logger.error(f"数据库初始化失败: {str(e)}")

    def save_message(self, session_id, role, content):
        """保存单条消息到数据库"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
                    (session_id, role, content)
                )
                conn.commit()
        except Exception as e:
            logger.error(f"保存消息失败: {str(e)}")

    def get_history(self, session_id):
        """获取指定会话的历史记录"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT role, content FROM messages WHERE session_id = ? ORDER BY timestamp ASC",
                    (session_id,)
                )
                rows = cursor.fetchall()
                # 转换回 app.py 需要的字典格式
                return [{"role": row[0], "content": row[1]} for row in rows]
        except Exception as e:
            logger.error(f"读取历史失败: {str(e)}")
            return []

    def count_messages(self, session_id: str, role: str) -> int:
        """统计指定 session_id 下某 role 的消息数量。"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT COUNT(*) FROM messages WHERE session_id = ? AND role = ?",
                    (session_id, role),
                )
                row = cursor.fetchone()
                return int(row[0]) if row else 0
        except Exception as e:
            logger.error(f"[count_messages]计数失败: {str(e)}")
            return 0

    def get_last_extracted_round(self, user_id: str) -> int:
        """获取长期记忆最后抽取到的 round（以 assistant 消息数为准）。"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT last_extracted_round FROM memory_extraction_state WHERE user_id = ?",
                    (user_id,),
                )
                row = cursor.fetchone()
                return int(row[0]) if row else 0
        except Exception as e:
            logger.error(f"[get_last_extracted_round]读取失败: {str(e)}")
            return 0

    def get_last_triggered_round(self, user_id: str) -> int:
        """获取长期记忆最后触发 round（触发不代表成功写入）。"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT last_triggered_round FROM memory_extraction_state WHERE user_id = ?",
                    (user_id,),
                )
                row = cursor.fetchone()
                return int(row[0]) if row and row[0] is not None else 0
        except Exception as e:
            logger.error(f"[get_last_triggered_round]读取失败: {str(e)}")
            return 0

    def get_last_success_round(self, user_id: str) -> int:
        """获取长期记忆最后成功写入 round。"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT last_success_round FROM memory_extraction_state WHERE user_id = ?",
                    (user_id,),
                )
                row = cursor.fetchone()
                return int(row[0]) if row and row[0] is not None else 0
        except Exception as e:
            logger.error(f"[get_last_success_round]读取失败: {str(e)}")
            return 0

    def set_last_triggered_round(self, user_id: str, round_num: int) -> None:
        """更新长期记忆最后触发 round。"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    '''
                    INSERT INTO memory_extraction_state (
                        user_id, last_extracted_round, last_triggered_round, last_success_round
                    )
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(user_id) DO UPDATE SET
                        last_extracted_round = excluded.last_extracted_round,
                        last_triggered_round = excluded.last_triggered_round
                    ''',
                    (user_id, round_num, round_num, 0),
                )
                conn.commit()
        except Exception as e:
            logger.error(f"[set_last_triggered_round]更新失败: {str(e)}")

    def set_last_success_round(self, user_id: str, round_num: int) -> None:
        """更新长期记忆最后成功写入 round。"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    '''
                    INSERT INTO memory_extraction_state (
                        user_id, last_extracted_round, last_triggered_round, last_success_round
                    )
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(user_id) DO UPDATE SET
                        last_extracted_round = excluded.last_extracted_round,
                        last_success_round = excluded.last_success_round
                    ''',
                    (user_id, round_num, 0, round_num),
                )
                conn.commit()
        except Exception as e:
            logger.error(f"[set_last_success_round]更新失败: {str(e)}")

    # 兼容旧调用名：语义等同于“最后触发轮次”
    def set_last_extracted_round(self, user_id: str, round_num: int) -> None:
        self.set_last_triggered_round(user_id, round_num)