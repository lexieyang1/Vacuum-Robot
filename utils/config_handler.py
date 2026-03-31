"""
配置加载器：集中读取项目 YAML 配置。

为什么要单独做一层 config loader？
- 把“配置读取/默认路径/编码”等细节从业务代码里抽离
- 业务侧只依赖 `rag_conf/chroma_conf/prompts_conf/agent_conf` 四个 dict
- 配合 `utils/path_tool.get_abs_path()`，避免在不同工作目录下运行时报路径错误
"""
import yaml
from utils.path_tool import get_abs_path


def load_rag_config(config_path: str=get_abs_path("config/rag.yml"), encoding: str="utf-8"):
    # RAG/模型相关配置：chat_model_name、embedding_model_name
    with open(config_path, "r", encoding=encoding) as f: 
        return yaml.load(f, Loader=yaml.FullLoader) # Loader=yaml.FullLoader 是用于解析YAML文件的加载器


def load_chroma_config(config_path: str=get_abs_path("config/chroma.yml"), encoding: str="utf-8"):
    # 向量库相关配置：persist_directory、k、chunk_size、chunk_overlap、separators 等
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def load_prompts_config(config_path: str=get_abs_path("config/prompts.yml"), encoding: str="utf-8"):
    # Prompt 路径配置：main/rag/report 三类提示词文件路径
    with open(config_path, "r", encoding=encoding) as f: 
        return yaml.load(f, Loader=yaml.FullLoader)


def load_agent_config(config_path: str=get_abs_path("config/agent.yml"), encoding: str="utf-8"):
    # Agent 工具侧配置：例如外部数据文件路径等
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


rag_conf = load_rag_config()
chroma_conf = load_chroma_config()
prompts_conf = load_prompts_config()
agent_conf = load_agent_config()


if __name__ == '__main__':
    print(rag_conf["chat_model_name"])
