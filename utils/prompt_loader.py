from utils.config_handler import prompts_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger


def load_system_prompts(): # 加载系统提示词
    # 主系统提示词：定义 ReAct 推理范式、工具能力边界、工具调用顺序约束等
    try:
        system_prompt_path = get_abs_path(prompts_conf["main_prompt_path"]) # 获取系统提示词路径
    except KeyError as e:
        logger.error(f"[load_system_prompts]在yaml配置项中没有main_prompt_path配置项")
        raise e

    try: # 打开系统提示词文件
        return open(system_prompt_path, "r", encoding="utf-8").read() # 读取系统提示词文件
    except Exception as e:
        logger.error(f"[load_system_prompts]解析系统提示词出错，{str(e)}") # 记录错误日志
        raise e # 抛出异常


def load_rag_prompts(): # 加载RAG总结提示词
    # RAG 总结提示词：约束“仅基于参考资料总结”，用于降低幻觉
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


def load_report_prompts(): # 加载报告写作提示词
    # 报告写作提示词：用于在“报告模式”下生成 Markdown 报告与建议
    try:
        report_prompt_path = get_abs_path(prompts_conf["report_prompt_path"]) # 获取报告写作提示词路径
    except KeyError as e:
        logger.error(f"[load_report_prompts]在yaml配置项中没有report_prompt_path配置项")
        raise e


def load_memory_compress_prompt():  # 加载对话压缩提示词
    try:
        memory_compress_prompt_path = get_abs_path(
            prompts_conf["memory_compress_prompt_path"]
        )
    except KeyError as e:
        logger.error(
            "[load_memory_compress_prompt]在yaml配置项中没有memory_compress_prompt_path配置项"
        )
        raise e

    try:
        return open(memory_compress_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(
            f"[load_memory_compress_prompt]解析对话压缩提示词出错，{str(e)}"
        )
        raise e


def load_memory_extract_prompt():  # 加载长期记忆抽取提示词
    try:
        memory_extract_prompt_path = get_abs_path(
            prompts_conf["memory_extract_prompt_path"]
        )
    except KeyError as e:
        logger.error(
            "[load_memory_extract_prompt]在yaml配置项中没有memory_extract_prompt_path配置项"
        )
        raise e

    try:
        return open(memory_extract_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(
            f"[load_memory_extract_prompt]解析长期记忆抽取提示词出错，{str(e)}"
        )
        raise e


def load_rag_rerank_prompt():  # 加载RAG重排提示词
    try:
        rag_rerank_prompt_path = get_abs_path(prompts_conf["rag_rerank_prompt_path"])
    except KeyError as e:
        logger.error("[load_rag_rerank_prompt]在yaml配置项中没有rag_rerank_prompt_path配置项")
        raise e

    try:
        return open(rag_rerank_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_rag_rerank_prompt]解析RAG重排提示词出错，{str(e)}")
        raise e

    try:
        return open(report_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_report_prompts]解析报告生成提示词出错，{str(e)}")
        raise e


if __name__ == '__main__':
    print(load_report_prompts())

