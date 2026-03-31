import os
import hashlib
from utils.logger_handler import logger
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader


def get_file_md5_hex(filepath: str):
    """
    获取文件 MD5（hex 字符串）。

    用途：知识库入库去重（见 `rag/vector_store.py`）
    - 如果某个知识文件内容未变化（MD5 相同），则无需重复向量化与写入
    """

    if not os.path.exists(filepath):  # os.path.exists(filepath) 是用于检查文件是否存在
        logger.error(f"[md5计算]文件{filepath}不存在")
        return

    if not os.path.isfile(filepath):  # os.path.isfile(filepath) 是用于检查路径是否为文件
        logger.error(f"[md5计算]路径{filepath}不是文件")
        return

    md5_obj = hashlib.md5() # hashlib.md5() 是用于创建一个MD5对象

    # 4KB 分片读取：避免一次性读取大文件导致内存峰值过高
    chunk_size = 4096 # chunk_size = 4096 是用于设置分片大小, 4096是每次读取的字节数
    try:
        # 必须二进制读取：保证跨平台/跨编码的一致性
        with open(filepath, "rb") as f: # "rb" 是用于以二进制模式打开文件
            while chunk := f.read(chunk_size):  # chunk := f.read(chunk_size) 是用于读取文件内容, chunk_size是每次读取的字节数
                md5_obj.update(chunk)  # md5_obj.update(chunk) 是用于更新MD5对象

            """
            chunk = f.read(chunk_size)
            while chunk:
                
                md5_obj.update(chunk)
                chunk = f.read(chunk_size)
            """
            md5_hex = md5_obj.hexdigest() # md5_obj.hexdigest() 是用于获取MD5对象的十六进制字符串
            return md5_hex # 返回MD5对象的十六进制字符串
    except Exception as e:
        logger.error(f"计算文件{filepath}md5失败，{str(e)}")
        return None


def listdir_with_allowed_type(path: str, allowed_types: tuple[str]):        # 返回文件夹内的文件列表（允许的文件后缀）
    files = [] 

    if not os.path.isdir(path):
        logger.error(f"[listdir_with_allowed_type]{path}不是文件夹")
        return allowed_types

    # 仅返回符合后缀的文件路径（例如 txt/pdf）
    for f in os.listdir(path): # os.listdir(path) 是用于列出文件夹内的所有文件
        if f.endswith(allowed_types): # f.endswith(allowed_types) 是用于检查文件是否以允许的类型结尾
            files.append(os.path.join(path, f)) # os.path.join(path, f) 是用于将文件夹路径和文件名拼接成完整路径

    return tuple(files) # 返回文件列表


def pdf_loader(filepath: str, passwd=None) -> list[Document]: # -> list[Document] 是用于返回Document列表
    # PyPDFLoader 会按页加载并返回 Document 列表（metadata 通常包含页码等）
    return PyPDFLoader(filepath, passwd).load() # PyPDFLoader(filepath, passwd).load() 是用于加载PDF文件


def txt_loader(filepath: str) -> list[Document]:    
    # TextLoader 会将文本加载为 Document（metadata 通常包含 source）
    return TextLoader(filepath, encoding="utf-8").load()
