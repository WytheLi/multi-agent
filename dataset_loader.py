"""
把数据集保存到向量数据库
"""
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS

from settings import settings

embedding_model = DashScopeEmbeddings(model="text-embedding-v1", dashscope_api_key=settings.DASHSCOPE_API_KEY)


lines = []
with open("resources/couplet_dataset.csv", "r", encoding="utf-8") as file:
    for line in file:
        print(line)
        lines.append(line.strip())

vector_store = FAISS.from_texts(lines, embedding_model)
vector_store.save_local("couplet_faiss_index")
