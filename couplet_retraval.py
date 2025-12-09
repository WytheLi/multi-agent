"""
对对联RAG
"""
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.chat_models import ChatTongyi

from settings import settings

query = "帮我对个对联，上联是：瑞雪兆丰年"

samples = []
embedding_model = DashScopeEmbeddings(model="text-embedding-v1", dashscope_api_key=settings.BAILIAN_API_KEY)
vector_store = FAISS.load_local("couplet_faiss_index", embedding_model, allow_dangerous_deserialization=True)
results = vector_store.similarity_search_with_score(query, k=10)
for doc, score in results:
    samples.append(doc.page_content)

print(samples)

prompt_template = ChatPromptTemplate.from_messages([
    ("system", """
        你是一个专业的对联大师，你的任务是根据用户给出的上联，设计一个下联。
        回答时，可以参考下面的参考对联。
        参考对联：
            {samples}
        请用中文回答问题
    """),
    ("user", "{text}")
])

prompt = prompt_template.invoke({"text": query, "samples": samples})

llm = ChatTongyi(
    model="qwen-plus",
    api_key=settings.BAILIAN_API_KEY,
)
print(llm.invoke(prompt))
