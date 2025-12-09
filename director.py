import asyncio
import uuid
from operator import add
from typing import TypedDict, Annotated

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph import constants
from langgraph.graph import StateGraph
from langchain.agents import create_agent

from settings import settings

llm = ChatTongyi(
    model="qwen-plus",
    api_key=settings.BAILIAN_API_KEY,
)

nodes = ["supervisor", "travel", "joke", "couplet", "other"]


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add]
    type: str


def other_node(state: State):
    writer = get_stream_writer()
    writer({"node": "other_node"})

    return {"messages": [HumanMessage(content="我暂时无法回答这个问题。")], "type": "other"}


def supervisor_node(state: State):
    writer = get_stream_writer()
    writer({"node": "supervisor_node"})

    prompt = """
        你是一个专业的客服助手，负责对用户的问题进行分类，并将任务分给其他Agent执行。
        如果用户的问题是和旅游路线规划相关的，那就返回 travel；
        如果用户的问题是希望讲一个笑话，那就返回 joke；
        如果用户的问题是希望对一个对联，那就返回 couplet；
        如果是其他的问题，返回 other。
    """
    prompts = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": state["messages"][0]},
    ]

    # 根据用户的问题进行分类，分类结果保存到state中
    if "type" in state:
        return {"type": constants.END}
    else:
        response = llm.invoke(prompts)
        result = response.content
        if result in nodes:
            return {"type": result}
        else:
            raise ValueError(f"Invalid type: {result}")


def travel_node(state: State):
    writer = get_stream_writer()
    writer({"node": "travel_node"})

    prompts = [
        {"role": "system", "content": "你是一个专业的旅行规划助手，根据用户的提问，生成一个旅游路线规划。请用中文回答，字数不超过200字。"},
        {"role": "user", "content": state["messages"][0]},
    ]

    # 高德地图mcp信息
    client = MultiServerMCPClient(
        {
            # "amap-amap-sse": {
            #     "url": f"https://mcp.amap.com/sse?key={settings.AMAP_MAPS_API_KEY}",
            #     "transport": "streamable_http"
            # },
            "amap-maps": {
                "command": "npx",
                "args": ["-y", "@amap/amap-maps-mcp-server"],
                "env": {"AMAP_MAPS_API_KEY": settings.AMAP_MAPS_API_KEY},
                "transport": "stdio"
            },
        }
    )
    tools = asyncio.run(client.get_tools())
    agent = create_agent(llm, tools)
    response = asyncio.run(agent.ainvoke({"messages": prompts}))

    return {"messages": [AIMessage(content=response["messages"][-1].content)], "type": "travel"}


def joke_node(state: State):
    writer = get_stream_writer()
    writer({"node": "joke_node"})

    prompt = """
        你是一个专业的笑话生成器，请生成一个笑话，字数限制200字。
    """

    prompts = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": state["messages"][0]},
    ]
    response = llm.invoke(prompts)

    return {"messages": [AIMessage(content=response.content)], "type": "joke"}


def couplet_node(state: State):
    writer = get_stream_writer()
    writer({"node": "couplet_node"})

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
    query = state["messages"][0]

    embedding_model = DashScopeEmbeddings(model="text-embedding-v1", dashscope_api_key=settings.BAILIAN_API_KEY)
    vector_store = FAISS.load_local("couplet_faiss_index", embedding_model, allow_dangerous_deserialization=True)
    results = vector_store.similarity_search_with_score(query, k=10)

    samples = []
    for doc, score in results:
        samples.append(doc.page_content)

    prompt = prompt_template.invoke({"text": query, "samples": samples})

    response = llm.invoke(prompt)
    return {"messages": [AIMessage(content=response.content)], "type": "couplet"}


def routing(state: State):
    if state["type"] == "supervisor":
        return "supervisor_node"
    elif state["type"] == "travel":
        return "travel_node"
    elif state["type"] == "joke":
        return "joke_node"
    elif state["type"] == "couplet":
        return "couplet_node"
    elif state["type"] == constants.END:
        return constants.END
    else:
        return "other_node"


builder = StateGraph(State)
# 添加节点
builder.add_node("supervisor_node", supervisor_node)
builder.add_node("travel_node", travel_node)
builder.add_node("joke_node", joke_node)
builder.add_node("couplet_node", couplet_node)
builder.add_node("other_node", other_node)

# 添加Edge
builder.add_edge(constants.START, "supervisor_node")
builder.add_conditional_edges(
    "supervisor_node",
    routing,
    ["travel_node", "joke_node", "couplet_node", "other_node", constants.END],
)
builder.add_edge("travel_node", "supervisor_node")
builder.add_edge("joke_node", "supervisor_node")
builder.add_edge("couplet_node", "supervisor_node")
builder.add_edge("other_node", "supervisor_node")

# 构建Graph
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    config = {
        "configurable": {
            "thread_id": uuid.uuid4().hex,
        }
    }
    # for chunk in graph.stream({"messages": ["请讲一个笑话"]}, config, stream_mode="custom"):
    #     print(chunk)

    # 获取结果
    res = graph.invoke({"messages": ["帮我对个对联，上联是：瑞雪兆丰年"]}, config, stream_mode="values")
    print(res["messages"][-1].content)
