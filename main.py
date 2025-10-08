from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from typing import Dict, List, Union, Annotated, Sequence

from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.environ["GEMINI_API_KEY"]

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool
def add(a:int, b:int):
    """This function adds two numbers together"""

    return a + b

tools = [add]

model = ChatGoogleGenerativeAI(
    model = 'gemini-2.0-flash',
    google_api_key = api_key
).bind_tools(tools)

system_prompt = SystemMessage(content="You are an AI assistant, please answer the query asked by the user")
print(system_prompt)

def model_call(state:AgentState) -> AgentState:
     system_prompt = SystemMessage(content="You are an AI assistant, please answer the query asked by the user")
     response = model.invoke([system_prompt] + state["messages"] )
     print("===Response===")
     print(response)
     print("===Response===")
     return { "messages": [response] }

def IsTollsCalled(state:AgentState) -> str:
    message = state["messages"]
    last_message = message[-1]
    if not last_message.tool_calls:
        return 'no'
    else:
        return 'yes'
# create graph with state
graph = StateGraph(AgentState)

# Add mode-call node
graph.add_node("our_agent",model_call)

# Add a Tools node
tool_node = ToolNode(tools=tools)
graph.add_node("tools", tool_node)


graph.set_entry_point("our_agent")

graph.add_conditional_edges(
    "our_agent",
    IsTollsCalled,
    {
        "yes": "tools",
        "no": END
    }
)

graph.add_edge("tools", "our_agent")

app = graph.compile() 

def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

inputs = {"messages": [("user", "Add 3 and 4 and then add 10 to the result")]}
print_stream(app.stream(inputs, stream_mode="values"))
 