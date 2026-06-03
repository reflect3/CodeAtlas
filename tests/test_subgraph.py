from datetime import datetime
import os
from typing import TypedDict

from langchain_core.runnables.graph import MermaidDrawMethod
from langgraph.graph import END, START, StateGraph


class SubgraphState(TypedDict):
    value: int


def sub_node_1(state: SubgraphState):
    state["value"] += 1
    return state


def sub_node_2(state: SubgraphState):
    state["value"] += 1
    return state


class MainGraphState(TypedDict):
    value: int


def main_node_1(state: MainGraphState):
    state["value"] += 1
    return state


def main_node_2(state: MainGraphState):
    state["value"] += 1
    return state


def build_app():
    subgraph = StateGraph(SubgraphState)
    subgraph.add_node("sub_node_1", sub_node_1)
    subgraph.add_node("sub_node_2", sub_node_2)
    subgraph.add_edge(START, "sub_node_1")
    subgraph.add_edge("sub_node_1", "sub_node_2")
    subgraph.add_edge("sub_node_2", END)
    subgraph_runnable = subgraph.compile()

    workflow = StateGraph(MainGraphState)
    workflow.add_node("main_node_1", main_node_1)
    workflow.add_node("subgraph", subgraph_runnable)
    workflow.add_node("main_node_2", main_node_2)
    workflow.add_edge(START, "main_node_1")
    workflow.add_edge("main_node_1", "subgraph")
    workflow.add_edge("subgraph", "main_node_2")
    workflow.add_edge("main_node_2", END)

    return workflow.compile()


def render_graph_png(output_dir="./.graphs"):
    app = build_app()
    img = app.get_graph().draw_mermaid_png(draw_method=MermaidDrawMethod.API)

    os.makedirs(output_dir, exist_ok=True)
    graph_file_name = os.path.join(
        output_dir,
        f"wiki_agent_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.png",
    )
    with open(graph_file_name, "wb") as f:
        f.write(img)

    return graph_file_name


def test_subgraph_workflow_invocation():
    app = build_app()

    assert app.invoke({"value": 0}) == {"value": 4}


if __name__ == "__main__":
    render_graph_png()
    print(build_app().invoke({"value": 0}))
