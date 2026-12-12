"""Unit tests for persistent conversation memory."""

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from adam.agents.supervisor_agent import ResearchPlan, ResearchTask
from adam.workflows.memory import open_memory
from adam.workflows.research_workflow import ResearchState


def create_test_workflow(checkpointer):
    """Create a minimal graph for testing checkpoint storage."""

    def respond(state: ResearchState) -> dict:
        return {
            "messages": [
                AIMessage(content="Research response.")
            ],
            "plan": ResearchPlan(
                tasks=[
                    ResearchTask(
                        agent="analytics",
                        question="Analyze NVIDIA.",
                    )
                ]
            ),
        }

    graph = StateGraph(ResearchState)

    graph.add_node("respond", respond)
    graph.add_edge(START, "respond")
    graph.add_edge("respond", END)

    return graph.compile(checkpointer=checkpointer)


def test_persistent_memory(tmp_path):
    database_path = tmp_path / "memory.sqlite"

    config = {
        "configurable": {
            "thread_id": "research-session-1",
        }
    }

    with open_memory(database_path) as checkpointer:
        workflow = create_test_workflow(checkpointer)

        workflow.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Analyze NVIDIA.",
                    }
                ]
            },
            config=config,
        )

    assert database_path.exists()

    with open_memory(database_path) as checkpointer:
        workflow = create_test_workflow(checkpointer)

        state = workflow.get_state(config).values

        assert len(state["messages"]) == 2
        assert state["messages"][0].content == "Analyze NVIDIA."
        assert state["messages"][1].content == "Research response."

        assert isinstance(state["plan"], ResearchPlan)
        assert state["plan"].tasks[0].agent == "analytics"


def test_delete_persistent_session(tmp_path):
    database_path = tmp_path / "memory.sqlite"

    first_config = {
        "configurable": {
            "thread_id": "session-1",
        }
    }

    second_config = {
        "configurable": {
            "thread_id": "session-2",
        }
    }

    with open_memory(database_path) as checkpointer:
        workflow = create_test_workflow(checkpointer)

        workflow.invoke(
            {
                "messages": [
                    {"role": "user", "content": "First analysis."}
                ]
            },
            config=first_config,
        )

        workflow.invoke(
            {
                "messages": [
                    {"role": "user", "content": "Second analysis."}
                ]
            },
            config=second_config,
        )

        checkpointer.delete_thread("session-1")

        assert checkpointer.get_tuple(first_config) is None
        assert checkpointer.get_tuple(second_config) is not None

    with open_memory(database_path) as checkpointer:
        assert checkpointer.get_tuple(first_config) is None
        assert list(checkpointer.list(first_config)) == []
        assert checkpointer.get_tuple(second_config) is not None