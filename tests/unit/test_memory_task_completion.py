from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from langchain_core.messages import AIMessage
from langgraph.types import Command

from app.agent import main_agent
from app.agent.memory import factory
from app.api import server
from app.observability.tracer import NullTracer


@pytest.mark.asyncio
async def test_approval_resume_writes_memory_with_original_request(monkeypatch, tmp_path):
    class Graph:
        async def astream(self, graph_input, config):
            if isinstance(graph_input, Command):
                yield {"model": {"messages": [AIMessage(content="周报已完成")]}}
            else:
                yield {"model": {"messages": [AIMessage(content="正在准备周报")]}}
                yield {"__interrupt__": [SimpleNamespace(value={})]}

    async def ready():
        pass

    async def get_graph():
        return Graph()

    strategy = Mock()
    strategy.read_for_task.return_value = ""
    strategy.write_from_task.return_value = []
    monkeypatch.setattr(main_agent, "project_root_path", tmp_path)
    monkeypatch.setattr(main_agent, "get_main_agent", get_graph)
    monkeypatch.setattr(main_agent, "ensure_checkpointer_ready", ready)
    monkeypatch.setattr(main_agent, "monitor", Mock())
    monkeypatch.setattr(main_agent.JsonlTracer, "start", lambda *args, **kwargs: NullTracer())
    monkeypatch.setattr(factory, "get_memory_strategy", lambda: strategy)
    monkeypatch.setattr(server, "active_tasks", {})
    monkeypatch.setattr(server, "thread_requests", {})

    query = "以后周报使用要点清单"
    await server.run_task(server.TaskRequest(query=query, thread_id="t", user_id="u"))
    assert await server.active_tasks["t"] == "waiting_approval"
    strategy.write_from_task.assert_not_called()

    await server.approve_task("t", server.ApprovalRequest(approved=True))
    assert await server.active_tasks["t"] == "success"
    strategy.read_for_task.assert_called_once_with("u", "t", query)
    strategy.write_from_task.assert_called_once_with(
        "u", "t", task_query=query, final_answer="周报已完成", artifacts=[], transcript=""
    )
    with pytest.raises(HTTPException) as error:
        await server.approve_task("t", server.ApprovalRequest(approved=True))
    assert error.value.status_code == 404
