"""Runs the real agent graph with a scripted model, so no API key is needed."""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from agent import Session, build_agent
from store import Store


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def start(tool_name: str, args: dict, customer_id: str = "CUST-1"):
    """Run one turn in which the model asks for a single tool call."""
    call = {"name": tool_name, "args": args, "id": "call-1"}
    model = ScriptedModel(messages=iter([AIMessage("", tool_calls=[call]), AIMessage("done")]))
    agent = build_agent(model)
    session = Session(customer_id, Store())
    config = {"configurable": {"thread_id": "test"}}
    result = agent.invoke({"messages": [("user", "help")]}, config, context=session)
    return agent, session, config, result


def decide(agent, session, config, decision: str):
    return agent.invoke(Command(resume={"decisions": [{"type": decision}]}), config, context=session)


def tool_reply(result) -> ToolMessage:
    return [m for m in result["messages"] if isinstance(m, ToolMessage)][-1]


NEW_ADDRESS = {"line1": "500 Elm Road", "city": "Dallas", "state": "TX", "postal_code": "75201"}


@pytest.mark.parametrize(
    "tool_name, args, order_id, check",
    [
        ("cancel_order", {"reason": "changed mind"}, "ORD-1001", lambda o: o.status == "cancelled"),
        ("update_shipping_address", NEW_ADDRESS, "ORD-1001", lambda o: o.address.city == "Dallas"),
        ("request_return", {"reason": "too small"}, "ORD-1003", lambda o: o.status == "return_requested"),
    ],
)
def test_change_waits_for_approval(tool_name, args, order_id, check):
    agent, session, config, result = start(tool_name, {"order_id": order_id, **args})
    assert "__interrupt__" in result
    assert not check(session.store.orders[order_id])  # nothing changed yet

    decide(agent, session, config, "approve")
    assert check(session.store.orders[order_id])


def test_rejected_change_does_not_run():
    agent, session, config, _ = start("cancel_order", {"order_id": "ORD-1001", "reason": "x"})
    decide(agent, session, config, "reject")
    assert session.store.orders["ORD-1001"].status == "processing"


@pytest.mark.parametrize(
    "tool_name, args, expected",
    [
        ("cancel_order", {"order_id": "ORD-1002", "reason": "x"}, "only processing orders"),
        ("update_shipping_address", {"order_id": "ORD-1002", **NEW_ADDRESS}, "before shipping"),
        ("request_return", {"order_id": "ORD-1004", "reason": "x"}, "return window"),
        ("cancel_order", {"order_id": "ORD-2001", "reason": "x"}, "No order"),  # someone else's
    ],
)
def test_rules_hold_even_after_approval(tool_name, args, expected):
    agent, session, config, _ = start(tool_name, args)
    reply = tool_reply(decide(agent, session, config, "approve"))
    assert reply.status == "error"
    assert expected in reply.content


def test_lookup_runs_without_approval():
    _, _, _, result = start("get_order", {"order_id": "ORD-1002"})
    assert "__interrupt__" not in result
    assert "1Z999AA10123456784" in tool_reply(result).content
