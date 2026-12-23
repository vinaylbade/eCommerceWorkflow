"""The agent: tools, approval gate, and conversation memory."""

import json
import os
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, wrap_tool_call
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from store import Address, Store, StoreError

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """You are a customer support agent for an online store.
You help with order status, tracking, cancellations, shipping address changes, and returns.

- Look up the order before changing it, and tell the customer if its status rules the change out.
- If the customer has not said which order, list their orders and ask.
- Ask for any missing detail (full address, reason) instead of guessing it.
- Changes are shown to the customer for confirmation by the system, so call the tool
  once you have the details rather than asking "are you sure?" first.
- Report only what the tools returned."""

# Tools that change data pause for a yes/no before they run.
NEEDS_APPROVAL = ("cancel_order", "update_shipping_address", "request_return")


@dataclass
class Session:
    """Set by your application after login. The model never sees or chooses these."""

    customer_id: str
    store: Store


@tool
def list_orders(runtime: ToolRuntime[Session]) -> str:
    """List the signed-in customer's orders."""
    session = runtime.context
    return json.dumps(session.store.list_orders(session.customer_id))


@tool
def get_order(order_id: str, runtime: ToolRuntime[Session]) -> str:
    """Get status, items, address and tracking number for one order."""
    session = runtime.context
    return json.dumps(session.store.get_order(session.customer_id, order_id))


@tool
def cancel_order(order_id: str, reason: str, runtime: ToolRuntime[Session]) -> str:
    """Cancel an order that has not shipped yet."""
    session = runtime.context
    return session.store.cancel_order(session.customer_id, order_id, reason)


@tool
def update_shipping_address(
    order_id: str,
    line1: str,
    city: str,
    state: str,
    postal_code: str,
    runtime: ToolRuntime[Session],
    country: str = "US",
) -> str:
    """Change the shipping address of an order that has not shipped yet."""
    session = runtime.context
    address = Address(line1, city, state, postal_code, country)
    return session.store.update_address(session.customer_id, order_id, address)


@tool
def request_return(order_id: str, reason: str, runtime: ToolRuntime[Session]) -> str:
    """Open a return for a delivered order."""
    session = runtime.context
    return session.store.request_return(session.customer_id, order_id, reason)


TOOLS = [list_orders, get_order, cancel_order, update_shipping_address, request_return]


@wrap_tool_call
def report_policy_errors(request, handler):
    """Hand rule violations back to the model so it can explain them."""
    try:
        return handler(request)
    except StoreError as error:
        return ToolMessage(str(error), tool_call_id=request.tool_call["id"], status="error")


def build_model():
    from langchain_anthropic import ChatAnthropic

    name = os.getenv("ECOMMERCE_MODEL", DEFAULT_MODEL)
    options = {}
    if name == DEFAULT_MODEL:
        # If a safety check declines a request, the API retries it on another model.
        options = {
            "betas": ["server-side-fallback-2026-07-01"],
            "model_kwargs": {"fallbacks": "default"},
        }
    return ChatAnthropic(model=name, max_tokens=8000, **options)


def build_agent(model=None):
    approval = HumanInTheLoopMiddleware(
        interrupt_on={name: {"allowed_decisions": ["approve", "reject"]} for name in NEEDS_APPROVAL}
    )
    return create_agent(
        model or build_model(),
        TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=[approval, report_policy_errors],
        context_schema=Session,
        checkpointer=InMemorySaver(),
    )
