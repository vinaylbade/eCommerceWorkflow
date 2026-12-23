"""Command-line chat. Run: python main.py"""

import uuid

from langgraph.types import Command

from agent import Session, build_agent
from store import Store


def ask_approval(action: dict) -> dict:
    print(f"\nPlease confirm: {action['name']}")
    for key, value in action["args"].items():
        print(f"  {key}: {value}")
    if input("Proceed? [y/N] ").strip().lower() in ("y", "yes"):
        return {"type": "approve"}
    return {"type": "reject", "message": "The customer declined. Do not retry unless they ask."}


def run_turn(agent, text: str, config: dict, session: Session) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config, context=session)
    while "__interrupt__" in result:  # paused, waiting for a human decision
        request = result["__interrupt__"][0].value
        decisions = [ask_approval(action) for action in request["action_requests"]]
        result = agent.invoke(Command(resume={"decisions": decisions}), config, context=session)
    reply = result["messages"][-1]
    if reply.response_metadata.get("stop_reason") == "refusal":
        return "Sorry, I can't help with that request."
    return reply.text


def main() -> None:
    agent = build_agent()
    session = Session(customer_id="CUST-1", store=Store())  # stands in for your login
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print("Store support. Type 'quit' to exit.")
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in ("quit", "exit"):
            return
        if text:
            print(f"Agent: {run_turn(agent, text, config, session)}")


if __name__ == "__main__":
    main()
