# eCommerce support agent (LangChain + LangGraph)

## Flow

```mermaid
flowchart LR
    U[Customer message] --> M[Claude picks a tool]
    M -->|lookup| T[Run tool]
    M -->|change| H{Customer confirms?}
    H -->|yes| T
    H -->|no| M
    T --> R[Store rules] --> M
    M -->|no more tools| A[Reply]
```

| Workflow | Tool | Confirmation | Rule |
|---|---|---|---|
| List / track orders | `list_orders`, `get_order` | No | Own orders only |
| Cancel order | `cancel_order` | Yes | Not yet shipped |
| Update shipping address | `update_shipping_address` | Yes | Not yet shipped |
| Return and refund | `request_return` | Yes | Delivered within 30 days |

## Run (PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1          # or: py -m venv .venv, then pip install -r requirements.txt
ant auth login                        # or: $env:ANTHROPIC_API_KEY = "..."
python main.py
```

Tests need no credentials: `python -m pytest -q`

Set `ECOMMERCE_MODEL` to use a model other than `claude-opus-5-5`.

## Try these

- `Cancel order ORD-1001, I ordered it by mistake`
- `Change the address on ORD-1001 to 500 Elm Road, Dallas TX 75201`
- `Where is my coffee grinder?`
- `I want to return the running shoes, they're too small`
- `Cancel ORD-1002` (already shipped, so it is refused)

## Adding a workflow

1. Add the business rule to `store.py`.
2. Add a `@tool` in `agent.py` and put it in `TOOLS`.
3. If it changes data, add its name to `NEEDS_APPROVAL`.

## Before real use

`store.py` holds sample data in memory, and `main.py` hard-codes the customer `CUST-1`.
Replace them with your order API and login. Use a persistent checkpointer instead of
`InMemorySaver` so paused approvals survive a restart.
