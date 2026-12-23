"""In-memory order system and business rules. Swap this for your real order APIs.

Every rule is enforced here, not in the prompt, so the model cannot skip it.
"""

from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

RETURN_WINDOW_DAYS = 30


class StoreError(Exception):
    """A request the business rules do not allow."""


@dataclass
class Address:
    line1: str
    city: str
    state: str
    postal_code: str
    country: str = "US"


@dataclass
class Order:
    order_id: str
    customer_id: str
    items: list[str]
    total: float
    status: str  # processing | shipped | delivered | cancelled | return_requested
    address: Address
    tracking_number: str | None = None
    delivered_on: date | None = None
    notes: list[str] = field(default_factory=list)


class Store:
    def __init__(self) -> None:
        home = Address("12 Oak Street", "Austin", "TX", "78701")
        today = date.today()
        orders = [
            Order("ORD-1001", "CUST-1", ["Wireless headphones"], 89.99, "processing", home),
            Order("ORD-1002", "CUST-1", ["Coffee grinder"], 45.50, "shipped", home, "1Z999AA10123456784"),
            Order("ORD-1003", "CUST-1", ["Running shoes"], 120.00, "delivered", home,
                  "1Z999AA10987654321", today - timedelta(days=10)),
            Order("ORD-1004", "CUST-1", ["Desk lamp"], 34.00, "delivered", home,
                  "1Z999AA10555555555", today - timedelta(days=45)),
            Order("ORD-2001", "CUST-2", ["Backpack"], 60.00, "processing",
                  Address("9 Pine Avenue", "Denver", "CO", "80202")),
        ]
        self.orders = {order.order_id: order for order in orders}

    def _owned(self, customer_id: str, order_id: str) -> Order:
        order = self.orders.get(order_id.strip().upper())
        # Same message for "missing" and "not yours", so order IDs cannot be probed.
        if order is None or order.customer_id != customer_id:
            raise StoreError(f"No order {order_id} found on this account.")
        return order

    def list_orders(self, customer_id: str) -> list[dict]:
        return [
            {"order_id": o.order_id, "items": o.items, "status": o.status, "total": o.total}
            for o in self.orders.values()
            if o.customer_id == customer_id
        ]

    def get_order(self, customer_id: str, order_id: str) -> dict:
        details = asdict(self._owned(customer_id, order_id))
        if details["delivered_on"]:
            details["delivered_on"] = details["delivered_on"].isoformat()
        return details

    def cancel_order(self, customer_id: str, order_id: str, reason: str) -> str:
        order = self._owned(customer_id, order_id)
        if order.status != "processing":
            raise StoreError(f"{order.order_id} is {order.status}; only processing orders can be cancelled.")
        order.status = "cancelled"
        order.notes.append(f"Cancelled: {reason}")
        return f"{order.order_id} cancelled. A refund of ${order.total:.2f} has been started."

    def update_address(self, customer_id: str, order_id: str, address: Address) -> str:
        order = self._owned(customer_id, order_id)
        if order.status != "processing":
            raise StoreError(f"{order.order_id} is {order.status}; the address can only change before shipping.")
        if not all(value.strip() for value in asdict(address).values()):
            raise StoreError("The address is incomplete.")
        order.address = address
        return f"Shipping address for {order.order_id} updated."

    def request_return(self, customer_id: str, order_id: str, reason: str) -> str:
        order = self._owned(customer_id, order_id)
        if order.status != "delivered":
            raise StoreError(f"{order.order_id} is {order.status}; only delivered orders can be returned.")
        if (date.today() - order.delivered_on).days > RETURN_WINDOW_DAYS:
            raise StoreError(f"{order.order_id} is past the {RETURN_WINDOW_DAYS}-day return window.")
        order.status = "return_requested"
        order.notes.append(f"Return requested: {reason}")
        return f"Return opened for {order.order_id}. A prepaid label will be emailed."
