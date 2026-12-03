from langchain.tools import tool

# Stand-in for a real orders DB.
ORDERS = {
    "1001": {"status": "shipped", "item": "Wireless Mouse", "eta": "2026-12-05"},
    "1002": {"status": "processing", "item": "USB-C Hub", "eta": "2026-12-09"},
}


@tool
def lookup_order(order_id: str) -> dict | str:
    """Look up an order's status, item and ETA by order ID."""
    # The docstring above becomes the tool description the model sees.
    return ORDERS.get(order_id, f"No order found with ID {order_id}.")
