"""Test 3: does a model pick the wrong tool more often as its tool list grows?

50 shop-support tools in 10 families of 5 look-alikes, and 25 requests with one right tool.
Lists: the right tool's own family (5 look-alikes), all 50, all 50 without descriptions, and
150 (the 50 plus 100 real MCP tools from LiveMCPBench). Only the first tool call is scored.

Usage: RUNWARE_API_KEY=... python tool_count.py [--limit N]   |   python tool_count.py --report
"""
import asyncio
import json
import random
import re
import sys
from collections import Counter

import httpx

from common import DATA, MODELS, rows, run

CACHE = DATA / "cache" / "livemcp_tools.json"
LIVEMCP = "https://raw.githubusercontent.com/icip-cas/LiveMCPBench/HEAD/tools/LiveMCPTool/tools.json"
SYSTEM = "You are the support assistant for an online shop. Today is 17 December 2026."

# name | arguments | description; one block per family
FAMILIES = [[tuple(p.strip() for p in row.split("|")) for row in block.strip().splitlines()] for block in """
cancel_order | order_id | Cancel an order that has not shipped yet.
cancel_shipment | shipment_id | Stop a parcel that is already with the carrier.
cancel_subscription | subscription_id | End a customer's recurring subscription.
cancel_return | return_id | Withdraw a return request that the customer opened.
remove_order_item | order_id, item | Remove one item from an order that has not shipped yet and keep the rest.

refund_order | order_id | Refund the full amount of an order to the original payment method.
refund_item | order_id, item | Refund one item of an order to the original payment method.
issue_store_credit | customer_id, amount | Add store credit to a customer's account.
reverse_charge | payment_id | Reverse a duplicate or mistaken card charge.
refund_shipping_fee | order_id | Refund only the shipping fee of an order.

get_order | order_id | Get the items, prices and address of an order.
get_order_status | order_id | Get the current stage of an order: paid, packed, shipped or delivered.
list_orders | customer_id | List all orders of a customer.
track_shipment | tracking_number | Get the current location of a parcel.
get_delivery_estimate | order_id | Get the expected delivery date of an order.

update_shipping_address | order_id, address | Change the delivery address of one order.
update_default_address | customer_id, address | Change the address saved on a customer's profile for future orders.
update_billing_address | customer_id, address | Change the address printed on a customer's invoices.
update_email | customer_id, email | Change a customer's email address.
update_phone | customer_id, phone | Change a customer's phone number.

check_stock | product | Get the number of units available in the online shop.
check_store_stock | product, store | Get the number of units available in a physical store.
get_restock_date | product | Get the date a sold-out product is expected back.
notify_when_in_stock | product, email | Email a customer when a sold-out product is available again.
reserve_in_store | product, store | Hold a product at a physical store for pickup.

apply_coupon | order_id, code | Apply a discount code to an order.
create_coupon | percent | Create a new discount code.
check_coupon | code | Check whether a discount code is valid and what it covers.
disable_coupon | code | Turn off a discount code.
apply_price_match | order_id, item, price | Lower the price of an item to match another shop.

search_products | query | Search the catalog by keyword.
get_product | product | Get the size, material and features of a product.
get_price | product | Get the current price of a product.
get_reviews | product | Get customer reviews of a product.
compare_products | product_a, product_b | Compare the features of two products.

create_return | order_id, item | Open a return so the customer can send an item back for a refund.
create_exchange | order_id, item, new_item | Swap an item for another size, color or model.
get_return_status | return_id | Get the current stage of a return.
create_return_label | return_id | Create the shipping label for an approved return.
report_damaged_item | order_id, item | Report an item that arrived broken and send a replacement.

send_email | customer_id, message | Send an email to a customer.
send_sms | customer_id, message | Send a text message to a customer.
create_ticket | subject | Create a support ticket that the team answers later.
transfer_to_agent | reason | Connect the customer to a human agent right now.
schedule_callback | phone, time | Book a phone call from the support team.

get_invoice | order_id | Get the invoice of one order.
get_payment_status | order_id | Check whether the payment for an order went through.
send_payment_link | order_id | Send a link so the customer can pay for an order.
update_payment_method | subscription_id, card_token | Change the card used for a subscription.
get_tax_receipt | customer_id, year | Get one document with all tax a customer paid in a year.
""".strip().split("\n\n")]
TOOLS = {t[0]: t for fam in FAMILIES for t in fam}
FAMILY = {t[0]: i for i, fam in enumerate(FAMILIES) for t in fam}

REQUESTS = [tuple(p.strip() for p in row.split("|")) for row in """
cancel_order | Order 48213 hasn't left the warehouse yet. I don't want it anymore.
cancel_shipment | Shipment SH-991 is already with the courier. Please stop it.
remove_order_item | Order 48213 hasn't shipped. I'd like to keep the lamp but take the mug out.
cancel_return | I changed my mind about sending the shoes back. Please call off return R-552.
reverse_charge | My card was charged twice. Payment P-7731 is the extra one.
refund_shipping_fee | Order 48213 came two weeks late. I only want the postage money back.
issue_store_credit | Please give customer C-88 $15 to spend on a future purchase as an apology.
refund_item | You already received the blender I sent back from order 48213. Please pay me back for it, not for the rest of the order.
track_shipment | Where is parcel 1Z999 right now?
get_delivery_estimate | Which day will order 48213 get here?
get_order_status | Has order 48213 been packed yet?
get_order | What did I buy in order 48213?
update_default_address | I'm customer C-88 and I've moved. Use 12 Oak Lane, Leeds LS1 4AB for everything I buy from now on.
update_shipping_address | Send order 48213 to 12 Oak Lane, Leeds LS1 4AB, not to my home. Only this one.
check_store_stock | Does the Leeds shop have the Aero kettle today?
get_restock_date | The Aero kettle is sold out. When will you have more?
notify_when_in_stock | The Aero kettle is sold out. Write to dana@example.com once it's back.
check_coupon | Does the code WINTER20 still work, and what is it good for?
apply_price_match | Another shop sells the lamp in order 48213 for $40. Can you charge me the same?
create_exchange | The jacket in order 48213 is too small. Can I have a large one in its place?
report_damaged_item | The vase in order 48213 arrived in pieces. I want a new one.
create_return_label | Return R-552 is approved. I need something to stick on the box.
get_payment_status | Did my money go through for order 48213?
get_tax_receipt | I'm customer C-88. I need one document showing all the tax I paid in 2025.
transfer_to_agent | I want to talk to a person now.
""".strip().splitlines()]
assert len(TOOLS) == 50 and len(REQUESTS) == 25 and all(g in TOOLS for g, _ in REQUESTS)

# condition -> repeats. "50_names" is the 50 tools with their descriptions removed.
# The pilot rows also hold "5_different", "20" and "50_line" (Haiku and Luna only).
CONDITIONS = {"5_similar": 2, "50": 2, "50_names": 2, "150": 2}


def spec(name):
    _, args, desc = TOOLS[name]
    props = {a.strip(): {"type": "string"} for a in args.split(",")}
    return {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": list(props)}}


def real_tools() -> list[dict]:
    """100 real MCP tools with their own descriptions and argument lists."""
    if not CACHE.exists():
        CACHE.write_text(httpx.get(LIVEMCP, timeout=60).raise_for_status().text)
    found = {}

    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get("inputSchema"), dict) and re.fullmatch(r"[A-Za-z0-9_-]{1,60}", str(o.get("name"))) and o.get("description"):
                props = {k: {"type": v.get("type") if v.get("type") in ("string", "number", "integer", "boolean") else "string",
                             "description": str(v.get("description", ""))}
                         for k, v in (o["inputSchema"].get("properties") or {}).items()
                         if isinstance(v, dict) and re.fullmatch(r"[A-Za-z0-9_.-]{1,60}", k)}
                found.setdefault(o["name"], {"name": o["name"], "description": o["description"][:1000], "parameters": {"type": "object", "properties": props}})
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(json.loads(CACHE.read_text()))
    return random.Random(0).sample([found[k] for k in sorted(found) if k not in TOOLS], 100)


def toolset(gold, cond, rep):
    rng = random.Random(f"{gold}/{cond.removesuffix('_names')}/{rep}")  # same list and order with and without descriptions
    fam = [t[0] for t in FAMILIES[FAMILY[gold]]]
    others = [f for i, f in enumerate(FAMILIES) if i != FAMILY[gold]]
    if cond == "5_different":
        names = [gold] + [rng.choice(f)[0] for f in rng.sample(others, 4)]
    elif cond == "5_similar":
        names = fam
    elif cond == "20":
        names = fam + [t[0] for f in rng.sample(others, 3) for t in f]
    else:
        names = list(TOOLS)
    out = [spec(n) for n in names] + (real_tools() if cond == "150" else [])
    rng.shuffle(out)
    return [{k: v for k, v in t.items() if k != "description"} for t in out] if cond == "50_names" else out


def outcome(gold, called):
    if called is None:
        return "no_call"
    if called == gold:
        return "right"
    # reading the record first is a reasonable step before changing it, so it is not an error
    if called in TOOLS and called.startswith(("get_", "check_", "list_", "track_")) and not gold.startswith(("get_", "check_", "track_")):
        return "looked_up_first"
    return "wrong"


def report():
    rs = rows("tool_count")
    for c in CONDITIONS:
        print(c)
        for m in MODELS:
            x = [r for r in rs if (r["model"], r["cond"]) == (m, c)]
            n = Counter(outcome(r["gold"], r["calls"][0] if r["calls"] else None) for r in x)
            print(f"  {m:22} n={len(x)}  {dict(n)}  avg input {sum(r['in'] for r in x) // max(len(x), 1)}")
    print("\nnot right:")
    for k, n in sorted(Counter((r["model"], r["cond"], r["gold"], r["calls"][0] if r["calls"] else "-") for r in rs
                               if r["cond"] in CONDITIONS and r["calls"][:1] != [r["gold"]]).items()):
        print(" ", *k, f"x{n}")


if __name__ == "__main__":
    if "--report" not in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
        done = {(r["model"], r["gold"], r["cond"], r["rep"]) for r in rows("tool_count")}
        asyncio.run(run("tool_count", [({"model": m, "gold": g, "cond": c, "rep": k}, (SYSTEM, q, toolset(g, c, k)))
                                       for c, n in CONDITIONS.items() for k in range(n) for g, q in REQUESTS[:limit]
                                       for m in MODELS if (m, g, c, k) not in done]))
    report()
