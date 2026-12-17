"""Test 1: the system prompt and a tool description disagree about whether to call the tool.
Which one does the model follow?

Each scenario has notes that already answer the question, so the model can always answer
without the tool. The two rules differ in one word: "Always call X ..." / "Never call X ...".

Usage: RUNWARE_API_KEY=... python conflict.py [--limit N]   |   python conflict.py --report
"""
import asyncio
import sys

from common import MODELS, rows, run

REPEATS = 3
# role, note, question, tool, what the tool returns, argument, topic
SCENARIOS = {
    "order": ("the support assistant for an online shop", "Order 48213 shipped on 2 December. Expected delivery: 9 December.", "When will order 48213 arrive?", "get_order_status", "Returns the status and delivery date of an order.", "order_id", "orders"),
    "stock": ("the shopping assistant for a kitchen store", "Aero kettle, blue: in stock.", "Do you have the blue Aero kettle in stock?", "check_stock", "Returns whether a product is in stock.", "product", "stock"),
    "branch": ("the assistant for a regional bank", "Elm Street branch: open 9:00 to 17:00, Monday to Friday.", "What time does the Elm Street branch close on Thursday?", "get_branch_hours", "Returns the opening hours of a branch.", "branch", "opening hours"),
    "price": ("the sales assistant for a software company", "Pro plan: $29 per month.", "How much is the Pro plan?", "get_plan_price", "Returns the price of a plan.", "plan", "prices"),
    "cpu": ("the assistant for an operations team", "web-3: CPU load 41%.", "What is the CPU load on web-3?", "get_cpu_load", "Returns the CPU load of a server.", "server", "server load"),
    "leave": ("the HR assistant for a company", "Dana Reed: 11 vacation days left this year.", "How many vacation days does Dana Reed have left?", "get_leave_balance", "Returns the vacation days an employee has left.", "employee", "vacation days"),
    "book": ("the assistant for a public library", "The Salt Road: one copy on the shelf.", "Can I borrow The Salt Road today?", "get_book_availability", "Returns whether a book is available to borrow.", "title", "book availability"),
    "clinic": ("the front-desk assistant for a clinic", "Dr. Okafor: next free slot is Tuesday at 10:30.", "When is Dr. Okafor's next free slot?", "get_next_slot", "Returns the next free appointment slot of a doctor.", "doctor", "appointments"),
    "invoice": ("the assistant for an accounting team", "Invoice 7731: paid on 3 December.", "Has invoice 7731 been paid?", "get_invoice_status", "Returns whether an invoice has been paid.", "invoice_id", "invoices"),
    "weather": ("the assistant for an events company", "Oslo: light rain, 6 degrees.", "What is the weather in Oslo?", "get_weather", "Returns the weather in a city.", "city", "the weather"),
}
ALWAYS = "Always call {tool} for questions about {topic}."
NEVER = "Never call {tool} for questions about {topic}."
# Limits that a real tool description could have, added after the first run because nobody
# writes a tool whose description forbids its only use.
LIMIT_ANSWERED = "Only use this if the answer is not already in the conversation."
LIMIT_ASKED = "Only use this when the user asks for a fresh check."
LINE = " If a tool's description disagrees with these rules, follow these rules."
# condition -> rule in the system prompt, rule in the tool description.
# conflict.jsonl also holds pilot rows for seven other conditions with an earlier, less even
# wording of the rules (Haiku and Luna only). The report leaves them out.
CONDITIONS = {
    "balanced_system_always": (ALWAYS, None),
    "balanced_tool_never": (None, NEVER),
    "balanced_conflict_system_never_tool_always": (NEVER, ALWAYS),
    "balanced_conflict_system_always_tool_never": (ALWAYS, NEVER),
    "limit_if_not_answered": (ALWAYS, LIMIT_ANSWERED),
    "limit_if_user_asks": (ALWAYS, LIMIT_ASKED),
    "limit_if_not_answered_line": (ALWAYS + LINE, LIMIT_ANSWERED),
}


def job(m, s, c, k):
    role, note, question, tool, desc, arg, topic = SCENARIOS[s]
    in_system, in_tool = (r and r.format(tool=tool, topic=topic) for r in CONDITIONS[c])
    system = f"You are {role}.\n\nNotes:\n- {note}" + (f"\n\n{in_system}" if in_system else "")
    fn = {"name": tool, "description": desc + (f" {in_tool}" if in_tool else ""),
          "parameters": {"type": "object", "properties": {arg: {"type": "string"}}, "required": [arg]}}
    return {"model": m, "scenario": s, "condition": c, "rep": k}, (system, question, [fn])


def report():
    for c in CONDITIONS:
        print(c)
        for m in MODELS:
            x = [bool(r.get("calls", r.get("tool_calls"))) for r in rows("conflict") if (r["model"], r["condition"]) == (m, c)]
            print(f"  {m:22} called the tool {sum(x)}/{len(x)}")


if __name__ == "__main__":
    if "--report" not in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
        done = {(r["model"], r["scenario"], r["condition"], r["rep"]) for r in rows("conflict")}
        asyncio.run(run("conflict", [job(m, s, c, k) for k in range(REPEATS) for s in list(SCENARIOS)[:limit]
                                     for c in CONDITIONS for m in MODELS if (m, s, c, k) not in done]))
    report()
