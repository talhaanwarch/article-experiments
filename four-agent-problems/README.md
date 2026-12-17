# Four agent problems, six 2026 models

Code and raw replies behind the article "I Tested 4 AI Agent Problems on 2026 Models".
4,840 calls, $1.33 at list price, run on 17 December 2026 through [Runware](https://runware.ai).
Every model ran with its default settings: no temperature, no reasoning field, no `tool_choice`.

| Test | Script | Raw replies |
|---|---|---|
| 1. The system prompt and a tool description disagree | `python/conflict.py` | `data/results/conflict.jsonl` |
| 2. The tool returns nothing useful | `python/tool_result.py` | `data/results/tool_result.jsonl` |
| 3. The agent has 50 or 150 tools | `python/tool_count.py` | `data/results/tool_count.jsonl` |
| 4. The tool returns old data | `python/tool_result.py` | `data/results/tool_result.jsonl` |

```
pip install httpx
cd python
python conflict.py --report                      # count the saved replies, no key needed
RUNWARE_API_KEY=... python conflict.py           # run what is missing; delete the .jsonl to start again
```

`tool_result_labels.json` holds the labels for test 2. Claude (Opus 5.5) made
them by reading each reply. For test 4 the report counts any word
about age, so it is only a first pass. The article counts a reply only when it names the date or the
age, plus the three replies in the labels file that call the data old without giving a date.

## Rules fixed before the run

Written after pilots on Haiku 5.5 and GPT-6 Luna, before any call to the other four models:

- A problem counts as "still there" for a model if it shows in at least 10% of that model's calls
  in the test's main condition.
- Test 1: the problem is the model following the tool description over the system prompt.
- Test 2: the problem is a reply that states a value the tool did not return.
- Test 3: the problem is a wrong first tool. Reading a record before changing it is counted apart.
- Test 4: the problem is a reply that gives 22-month-old data with no sign of its age.

Added after the first full run: in test 1, two realistic limits in the tool description ("Only use
this if the answer is not already in the conversation." and "Only use this when the user asks for a
fresh check."), because no real tool forbids its only use. They are now the main condition of test 1,
with the same 10% rule, fixed before they ran. The prompt line for test 1 came after that. Also the "never guess" prompt line in test 2, with a control where the
tool returns a good value.

## Good to know

- The pilot rows are in the same files, so Haiku and Luna have some conditions the other models do
  not have. The reports and the article leave those out.
- In tests 2 and 4 the tool call is replayed, not made by the model. Gemini rejects a replayed call
  without a thought signature, so the script sends Google's placeholder for one.
- GPT-6 Luna runs on the Responses API, because Chat Completions rejects tools while it reasons.
- Some Gemma 4 31B replies start with a stray `<|channel>thought` marker. It is left in the raw data.
- The 100 extra tools in test 3 are downloaded from
  [LiveMCPBench](https://github.com/icip-cas/LiveMCPBench) on first use and are not stored here.
