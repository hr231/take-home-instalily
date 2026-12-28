# Loom Link : https://www.loom.com/share/525e1236cce0466e8385cd23a168123d

## Tool routing strategy
With 50k tokens it's tempting to enable prompt cache and dump everything into context, but then "list my slack channel" loads all tools which is an utter waste and adds prefill TTFT. Tool calling APIs also choke at 128 tools (185 for some).

**Hybrid Approach**
- **Schema compaction:** Single line typed signature preserving required args, defaults, and allowed values.
- **Preloading:** Identifies 52 lookups requiring no existing resource ID, executed alongside tool discovery in step 1.
- **BM25:** In memory lexical search (`k1 = 1.2`, `b = 0.75`), increased weighting for tool names and services.
- **Adaptive discovery:** Each query retrieves top 8 matches, up to 8 unseen, and up to 12 entry lookups from the 52 tools list, deduplicated.
- **Prompt caching:** Two stable functions, `find_tools` and `call_tool` (`strict=False`), user specific text at the end.
- **Service tips:** Six dynamically selected tips covering limitations in my mock service test runs.

**Scaling and trade-offs:**
- `LONGEST_START = 12000` chars: beyond this, starter tools are omitted and harness relies on `overview()` and on demand search.
- Upfront LLM routing adds an extra round-trip and recall failures so avoided that; vector DB retrieval adds extra infra. Kept tool definitions static since changing them reduces prompt prefix reuse.

## Orchestration loop structure
**How the loop works:** For 'share the launch brief with morgan', agent finds the file, looks up Morgan's email and searches tools in parallel, appending calls and results each step. Responses API uses the two functions (user/time details last for caching), 45s timeout, and rejects incomplete responses.

**Execution and guardrails:** Classifies 103 tools as lookups and 88 as writes. Runs up to 8 lookups in parallel; steps with writes run sequentially and skip later writes after an error. Repeating an earlier write pauses the batch.
- **Rule A** checks IDs/channels against earlier results, conversation text, tool signatures and aliases. Unsupported IDs require a lookup.
- **Rule B** checks ambiguous doc edits (Drive/Linear) and issue edits (Linear/GitHub), surfacing up to 5 alternatives. Reads continue during checks; if a check crashes, executor logs it and proceeds.

**Recovery and stopping:** Validation errors include tool signature and argument definitions. Replaces broken Unicode and caps results/errors at 20K chars. Step 20 or 120s is answer-only. Checks draft at most once after errors, empty lookups or a search with no tool calls. On failure, reports confirmed and uncertain writes separately.

**Memory:** Server keeps up to 1,000 entries, oldest out first, and skips histories over 400k bytes. Conflicts or unexpected failures fall back to visible user and assistant messages.

## What I'd do with another 8 hours
1. **Oracle Dataset:** Self curated dataset of complex live queries and exact tools required.
2. **SFT-GRPO:** From my QLoRA experience on small accurate datasets, fine-tune small instruct models (Qwen 3/4, Gemma 4 or other SLMs) on SFT/GRPO to see how they perform, for fine-grained control over model and cost on larger catalogs.
3. **Memory infra:** `/chat` has no session ID; a small Redis/Postgres service with multithread pool saves turns finding tools and allows cross-session entity stores.
4. **Guardrails:** Work more on config driven `PLACES` (`guardrails.py` Rule B) to strengthen cross-service ambiguity detection.
