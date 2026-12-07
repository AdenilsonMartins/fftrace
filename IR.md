# fftrace Intermediate Representation

**IR version: 1.0.** Every output carries `"ir_version": "1.0"`. A breaking change to the
fields below bumps the major version.

## Session
| Field | Type | Meaning |
|---|---|---|
| session_id | str | From the file (`session_id`) or the file name |
| provider | "anthropic" \| "openai" | Parser used |
| model | str | First model name seen, or `"unknown"` |
| started_at / ended_at | datetime \| null | Min and max step timestamps |

## Step (ordered; `step_index` is contiguous from 0; `source_line` is the file line)
| Field | Type | Meaning |
|---|---|---|
| type | text, reasoning, tool_call, tool_result, error | Step kind |
| role | str | Provider role, or `"unknown"` |
| content | any | Text, or the verbatim provider block for reasoning (never re-interpreted) |
| tool_name / tool_call_id | str \| null | Preserved exactly; tool_call_id links call to result |
| tool_arguments | object \| null | Parsed arguments; unparseable text kept as `{"_raw": "..."}` |
| tool_status | ok, error, unknown | From the result (`is_error`, or `status`/`error` on OpenAI) |
| latency_ms | float \| null | Tool calls: result timestamp minus call timestamp, or an explicit `latency_ms` |
| cost_usd | float \| null | null when the model or a used rate is missing; never a silent 0 |
| cache_control | bool | True if the provider block carried `cache_control` |
| tokens | input, output, cached, reasoning, cache_write | See mapping below |

## Token mapping
| IR field | Anthropic | OpenAI |
|---|---|---|
| input | `input_tokens` (already excludes cache) | `prompt_tokens` minus `cached_tokens` |
| output | `output_tokens` (includes thinking; no split available) | `completion_tokens` minus `reasoning_tokens` |
| cached | `cache_read_input_tokens` | `prompt_tokens_details.cached_tokens` |
| reasoning | 0 (not reported separately) | `completion_tokens_details.reasoning_tokens` |
| cache_write | `cache_creation_input_tokens` | 0 |

Each token is counted once. `total = input + output + cached + reasoning + cache_write`.

## Totals
`total_tokens`, `total_cost_usd` (null if any step is unpriced), `total_latency_ms` (sum of known
step latencies), `tool_calls_total`, `tool_calls_failed` (tool calls whose result is an error),
`loop_suspected`, `loop_tool`, `loop_count`.

Loop rule: the same `tool_name` with the same normalized arguments (sorted keys) appears
3 or more times in a session.

## Input contract (what the ingesters accept)
Both formats are one JSON object per line. Unknown fields are ignored. Missing fields become
`0` or `"unknown"`. A bad line is skipped with a warning that names the file and line.

- Anthropic: `{"type":"message","role","content":[blocks],"usage","model","timestamp","session_id","latency_ms"}`
- OpenAI: completion records with `choices`, tool results with `role":"tool"`, plain messages with `role` in user, system, developer, assistant

## Cost
`cost = (input*price_input + output*price_output + cached*price_cached + reasoning*price_reasoning + cache_write*price_cache_write) / 1_000_000`.
Rates live in `src/fftrace/prices.json`, which has `version` and `updated_at`.
