| System | LLM calls to store | LoCoMo J (1,540 q) | LongMemEval (500 q) |
| --- | --- | --- | --- |
| **NoMem** search, packed | none | **75.4** (73.2-77.5) | **76.0** (72.2-79.6) |
| **NoMem** `build_context()` | none | 74.9 (72.7-77.1) | 74.2 |
| Mem0 OSS, `infer=True` (its normal LLM pipeline) | 1 per `add` (3,011 calls, $2.34) | 69.4 (67.1-71.8) | not run (~$210) |
| Mem0 OSS, `infer=False` (raw turns, no LLM) | none | 60.9 (58.4-63.4) | 70.4 (66.4-74.4) |
| No memory | none | 3.1 | 9.2 |

gpt-4o-mini answers and judges, 1,000-token context, one run at temperature 0.
Ranges are 95% intervals from a paired bootstrap over questions
(`benchmarks/bootstrap_ci.py`). On LoCoMo, NoMem search leads Mem0 `infer=True`
by 6.0 points (+3.7 to +8.4) and `build_context()` by 5.5 (+3.1 to +7.9). By
question type, NoMem's single-hop lead is clear (+10.8, +7.8 to +13.9);
multi-hop, temporal and open-domain are within noise. On LongMemEval the
comparison is against Mem0 without its LLM only: +5.6 (+1.8 to +9.6). NoMem
0.6.0, with the robustness PRs through #50 (Unicode normalization, negation-
aware slots, contradiction rules, thread safety/WAL, server tenancy, fuzz/
stress fixes), `mem0ai` 2.2.1; NoMem rows measured 2026-12-12, Mem0
`infer=True` 2026-11-30.
