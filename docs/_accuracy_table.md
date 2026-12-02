| System | LLM calls to store | LoCoMo J (1,540 q) | LongMemEval (500 q) |
| --- | --- | --- | --- |
| **NoMem** search, packed | none | **73.8** (71.6-76.0) | **76.0** (72.2-79.6) |
| **NoMem** `build_context()` | none | 72.3 (70.1-74.5) | 74.2 |
| Mem0 OSS, `infer=True` (its normal LLM pipeline) | 1 per `add` (3,011 calls, $2.34) | 69.4 (67.1-71.8) | not run (~$210) |
| Mem0 OSS, `infer=False` (raw turns, no LLM) | none | 60.9 (58.4-63.4) | 70.4 (66.4-74.4) |
| No memory | none | 3.3 | 9.2 |

gpt-4o-mini answers and judges, 1,000-token context, one run at temperature 0.
Ranges are 95% intervals from a paired bootstrap over questions
(`benchmarks/bootstrap_ci.py`). On LoCoMo, NoMem search leads Mem0 `infer=True`
by 4.4 points (+2.1 to +6.7) and `build_context()` by 2.9 (+0.5 to +5.3). By
question type, NoMem's single-hop lead is clear (+7.8, +5.0 to +10.8);
multi-hop, temporal and open-domain are within noise. On LongMemEval the
comparison is against Mem0 without its LLM only: +5.6 (+1.8 to +9.6). NoMem
0.4.0 plus the temporal rules merged after it (PR #28), `mem0ai` 2.2.1,
measured 2026-11-30 to 2026-12-02.
