# Hybrid3 gained one correct answer in 282 pairs

Keep Hybrid3 parked. On all ten LoCoMo conversations, the paired category-1 change was **+0.35 percentage points** (95% conversation-cluster bootstrap interval **−2.30 to +3.04**, 5,000 draws, seed 20261231). Ten answers went from wrong to correct, nine reversed, 161 stayed correct and 102 stayed wrong. With just ten clusters, these data allow both harm and benefit. This is an exploratory category-only comparison. The prior 61.35% is historical context only.

| Measure | Native | Hybrid3 |
|---|---:|---:|
| Judged correct | 170/282 (60.28%) | 171/282 (60.64%) |
| Mean token F1 × 100 | 38.93 | 37.57 |
| Evidence recall at 200 | 86.80% | 87.50% |
| Packed evidence recall | 76.30% | 76.26% |
| Complete packed evidence | 144/282 | 144/282 |
| Mean memory tokens | 3,969.32 | 3,970.45 |
| Mean search calls per context | 1.00 | 4.98 |
| Context p50 / p95 ms | 114.91 / 173.65 | 129.80 / 179.45 |

The extra searches improved candidate recall by 0.71 points but left packed recall almost unchanged. F1 fell 1.36 points. Median build time increased 13%. The timed build excludes the separate diagnostic search. No non-multi-hop or production guard-on inference follows from this result.

## Where evidence went missing

Each cell shows all cases, then judged errors in parentheses and an example error ID. A candidate gap takes precedence when both candidate and packed evidence are incomplete.

| Evidence status | Native | Hybrid3 |
|---|---|---|
| Missing candidate | 89 (50) · 0-11 | 84 (48) · 0-7 |
| Candidates complete, packing incomplete | 49 (22) · 0-15 | 54 (23) · 0-15 |
| Packed complete | 144 (40) · 0-23 | 144 (40) · 0-11 |

For example, 0-11 moved from missing a candidate to full evidence but was still judged wrong. Full coverage cannot distinguish reader errors, judge errors, insufficient annotations or incorrect reference answers. The audit changed evidence labels only. No further tuning, oracle or paid variants were run.

## Cost and verification

The API returned gpt-4o-mini-2024-07-18 for all 944 successful requests (561 unique readers, 383 judges). Reuse of identical requests saved 184 calls. Usage totaled 2,636,414 input and 5,833 output tokens. At the verified uncached rates, usage cost **$0.3989619** against $0.418 projected and $0.75 approved. This calculation excludes any provider credits or cache discounts. No unresolved requests, retries or truncated completions. No experimental changes to runtime code.

[Preflight and provenance](PREFLIGHT.md) · [Paired metrics](metrics.jsonl) · [Summary](summary.json). The private journal and raw contexts remain outside git. From repository root, run `python "$D/verify_results.py" "$SCRATCH"` against the original private artifacts to recheck every canonical prompt lookup, answer and judge parse, paired score, interval, usage and cap without network calls.
