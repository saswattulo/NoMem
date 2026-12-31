# Category 1 preflight

Executed from e756fcd31a4416bf5493e01886ab7db2a3f11db3, parent e0e32d80b3af911ee880fc9dbbcbaab244dfb477 (#100), native v0.10.0 e084817b0b43c5903451e8b5cf1ad8fd97deef57. No runtime, BridgeIndex, search, prompt or scorer changes. Two synthetic tests passed and all 564 mock rows completed. No mock J or F1 published.

* LoCoMo: snap-research/locomo at 3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376, data/locomo10.json. Checked all 282 canonical category-1 pairs across 10 conversations with original answer strings and captions. No historical private answer cache was mounted, so the baseline is newly generated.
* Secondary evidence: dial481/locomo-audit at 35ec91f846612e4b312857f7b46ef283a50571ec, errors.json. All 156 indexed questions matched the source question strings. Of 282 eligible questions, 53 carry audit flags. At 4-18, six of seven evidence references resolved. The frozen runner uses the mapped IDs. No questions excluded. No answer corrections.
* Local minishlab/potion-base-8M, guarded memory disabled solely for compatibility with the previous paid protocol. ApproxCounter 4,000 memory tokens, pool and K 200, automatic archival allocation and native rank packing. Maximum observed counted tokens 4,000, no observed budget, pairing or scope assertion failures. See preflight.json for fingerprints, dependencies, search calls and latency. Context file hash includes timing fields, so it identifies this private file only.
* [OpenAI model pricing](https://developers.openai.com/api/docs/models/gpt-4o-mini) checked 2026-12-31 UTC, $0.15/1M input and $0.60/1M output. Authenticated model lookup returned HTTP 200. Assumed eight framing tokens per request, 16 generated reader tokens and eight judge tokens. Estimated $0.4180 uncached. Padded planning estimate $0.6667 with 256 completion tokens per call, 256 extra judge input tokens and input padding. Not a billing guarantee. Explicit $0.75 total client cap approved before any inference. No complimentary allowance assumed.

From the repository root with private input paths supplied externally, run the commands in README.md. Use the audit file, a new private scratch directory and UTC. Before scoring with the paid provider, verify the offline estimate with:

```sh
python "$D/preflight.py" "$SCRATCH" --price-in .15 --price-out .60
```

The run used the documented score command with APPROVED_USD=.75, INPUT_USD_PER_MILLION=.15, OUTPUT_USD_PER_MILLION=.60. Do not start another paid run with this approval.
