# Reproducing the offline audit

Use the NoMem source at e084817b0b43c5903451e8b5cf1ad8fd97deef57 with the research folder from this PR. The execution choices and test code were frozen in 18081c76fc468808abeeb30f964e508bba579cf8. No runtime edits. Run from this directory. Use an empty, private D outside the repository and a separate trusted local model directory. Check source licenses before downloading. Do not commit the scratch directory.

## Inputs and attribution

* [ContractNLI, Koreeda & Manning (2021)](https://stanfordnlp.github.io/contract-nli/), Hitachi America Ltd., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Archive SHA256 e03fc77bbf8b53e2976a250e81d8a294bc3d5e5fb014521e477dee9340d6287b. Source spans converted into messages, metrics and hashed identifiers only released. See cohort.json for official split checks.
* [FinanceBench, Islam et al. (2023)](https://github.com/FinancialDiets/FinanceBench/tree/cc39aeb4afdf33909ee1412188bf89035950c2eb). Authors describe this 150-item sample as open source and request citation. No explicit license file at that revision. Private local evaluation only, no redistributed filings, row records or external QA. Poppler pdftotext 25.03.0 with -layout. PDF SHA256 → extracted text SHA256 in finance-manifest.json. Selection and transformations in PROTOCOL.md.
* Model directories match artifacts.json (relative filename → byte count and SHA256). Local minishlab/potion-base-8M and BAAI/bge-small-en-v1.5 at 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a. BGE uses native SentenceTransformer, 512 model tokens, no query prefix. No encoder service. For tiktoken cache o200k_base SHA256 446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d.
* Python 3.12.14 Linux, AMD EPYC 7763, two CPU quota, 8 GiB cgroup limit. Sequential processes, one BLAS/OpenMP thread, tokenizer parallelism off. Standard library CPU wall timer. Exact package versions in artifacts.json. The local environment had a package metadata conflict (Model2Vec 0.13.0 requires huggingface-hub >=1, Transformers 4.57.6 requires <1). Local weights load without Hub calls. Reproduce with separate environments for P/V and S if needed, holding the counter and native source fixed. Package downloads overlapped early legal development so latency is descriptive. First query per corpus follows the scope checks and is not a cold process launch. RSS includes the interpreter and model. Ingest time excludes the decoy and model initialization.

## Commands

Set POTION and D as absolute paths, unpack the official archive into D, and place the pinned BGE files under D/bge. The three-contract ScriptCounter smoke is diagnostic only.

```bash
export D POTION PYTHONPATH=../.. TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m unittest test_handoff test_sources
for s in dev train test; do
  python prepare_contractnli.py --input "$D/contract-nli/$s.json" --split "$s" --out "$D/$s.jsonl"
done
python cohort.py "$D" > "$D/selection.json"
diff cohort.json "$D/selection.json"
python run.py --input "$D/dev.jsonl" --split dev --mode rules --limit-corpora 3 --out "$D/smoke"
base=https://raw.githubusercontent.com/FinancialDiets/FinanceBench/cc39aeb4afdf33909ee1412188bf89035950c2eb
for f in open_source document_information; do
  curl -fsSL "$base/data/financebench_$f.jsonl" -o "$D/$f.jsonl"
done
here=$PWD
(cd "$D" && python "$here/fetch_finance.py")
python sources.py finance "$D" > "$D/finance-map.json"
diff finance-manifest.json "$D/finance-map.json"
for domain in legal finance; do
  bash matrix.sh "$domain" dev R H P V S
  bash matrix.sh "$domain" test P V
  python compare.py --baseline "$D/$domain-test-P" --candidate "$D/$domain-test-V" --out "$D/$domain-paired.json"
done
python publish_metrics.py "$D"
```

No BioASQ data included. For authorized Task 14b training JSON (questions.json), provide articles.json and distractors.json keyed by canonical PubMed ID with complete licensed texts. Run `python sources.py bio "$D"`. The adapter splits article components before adding distinct distractors, rejects missing sources by component, and requires unique normalized snippet matches. Source completeness and response schema require validation on the actual release before evaluation.
Group IDs are ordinal codes preserving sorted cluster order so the seeded bootstrap reproduces compare.py exactly. Hashing group names before sorting changed finite-draw interval endpoints in the initial export. The final export corrects that ordering without rerunning retrieval.
