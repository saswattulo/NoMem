import json, random, subprocess, concurrent.futures, pathlib

d = [json.loads(x) for x in open("open_source.jsonl")]
gs = sorted(set(r["company"] for r in d))
random.Random(20261231).shuffle(gs)
docs = sorted(set(r["doc_name"] for r in d if r["company"] in gs[:3] + gs[8:16]))


def fetch(doc):
    if pathlib.Path(doc).name != doc or not doc:
        raise ValueError("invalid document name")
    p = pathlib.Path(doc + ".pdf")
    if not p.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "1",
                "https://raw.githubusercontent.com/FinancialDiets/FinanceBench/cc39aeb4afdf33909ee1412188bf89035950c2eb/pdfs/"
                + p.name,
                "-o",
                p,
            ],
            check=True,
        )
    subprocess.run(["pdftotext", "-layout", p, doc + ".txt"], check=True)


print(len(docs), flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as ex:
    list(ex.map(fetch, docs))
