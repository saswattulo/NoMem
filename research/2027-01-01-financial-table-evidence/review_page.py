"""Produce private, numbered canonical layout lines for evidence adjudication."""
import argparse
import os
from pathlib import Path
from prepare import loadpages

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True);p.add_argument("--doc",required=True)
    p.add_argument("--page",type=int,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); os.umask(0o077)
    if not a.doc or Path(a.doc).name!=a.doc or a.page<0: p.error("invalid document/page")
    page=loadpages(a.root,a.doc)[a.page]
    root=Path(__file__).resolve().parents[2]
    if root in a.out.resolve().parents:p.error("output must be outside repository")
    with a.out.open("x") as f:
        for lo,hi,line in page.lines:
            f.write(f"[{lo},{hi}) {line}\n")
        f.write("\nExact word indices:\n")
        for i,w in enumerate(page.words):f.write(f"{i}\t{w.group()}\n")
if __name__=="__main__":main()
