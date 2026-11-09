#!/usr/bin/env python3
"""Download the AlphaFold v4 PDB for every protein in our High dataset.

Caches to ~/project_dir/capstone/structure/pdb_cache/ (gitignored). Idempotent --
proteins already on disk are skipped. Honest about failure: missing proteins are
logged and summarised at the end, never silently dropped.

The URL shape is the public EBI one:
    https://alphafold.ebi.ac.uk/files/AF-{UniProt}-F1-model_v4.pdb

Proteins without an AlphaFold model (obsolete, non-reviewed, fragments > 2700 aa,
etc.) return 404. That is expected -- typically a few percent of UniProt.
"""
import argparse
import csv
import glob
import os
import sys
import time
import urllib.error
import urllib.request

AF_URL = "https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v4.pdb"


def unique_proteins_in_high(outputs_dir):
    """Union of UniProt IDs across all three datasets' High-A and High-B tables."""
    import pandas as pd
    prots = set()
    for f in sorted(glob.glob(f"{outputs_dir}/*_high_*.csv")):
        prots |= set(pd.read_csv(f, usecols=["UniProt"]).UniProt)
    return sorted(prots)


def fetch_one(acc, dest, timeout):
    url = AF_URL.format(acc=acc)
    req = urllib.request.Request(url, headers={"User-Agent": "capstone-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    # a 404 or empty-body response is bad data; refuse to cache it
    if len(data) < 500 or not data.startswith(b"HEADER"):
        raise RuntimeError(f"response too small or not a PDB ({len(data)} bytes)")
    with open(dest, "wb") as fh:
        fh.write(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="outputs", help="where the *_high_*.csv live")
    ap.add_argument("--cache", default="structure/pdb_cache",
                    help="folder to download PDBs into (gitignored)")
    ap.add_argument("--log", default="structure/fetch_log.csv")
    ap.add_argument("--rate", type=float, default=0.1,
                    help="seconds between requests; EBI asks for <=25 req/s, "
                         "0.1 s = 10 req/s is polite and safe")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--max_retries", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(args.cache, exist_ok=True)
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)

    proteins = unique_proteins_in_high(args.outputs)
    print(f"{len(proteins):,} unique UniProt IDs across High (A or B) in {args.outputs}/")

    # read any prior log so a rerun doesn't re-attempt proteins already known to fail
    prior = {}
    if os.path.exists(args.log):
        with open(args.log) as fh:
            next(fh, None)
            for row in csv.reader(fh):
                if row:
                    prior[row[0]] = row[1]

    todo = []
    already = 0
    for acc in proteins:
        dest = f"{args.cache}/{acc}.pdb"
        if os.path.exists(dest) and os.path.getsize(dest) > 500:
            already += 1
            continue
        todo.append(acc)
    print(f"  already cached   : {already:,}")
    print(f"  to fetch         : {len(todo):,}")
    print(f"  of those, failed before (will retry): "
          f"{sum(1 for a in todo if a in prior and prior[a] != 'ok'):,}\n")

    t0 = time.time()
    counts = {"ok": 0, "cached": already, "404": 0, "error": 0, "retried_ok": 0}
    log = open(args.log, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["UniProt", "status", "bytes", "detail"])
    # re-log everything already on disk so the log reflects current state
    for acc in proteins:
        dest = f"{args.cache}/{acc}.pdb"
        if os.path.exists(dest) and os.path.getsize(dest) > 500 and acc not in todo:
            writer.writerow([acc, "cached", os.path.getsize(dest), ""])

    for i, acc in enumerate(todo, 1):
        dest = f"{args.cache}/{acc}.pdb"
        status, detail = "ok", ""
        for attempt in range(args.max_retries):
            try:
                fetch_one(acc, dest, args.timeout)
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    status, detail = "404", "no AlphaFold model"
                    break        # not retryable
                status, detail = "error", f"HTTP {e.code}"
                time.sleep(2 ** attempt)   # 1, 2, 4 s backoff
            except Exception as e:
                status, detail = "error", str(e)[:120]
                time.sleep(2 ** attempt)

        size = os.path.getsize(dest) if os.path.exists(dest) else 0
        if status == "ok":
            counts["ok"] += 1
            if acc in prior and prior[acc] != "ok":
                counts["retried_ok"] += 1
        elif status == "404":
            counts["404"] += 1
        else:
            counts["error"] += 1
        writer.writerow([acc, status, size, detail])
        log.flush()

        if i % 100 == 0 or i == len(todo):
            el = time.time() - t0
            rate = i / el if el > 0 else 0
            eta = (len(todo) - i) / rate / 60 if rate else 0
            print(f"  {i:5,}/{len(todo):,}  ok {counts['ok']}  "
                  f"404 {counts['404']}  err {counts['error']}  "
                  f"{rate:.1f}/s  eta {eta:.1f} min", flush=True)
        time.sleep(args.rate)

    log.close()
    print(f"\ndone in {(time.time()-t0)/60:.1f} min")
    print(f"  downloaded fresh : {counts['ok']:,}")
    print(f"  cached already   : {counts['cached']:,}")
    print(f"  no AlphaFold     : {counts['404']:,}  <- these proteins will be dropped later")
    print(f"  other errors     : {counts['error']:,}  <- rerun to retry")
    total_ok = counts['ok'] + counts['cached']
    print(f"\n{total_ok:,}/{len(proteins):,} proteins ({total_ok/len(proteins):.1%}) "
          f"now have a PDB in {args.cache}/")
    print(f"log written to {args.log}")


if __name__ == "__main__":
    main()
