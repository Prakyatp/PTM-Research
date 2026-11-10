#!/usr/bin/env python3
"""Download the current AlphaFold PDB for every protein in our High dataset.

Caches to structure/pdb_cache/ (gitignored). Idempotent -- proteins already on disk
are skipped on resume.

How the URL is chosen: EBI has bumped AlphaFold a few times (v4, v5, v6, ...) and
the file name carries the version. Hard-coding one version breaks every time they
publish. Instead we ask their API, which returns the exact URL of the current
version per protein:

    https://www.alphafold.ebi.ac.uk/api/prediction/{UniProt}
        -> [{"pdbUrl": "https://alphafold.ebi.ac.uk/files/AF-{UniProt}-F1-model_v6.pdb", ...}]

Proteins without an AlphaFold model (obsolete / unreviewed / large fragments) 404
from the API. That's expected -- we log them and move on.
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
import urllib.error
import urllib.request

API = "https://www.alphafold.ebi.ac.uk/api/prediction/{acc}"
UA = {"User-Agent": "capstone-fetch/1.0 (prakyat.prakash@rit.edu)"}


def unique_proteins_in_high(outputs_dir):
    import pandas as pd
    prots = set()
    for f in sorted(glob.glob(f"{outputs_dir}/*_high_*.csv")):
        prots |= set(pd.read_csv(f, usecols=["UniProt"]).UniProt)
    return sorted(prots)


def http_get(url, timeout):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_one(acc, dest, timeout):
    """Ask the API for the current PDB URL, then download it."""
    try:
        info = json.loads(http_get(API.format(acc=acc), timeout))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise FileNotFoundError("no AlphaFold model") from e
        raise
    if not info:
        raise FileNotFoundError("empty API response")
    url = info[0].get("pdbUrl")
    if not url:
        raise RuntimeError("no pdbUrl in API response")

    data = http_get(url, timeout)
    if len(data) < 500 or not data.startswith(b"HEADER"):
        raise RuntimeError(f"downloaded file not a PDB ({len(data)} bytes)")
    with open(dest, "wb") as fh:
        fh.write(data)
    return info[0].get("latestVersion"), url


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="outputs", help="where the *_high_*.csv live")
    ap.add_argument("--cache", default="structure/pdb_cache")
    ap.add_argument("--log", default="structure/fetch_log.csv")
    ap.add_argument("--rate", type=float, default=0.1, help="s between proteins (EBI asks <=25 req/s)")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--max_retries", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(args.cache, exist_ok=True)
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)

    proteins = unique_proteins_in_high(args.outputs)
    print(f"{len(proteins):,} UniProt IDs across High (A or B) in {args.outputs}/")

    # resume: skip proteins already cached, also skip proteins we already know
    # have no AlphaFold model (so we don't retry 404s on every run)
    prior = {}
    if os.path.exists(args.log):
        with open(args.log) as fh:
            next(fh, None)
            for row in csv.reader(fh):
                if row:
                    prior[row[0]] = row[1]

    todo = []
    already = skip_404 = 0
    for acc in proteins:
        dest = f"{args.cache}/{acc}.pdb"
        if os.path.exists(dest) and os.path.getsize(dest) > 500:
            already += 1
            continue
        if prior.get(acc) == "404":
            skip_404 += 1
            continue
        todo.append(acc)
    print(f"  cached already   : {already:,}")
    print(f"  known no-model   : {skip_404:,}  (will not re-check)")
    print(f"  to fetch         : {len(todo):,}\n")

    # write a fresh log reflecting current state
    log = open(args.log, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["UniProt", "status", "bytes", "detail"])
    for acc in proteins:
        dest = f"{args.cache}/{acc}.pdb"
        if os.path.exists(dest) and os.path.getsize(dest) > 500 and acc not in todo:
            writer.writerow([acc, "cached", os.path.getsize(dest), ""])
        elif prior.get(acc) == "404":
            writer.writerow([acc, "404", 0, "known no-model"])

    counts = {"ok": 0, "404": 0, "error": 0}
    t0 = time.time()
    for i, acc in enumerate(todo, 1):
        dest = f"{args.cache}/{acc}.pdb"
        status, detail = "ok", ""
        for attempt in range(args.max_retries):
            try:
                ver, _ = fetch_one(acc, dest, args.timeout)
                detail = f"v{ver}"
                break
            except FileNotFoundError as e:
                status, detail = "404", str(e)[:80]
                break
            except urllib.error.HTTPError as e:
                status, detail = "error", f"HTTP {e.code}"
                time.sleep(2 ** attempt)
            except Exception as e:
                status, detail = "error", type(e).__name__ + ": " + str(e)[:80]
                time.sleep(2 ** attempt)

        size = os.path.getsize(dest) if os.path.exists(dest) else 0
        counts[status if status in counts else "error"] += 1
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
    total_ok = counts["ok"] + already
    print(f"  cached before run    : {already:,}")
    print(f"  fetched fresh        : {counts['ok']:,}")
    print(f"  no AlphaFold model   : {counts['404'] + skip_404:,}  (dropped later)")
    print(f"  errors               : {counts['error']:,}  (rerun to retry)")
    print(f"\n{total_ok:,}/{len(proteins):,} ({total_ok/len(proteins):.1%}) PDBs now in {args.cache}/")
    print(f"log: {args.log}")


if __name__ == "__main__":
    main()
