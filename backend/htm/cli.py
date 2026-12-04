"""Command line: python -m htm <command>

  build-outcomes            build outcome/control tables from raw/
  trends demo               write SYNTHETIC search data (no requests), to demo the pipeline
  trends google plan        list the Google Trends API requests that would be sent (sends nothing)
  trends google check       send one small request to confirm access and the response format
  trends google pull        send the requests not already saved (--kinds, --limit, --pause)
  trends google parse       turn saved responses into interim/trends_*.parquet
  trends dataforseo plan|post --yes|fetch|parse   the paid DataForSEO alternative
  trends status             which search data the models are using
  trends clear              remove search data; models go back to running without it
  build-dma                 DMA geography and DMA outcome tables (run after build-outcomes)
  search-demo               SYNTHETIC DMA search data + surge features (no requests)
  train-dma                 the tiered search-driven model for every DMA, write processed/
  train [--model 1 2 3]     the earlier state-level models
  status                    what has been collected and trained
  serve [--port 8000]       run the API (the React app talks to it)
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import PROCESSED, dataforseo_credentials


def _client():
    from .trends.dataforseo import DataForSEOClient
    creds = dataforseo_credentials()
    if not creds:
        sys.exit("Set DATAFORSEO_LOGIN and DATAFORSEO_PASSWORD in .env (see .env.example).")
    return DataForSEOClient(*creds)


def _google_client():
    from .trends.google import GoogleTrendsClient, credentials
    creds = credentials()
    if not creds:
        sys.exit("Set GOOGLE_TRENDS_API_KEY (or GOOGLE_TRENDS_ACCESS_TOKEN) in .env (see .env.example).")
    return GoogleTrendsClient(**creds)


def _trends(args) -> None:
    from .trends import store
    if args.provider == "demo":
        from .trends import demo
        print(demo.build())
        print("Wrote SYNTHETIC search data (not real searches). Re-run `train` to use it; `trends clear` to remove it.")
    elif args.provider == "status":
        print(store.source() or "No search data. Models run without it.")
    elif args.provider == "clear":
        print("Removed:", store.clear() or "nothing")
        print("Re-run `train` so the models drop the search-data variants.")
    elif args.provider == "google":
        from .trends import google
        if args.action == "parse":
            print(google.build())
            return
        if args.action == "check":
            print(json.dumps(google.check(_google_client()), indent=2, default=str))
            return
        reqs = google.todo(google.plan(kinds=tuple(args.kinds)))
        if args.limit is not None:
            reqs = reqs[: args.limit]
        by_kind: dict[str, int] = {}
        for r in reqs:
            by_kind[r.kind] = by_kind.get(r.kind, 0) + 1
        start, end = google.window()
        print(f"Requests not yet saved: {len(reqs)} {by_kind}  window {start}..{end}  "
              f"({google.API_SPEC['max_terms']} terms per request)")
        if args.action == "pull" and reqs:
            print(google.pull(_google_client(), reqs, pause=args.pause))
    else:
        _dataforseo(args)


def _dataforseo(args) -> None:
    from .trends import collect, parse
    if args.action == "parse":
        print(parse.build())
        return
    ledger = collect.Ledger()
    if args.action in ("plan", "post"):
        remaining = collect.todo(collect.plan(kinds=tuple(args.kinds)), ledger)
        if args.limit is not None:
            remaining = remaining[: args.limit]
        by_kind: dict[str, int] = {}
        for spec in remaining:
            by_kind[spec.kind] = by_kind.get(spec.kind, 0) + 1
        print(f"Tasks to post: {len(remaining)} {by_kind}  estimated cost ${collect.estimate_cost(len(remaining))}")
        if args.action == "post":
            if not remaining:
                return
            if not args.yes:
                sys.exit("Nothing posted. Re-run with --yes to spend that amount.")
            collect.post(_client(), remaining, ledger)
    elif args.action == "fetch":
        print(collect.fetch(_client(), ledger))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="htm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-outcomes")
    sub.add_parser("build-dma")
    sub.add_parser("search-demo")
    sub.add_parser("train-dma")
    tr = sub.add_parser("trends").add_subparsers(dest="provider", required=True)
    tr.add_parser("demo")
    tr.add_parser("status")
    tr.add_parser("clear")
    g = tr.add_parser("google")
    g.add_argument("action", choices=["plan", "check", "pull", "parse"])
    g.add_argument("--kinds", nargs="+", default=["ts", "national", "map"], choices=["ts", "national", "map"])
    g.add_argument("--limit", type=int, default=None, help="send at most this many requests")
    g.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    d = tr.add_parser("dataforseo")
    d.add_argument("action", choices=["plan", "post", "fetch", "parse"])
    d.add_argument("--kinds", nargs="+", default=["ts", "national", "map"], choices=["ts", "national", "map"])
    d.add_argument("--limit", type=int, default=None, help="post at most this many tasks")
    d.add_argument("--yes", action="store_true", help="confirm spending money on posted tasks")
    t = sub.add_parser("train")
    t.add_argument("--model", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    sub.add_parser("status")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--host", default="127.0.0.1")
    args = p.parse_args(argv)

    if args.cmd == "build-outcomes":
        from .outcomes.build import build_all
        build_all()
    elif args.cmd == "build-dma":
        from . import geo
        from .outcomes import dma
        print(geo.build())
        print(dma.build())
    elif args.cmd == "search-demo":
        from .search import demo, features
        print(demo.build())
        print(features.build())
        print("Wrote SYNTHETIC search data (not real searches). Run `train-dma` next.")
    elif args.cmd == "train-dma":
        from .models import super as sm
        info = sm.run()
        print("Done. Latest search week:", info["latest_search_week"])
    elif args.cmd == "trends":
        _trends(args)
    elif args.cmd == "train":
        from .models import m1_forecast, m2_prevalence, m3_volume
        for n, mod in ((1, m1_forecast), (2, m2_prevalence), (3, m3_volume)):
            if n in args.model:
                print(f"Model {n}")
                mod.run()
    elif args.cmd == "status":
        from .trends.store import source
        src = source()
        print("Search data:", f"{src['label']} (built {src['built_at']})" if src else "none")
        for n in (1, 2, 3):
            path = PROCESSED / f"m{n}_info.json"
            info = json.loads(path.read_text()) if path.exists() else None
            print(f"Model {n}:", "not trained" if not info else f"trained {info['run_at']}, search data used: {info.get('trends_source') or 'none'}")
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("htm.api.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
