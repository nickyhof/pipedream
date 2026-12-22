"""pipedream check | test | promote"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cases import run_cases
from .llm import AnthropicLLM, Recording, StaleRecording
from .process import Spec, check

DEFAULT_MODEL = "claude-sonnet-5-5"


def process_files(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        out += sorted(p.glob("*.md")) if p.is_dir() else [p]
    return out


def recording_path(path: Path, spec: Spec) -> Path:
    return path.parent / "recordings" / f"{spec.name}.json"


def cmd_check(args) -> int:
    bad = 0
    for path in process_files(args.paths):
        try:
            problems = check(Spec.load(path))
        except Exception as e:
            problems = [str(e)]
        print(f"{'✓' if not problems else '✗'} {path}")
        for p in problems:
            print(f"    {p}")
        bad += bool(problems)
    return 1 if bad else 0


def cmd_test(args) -> int:
    failed = skipped = 0
    for path in process_files(args.paths):
        spec = Spec.load(path)
        if problems := check(spec):
            print(f"✗ {spec.name}: fix `pipedream check` problems first")
            for p in problems:
                print(f"    {p}")
            failed += 1
            continue
        rec = recording_path(path, spec)
        if args.live:
            llm = Recording(rec, AnthropicLLM(args.model))
        elif rec.exists():
            llm = Recording(rec)
        else:
            print(f"- {spec.name}: no recording — run `pipedream test --live {path}` once")
            skipped += 1
            continue
        try:
            report = run_cases(spec, llm)
        except StaleRecording as e:
            print(f"✗ {spec.name}: {e}")
            failed += 1
            continue
        print(report.render())
        if args.live:
            if report.ok:
                llm.save(args.model)
                print(f"  recorded → {rec}")
            else:
                print("  not recorded: cases failed")
        failed += not report.ok
    if args.strict and skipped:
        print(f"{skipped} process(es) have no recording (--strict)")
        return 1
    return 1 if failed else 0


def cmd_promote(args) -> int:
    from .promote import promote
    tool_map = json.loads(Path(args.tool_map).read_text()) if args.tool_map else {}
    p = promote(args.session, args.out, AnthropicLLM(args.model), tool_map)
    print(f"{p.path}  ({p.kept} calls kept, {p.dropped} pruned) — draft, {len(p.review)} review item(s):")
    for item in p.review:
        print(f"  - {item}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pipedream",
                                 description="Processes written in markdown, run by a model, proven by cases.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="statically check process files")
    c.add_argument("paths", nargs="+")
    c.set_defaults(fn=cmd_check)

    t = sub.add_parser("test", help="run each process's cases, interpreted then compiled")
    t.add_argument("paths", nargs="+")
    t.add_argument("--live", action="store_true", help="call the model and (re)record responses")
    t.add_argument("--strict", action="store_true", help="fail if a process has no recording")
    t.add_argument("--model", default=DEFAULT_MODEL)
    t.set_defaults(fn=cmd_test)

    p = sub.add_parser("promote", help="turn a Claude Code session into a draft process")
    p.add_argument("session")
    p.add_argument("-o", "--out", default="processes")
    p.add_argument("--tool-map", help='JSON file, e.g. {"Bash": "shell.run"}')
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.set_defaults(fn=cmd_promote)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
