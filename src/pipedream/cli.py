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


DEFAULT_SKILLS = ".claude/skills"


def process_files(paths: list[str]) -> list[Path]:
    """Skill folders with a process.yaml. A path may be a skill folder or a folder of skills."""
    out: list[Path] = []
    for p in map(Path, paths or [DEFAULT_SKILLS]):
        p = p.parent if p.name in ("SKILL.md", "process.yaml") else p
        out += [p] if (p / "SKILL.md").exists() else sorted(x.parent for x in p.glob("*/process.yaml"))
    return out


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
        drafts = spec.dir / "drafts.md"
        if drafts.exists() and (n := drafts.read_text().count("\n### ")):
            print(f"! {spec.name}: {n} draft case(s) from production in drafts.md, waiting for review")
        rec = spec.recording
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
    if not process_files(args.paths):
        print(f"no skills with a process.yaml under {args.paths or [DEFAULT_SKILLS]}")
        return 1
    if args.strict and skipped:
        print(f"{skipped} process(es) have no recording (--strict)")
        return 1
    return 1 if failed else 0


def cmd_compile(args) -> int:
    """Run the cases; if every case passes, write newly compiled steps to scripts/."""
    from .scripts import render, script_path
    failed = 0
    for path in process_files(args.paths):
        spec = Spec.load(path)
        blocking = [p for p in check(spec) if not p.startswith("scripts/")]   # compile fixes script problems
        if blocking:
            print(f"✗ {spec.name}: fix `pipedream check` problems first")
            for p in blocking:
                print(f"    {p}")
            failed += 1
            continue
        rec = spec.recording
        if not args.live and not rec.exists():
            print(f"- {spec.name}: no recording — run `pipedream compile --live {path}`")
            failed += 1
            continue
        llm = Recording(rec, AnthropicLLM(args.model)) if args.live else Recording(rec)
        try:
            report = run_cases(spec, llm)
        except StaleRecording as e:
            print(f"✗ {spec.name}: {e}")
            failed += 1
            continue
        print(report.render())
        if not report.ok:
            print("  nothing written: cases failed")
            failed += 1
            continue
        keep = {f"step_{st.index}.py" for st in spec.steps if not st.judgment}
        for old in sorted((spec.dir / "scripts").glob("*.py")) if (spec.dir / "scripts").exists() else []:
            if old.name not in keep:
                old.unlink()
                print(f"  removed {old.relative_to(spec.dir)} (no such compilable step)")
        for index, (code, shapes) in sorted(report.new_code.get(spec.name, {}).items()):
            step = spec.steps[index - 1]
            target = script_path(spec, step)
            target.parent.mkdir(exist_ok=True)
            verb = "updated" if target.exists() else "wrote"
            target.write_text(render(spec, step, code, shapes))
            print(f"  {verb} {target.relative_to(spec.dir)}")
        if args.live:
            llm.save(args.model)
    return 1 if failed else 0


def server(args, live: bool):
    from .server import Server
    llm = AnthropicLLM(args.model) if live else None
    return Server(process_files(args.paths), llm, root=args.root, state=args.state)


def cmd_serve(args) -> int:
    srv = server(args, live=True)
    if args.once:
        for r in srv.tick():
            print(r)
        return 0
    srv.serve_forever(args.interval, args.host, args.port)
    return 0


def cmd_run(args) -> int:
    srv = server(args, live=True)
    spec = Spec.load(args.paths[0])
    r = srv.run(srv.specs[spec.name], json.loads(args.input), "cli")
    print(r)
    return 0 if r.ok else 1


def cmd_pending(args) -> int:
    rows = server(args, live=False).pending()
    for p in rows:
        print(f"{p['id']}  {p['skill']}  {p['created']}  " + "; ".join(r.get("summary", "") for r in p["requests"]))
        for w in p["writes"]:
            print(f"    would {w[1]} {json.dumps(w[2])}")
    if not rows:
        print("nothing waiting for approval")
    return 0


def cmd_decide(args) -> int:
    srv = server(args, live=False)
    if args.cmd == "approve":
        errors = srv.approve(args.id)
        print(f"approved {args.id}" + (f"; write errors: {errors}" if errors else ""))
        return 1 if errors else 0
    srv.reject(args.id)
    print(f"rejected {args.id}; nothing was written")
    return 0


def cmd_promote(args) -> int:
    from .promote import promote
    tool_map = json.loads(Path(args.tool_map).read_text()) if args.tool_map else {}
    p = promote(args.session, args.out, AnthropicLLM(args.model), tool_map)
    print(f"{p.dir}  ({p.kept} calls kept, {p.dropped} pruned) — draft; see REVIEW.md ({len(p.review)} items):")
    for item in p.review:
        print(f"  - {item}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pipedream",
                                 description="Processes written in markdown, run by a model, proven by cases.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="statically check process files")
    c.add_argument("paths", nargs="*", help=f"skill folders (default: {DEFAULT_SKILLS})")
    c.set_defaults(fn=cmd_check)

    t = sub.add_parser("test", help="run each process's cases, interpreted then compiled")
    t.add_argument("paths", nargs="*", help=f"skill folders (default: {DEFAULT_SKILLS})")
    t.add_argument("--live", action="store_true", help="call the model and (re)record responses")
    t.add_argument("--strict", action="store_true", help="fail if a process has no recording")
    t.add_argument("--model", default=DEFAULT_MODEL)
    t.set_defaults(fn=cmd_test)

    k = sub.add_parser("compile", help="run the cases, then write compiled steps to each skill's scripts/")
    k.add_argument("paths", nargs="*", help=f"skill folders (default: {DEFAULT_SKILLS})")
    k.add_argument("--live", action="store_true", help="call the model and (re)record responses")
    k.add_argument("--model", default=DEFAULT_MODEL)
    k.set_defaults(fn=cmd_compile)

    def hosted(parser, paths="*"):
        parser.add_argument("paths", nargs=paths, help=f"skill folders (default: {DEFAULT_SKILLS})")
        parser.add_argument("--root", default=".", help="repository root the primitives see")
        parser.add_argument("--state", default=".pipedream", help="folder for stores, run log and drafts state")
        parser.add_argument("--model", default=DEFAULT_MODEL)

    v = sub.add_parser("serve", help="run skills on their file, schedule and event triggers")
    hosted(v)
    v.add_argument("--interval", type=float, default=5, help="seconds between trigger checks")
    v.add_argument("--port", type=int, help="also serve webhooks and approvals over HTTP")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--once", action="store_true", help="check triggers once and exit (for cron)")
    v.set_defaults(fn=cmd_serve)

    r = sub.add_parser("run", help="run one skill once with a JSON input")
    hosted(r, paths=1)
    r.add_argument("--input", default="{}")
    r.set_defaults(fn=cmd_run)

    q = sub.add_parser("pending", help="list runs waiting for approval")
    hosted(q)
    q.set_defaults(fn=cmd_pending)
    for name in ("approve", "reject"):
        a = sub.add_parser(name, help=f"{name} a run waiting for approval")
        a.add_argument("id")
        hosted(a)
        a.set_defaults(fn=cmd_decide)

    p = sub.add_parser("promote", help="turn a Claude Code session into a draft process")
    p.add_argument("session")
    p.add_argument("-o", "--out", default=DEFAULT_SKILLS)
    p.add_argument("--tool-map", help='JSON file mapping session tools to runtime tools')
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.set_defaults(fn=cmd_promote)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
