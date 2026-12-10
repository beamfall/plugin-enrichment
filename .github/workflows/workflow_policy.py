#!/usr/bin/env python3
"""Workflow least-authority check (CORE-0502). Standard library only.

    python3 -I workflow_policy.py [--root DIR] [--allow-write .github/workflows/FILE#JOB=SCOPE,... ...]

Each run first proves the check red on planted bad workflows, then checks DIR (default: the current
directory) and fails on any problem:
  MUTABLE_REF              a `uses:` ref (block, flow-mapping or quoted-key form) is not pinned to a
                           40-hex commit (a docker:// ref to @sha256), or a local ./ ref does not exist
  MISSING_VERSION_COMMENT  a pinned ref has no `# vX.Y.Z` comment on its line
  UNRECOGNISED_USES        a `uses` key this check cannot read; rewrite it in a plain form
  OMITTED_DEFAULT          a workflow's default is not exactly `permissions: {}`, or a job has no
                           `permissions:` of its own, or a null or empty one
  EXCESS_SCOPE             read-all/write-all, or a write scope that --allow-write does not list for
                           that job
  UNSUPPORTED_YAML         a form this line-based check cannot read safely, rejected rather than parsed:
                           a top-level `jobs` key other than a plain `jobs:`, an inline (flow) job,
                           escaped quoted keys, explicit `?` keys, or a line that breaks indentation
  DEPENDABOT_MISSING       .github/dependabot.yml has no github-actions entry
Scanned: .github/workflows/*.y*ml, .github/actions/**/action.y*ml and every local action they use.
The workspace-root script/workflow-least-authority.mjs is the fuller policy (exact scopes per job,
cross-repository checkout credentials); this is the per-repository gate for the rules above.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

USES = re.compile(r"""^\s*(?:-\s+)?(?:\{(?:[^}#]*,)?\s*)?(["']?)uses\1\s*:\s*(["']?)([^\s"',{}]+)\2""")
ANY_USES = re.compile(r"""(?:^|[\s{,])["']?uses["']?\s*:""")
PINNED = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
DIGEST = re.compile(r"^docker://\S+@sha256:[0-9a-f]{64}$")
VERSION = re.compile(r"^#\s*v\d+\.\d+\.\d+(?:[-+.\s]|$)")
BLOCK_SCALAR = re.compile(r"(?:^(?:-\s+)*|:\s)\s*[|>](?:[+-]?\d?|\d[+-])$")
SEQUENCE_PREFIX = re.compile(r"^(?:-\s+)*")
EXPLICIT_KEY = re.compile(r"(?:^(?:-\s+)*|[{,]\s*)\?(?:\s|$)")
ESCAPED_KEY = re.compile(r"""(?:^(?:-\s+)*|[{,]\s*)["'][^:]*\\""")
NULL_VALUES = ("", "null", "Null", "NULL", "~")
KEY = re.compile(r"""^(?:-\s+)?["']?([A-Za-z0-9_.-]+)["']?\s*:\s*(.*)$""")


def split_comment(line: str) -> tuple[str, str]:
    match = re.search(r"(^|\s)#", line)
    return (line, "") if not match else (line[: match.start()].rstrip(), line[match.start() :].strip())


def code_lines(text: str) -> list[tuple[int, int, str, str]]:
    """(line number, indent, code, comment) for each line outside block scalars and comments.

    A block scalar (`key: |`, `key: >-`, `- |`) holds only lines indented past the column of the key
    that opened it, so a sibling key after it (`- run: |` then `  uses:`) is never skipped.
    """
    out: list[tuple[int, int, str, str]] = []
    scalar_column = None
    for number, raw in enumerate(text.splitlines(), 1):
        indent = len(raw) - len(raw.lstrip())
        if scalar_column is not None:
            if not raw.strip() or indent > scalar_column:
                continue
            scalar_column = None
        code, comment = split_comment(raw.strip())
        if not code:
            continue
        out.append((number, indent, code, comment))
        if BLOCK_SCALAR.search(code):
            prefix = len(SEQUENCE_PREFIX.match(code).group(0))
            scalar_column = indent + prefix if ":" in code[prefix:] else indent
    return out


def check_syntax(rel: str, lines, errors: list[str]) -> None:
    for number, _indent, code, comment in lines:
        if comment and (code.count('"') % 2 or code.count("'") % 2 or "\\" in code):
            errors.append(f"UNSUPPORTED_YAML: {rel}:{number}: ` #` inside a quoted string is not accepted")
        if EXPLICIT_KEY.search(code):
            errors.append(f"UNSUPPORTED_YAML: {rel}:{number}: explicit `?` keys are not accepted")
        if ESCAPED_KEY.search(code):
            errors.append(f"UNSUPPORTED_YAML: {rel}:{number}: escaped quoted keys are not accepted")


def check_uses(root: Path, path: Path, lines, queue: list[Path], errors: list[str]) -> None:
    for number, _indent, code, comment in lines:
        where = f"{path.relative_to(root)}:{number}"
        match = USES.match(code)
        if not match:
            if ANY_USES.search(code):
                errors.append(f"UNRECOGNISED_USES: {where}: {code}")
            continue
        ref = match.group(3)
        if ref.startswith("./"):
            target = root / ref
            found = [p for p in (target, target / "action.yml", target / "action.yaml") if p.is_file()]
            if not found:
                errors.append(f"MUTABLE_REF: {where}: local {ref} does not exist")
            elif found[0] not in queue:
                queue.append(found[0])
        elif not (PINNED.match(ref) or DIGEST.match(ref)):
            errors.append(f"MUTABLE_REF: {where}: {ref} is not pinned to a 40-hex commit")
        elif not VERSION.match(comment):
            errors.append(f"MISSING_VERSION_COMMENT: {where}: {ref} needs a '# vX.Y.Z' comment")


def permission_value(rel: str, label: str, lines, index: int, value: str, allow: dict[str, set[str]], errors: list[str]) -> None:
    if value.startswith("{") and value.endswith("}"):
        scopes = [part.split(":", 1) for part in value[1:-1].split(",") if part.strip()]
    elif value in NULL_VALUES:
        indent = lines[index][1]
        scopes = []
        for _number, child_indent, code, _comment in lines[index + 1 :]:
            if child_indent <= indent:
                break
            scopes.append(code.split(":", 1))
        if not scopes:
            errors.append(f"OMITTED_DEFAULT: {label}: permissions is null or empty; write `permissions: {{}}` or exact scopes")
            return
        if value:
            errors.append(f"UNSUPPORTED_YAML: {label}: permissions: {value} followed by scopes")
            return
    else:
        errors.append(f"EXCESS_SCOPE: {rel} {label}: permissions: {value} is a blanket grant; list exact scopes")
        return
    for scope in scopes:
        name = scope[0].strip().strip("\"'")
        level = scope[1].strip() if len(scope) == 2 else ""
        if level not in ("read", "write", "none"):
            errors.append(f"EXCESS_SCOPE: {rel} {label}: unreadable scope {':'.join(scope).strip()}")
        elif level == "write" and name not in allow.get(label, set()):
            errors.append(f"EXCESS_SCOPE: {rel} {label}: {name}: write is not allowed here")


def key_of(code: str) -> str | None:
    match = KEY.match(code)
    return match.group(1) if match and not code.startswith("-") else None


def check_workflow(rel: str, lines, allow: dict[str, set[str]], errors: list[str]) -> None:
    top = [(i, line) for i, line in enumerate(lines) if line[1] == 0]
    for i, (number, _indent, code, _comment) in top:
        if key_of(code) is None and not (i == 0 and code == "---"):
            errors.append(f"UNSUPPORTED_YAML: {rel}:{number}: top-level line is not a plain key: {code}")
    defaults = [(i, line) for i, line in top if key_of(line[2]) == "permissions"]
    if len(defaults) != 1 or KEY.match(defaults[0][1][2]).group(2) != "{}":
        errors.append(f"OMITTED_DEFAULT: {rel}: the workflow default must be exactly one `permissions: {{}}`")
    jobs = [(i, line) for i, line in top if key_of(line[2]) == "jobs"]
    if len(jobs) != 1 or jobs[0][1][2] != "jobs:":
        errors.append(f"UNSUPPORTED_YAML: {rel}: the workflow must have exactly one top-level key written `jobs:`")
        return
    start = jobs[0][0]
    body_end = next((i for i, _ in top if i > start), len(lines))
    body = lines[start + 1 : body_end]
    if not body:
        errors.append(f"UNSUPPORTED_YAML: {rel}: `jobs:` has no jobs")
        return
    job_indent = body[0][1]
    job_starts = [i for i, line in enumerate(body) if line[1] <= job_indent]
    for position, start in enumerate(job_starts):
        number, indent, code, _comment = body[start]
        job = key_of(code)
        if indent != job_indent or job is None or KEY.match(code).group(2):
            errors.append(f"UNSUPPORTED_YAML: {rel}:{number}: each job must be a plain `name:` with a block body: {code}")
            continue
        block = body[start + 1 : job_starts[position + 1] if position + 1 < len(job_starts) else len(body)]
        label = f"{rel}#{job}"
        if not block:
            errors.append(f"OMITTED_DEFAULT: {label}: the job must declare exactly one `permissions:` of its own")
            continue
        prop_indent = block[0][1]
        broken = [line[0] for line in block if line[1] < prop_indent or (line[1] == prop_indent and key_of(line[2]) is None)]
        if broken:
            errors.append(f"UNSUPPORTED_YAML: {rel}:{broken[0]}: job {job} breaks block indentation")
            continue
        grants = [i for i, line in enumerate(block) if line[1] == prop_indent and key_of(line[2]) == "permissions"]
        if len(grants) != 1:
            errors.append(f"OMITTED_DEFAULT: {label}: the job must declare exactly one `permissions:` of its own")
            continue
        permission_value(rel, label, block, grants[0], KEY.match(block[grants[0]][2]).group(2), allow, errors)


def check(root: Path, allow: dict[str, set[str]]) -> list[str]:
    errors: list[str] = []
    workflows = sorted(p for p in (root / ".github" / "workflows").glob("*.y*ml") if p.suffix in (".yml", ".yaml"))
    queue = sorted((root / ".github" / "actions").glob("**/action.y*ml"))
    for path in workflows:
        lines = code_lines(path.read_text(encoding="utf-8"))
        rel = path.relative_to(root).as_posix()
        check_syntax(rel, lines, errors)
        check_workflow(rel, lines, allow, errors)
        check_uses(root, path, lines, queue, errors)
    for path in queue:  # grows as local actions reference further local actions
        lines = code_lines(path.read_text(encoding="utf-8"))
        check_syntax(path.relative_to(root).as_posix(), lines, errors)
        check_uses(root, path, lines, queue, errors)
    dependabot = root / ".github" / "dependabot.yml"
    ecosystems = [] if not dependabot.is_file() else [
        code for _n, _i, code, _c in code_lines(dependabot.read_text(encoding="utf-8"))
        if re.fullmatch(r"""(?:-\s+)?package-ecosystem:\s*["']?github-actions["']?""", code)
    ]
    if not ecosystems:
        errors.append("DEPENDABOT_MISSING: .github/dependabot.yml: no github-actions update entry")
    return errors


PIN = "11d5960a326750d5838078e36cf38b85af677262 # v4.4.0"
GOOD = f"""name: ci
on: [pull_request]
permissions: {{}}
jobs:
  test:
    permissions:
      contents: read
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{PIN}
      - uses: ./.github/actions/setup
      - name: script mentioning uses
        run: |
          echo "uses: not-a-ref@v1"
  aggregate:
    permissions: {{}}
    runs-on: ubuntu-latest
    steps:
      - run: true
"""
ACTION = f"""name: setup
runs:
  using: composite
  steps:
    - uses: actions/setup-go@40f1582b2485089dde7abd97c1529aa768e1baff # v5.6.0
"""
DEPENDABOT = "version: 2\nupdates:\n  - package-ecosystem: github-actions\n    directory: /\n"

PLANTED = {
    "mutable tag": ("MUTABLE_REF", ("workflow", f"actions/checkout@{PIN}", "actions/checkout@v4")),
    "flow mapping": ("MUTABLE_REF", ("workflow", f"- uses: actions/checkout@{PIN}", "- {name: co, uses: actions/checkout@v4}")),
    "quoted key": ("MUTABLE_REF", ("workflow", f"- uses: actions/checkout@{PIN}", '- "uses": "actions/checkout@v4"')),
    "local composite": ("MUTABLE_REF", ("action", "setup-go@40f1582b2485089dde7abd97c1529aa768e1baff", "setup-go@v5")),
    "missing local action": ("MUTABLE_REF", ("workflow", "./.github/actions/setup", "./.github/actions/absent")),
    "no comment": ("MISSING_VERSION_COMMENT", ("workflow", " # v4.4.0", "")),
    "major-only comment": ("MISSING_VERSION_COMMENT", ("workflow", "# v4.4.0", "# v4")),
    "no workflow default": ("OMITTED_DEFAULT", ("workflow", "permissions: {}\njobs:", "jobs:")),
    "workflow default grants": ("OMITTED_DEFAULT", ("workflow", "permissions: {}\njobs:", "permissions:\n  contents: read\njobs:")),
    "job without permissions": ("OMITTED_DEFAULT", ("workflow", "    permissions: {}\n", "")),
    "write-all": ("EXCESS_SCOPE", ("workflow", "    permissions: {}\n", "    permissions: write-all\n")),
    "read-all": ("EXCESS_SCOPE", ("workflow", "    permissions: {}\n", "    permissions: read-all\n")),
    "write scope": ("EXCESS_SCOPE", ("workflow", "contents: read", "contents: write")),
    "flow write scope": ("EXCESS_SCOPE", ("workflow", "    permissions: {}\n", "    permissions: {packages: write}\n")),
    "unrecognised uses": ("UNRECOGNISED_USES", ("workflow", f"- uses: actions/checkout@{PIN}", f"- uses:\n          actions/checkout@{PIN}")),
    "commented dependabot": ("DEPENDABOT_MISSING", ("dependabot", "  - package-ecosystem: github-actions", "  # - package-ecosystem: github-actions")),
    "quoted jobs key": ("UNSUPPORTED_YAML", ("workflow", "{}\njobs:", '{}\n"jobs":')),
    "spaced jobs key": ("UNSUPPORTED_YAML", ("workflow", "{}\njobs:", "{}\njobs :")),
    "flow jobs": ("UNSUPPORTED_YAML", ("workflow", "{}\njobs:", "{}\njobs: {build: {runs-on: ubuntu-latest, permissions: write-all}}\nlater:")),
    "flow job": ("UNSUPPORTED_YAML", ("workflow", "  aggregate:", "  lint: {runs-on: ubuntu-latest, permissions: write-all}\n  aggregate:")),
    "block scalar lookalike": ("MUTABLE_REF", ("workflow", f"      - uses: actions/checkout@{PIN}", "      - name: x:>\n        uses: actions/checkout@v4")),
    "block scalar sibling": ("MUTABLE_REF", ("workflow", f"      - uses: actions/checkout@{PIN}", "      - run: |\n          true\n        uses: actions/checkout@v4")),
    "escaped quoted key": ("UNSUPPORTED_YAML", ("workflow", f"      - uses: actions/checkout@{PIN}", '      - "u\\x73es": actions/checkout@v4')),
    "hash in quoted flow value": ("UNSUPPORTED_YAML", ("workflow", f"      - uses: actions/checkout@{PIN}", '      - {name: "x #", uses: actions/checkout@v4}')),
    "hash in quoted run": ("UNSUPPORTED_YAML", ("workflow", f"      - uses: actions/checkout@{PIN}", '      - {run: \'echo #\', "uses": actions/checkout@v4}')),
    "hash after escaped quote": ("UNSUPPORTED_YAML", ("workflow", f"      - uses: actions/checkout@{PIN}", '      - {name: "x \\" #", uses: actions/checkout@v4}')),
    "explicit key": ("UNSUPPORTED_YAML", ("workflow", f"      - uses: actions/checkout@{PIN}", "      - ? uses\n        : actions/checkout@v4")),
    "empty job permissions": ("OMITTED_DEFAULT", ("workflow", "    permissions: {}\n", "    permissions:\n")),
    "null job permissions": ("OMITTED_DEFAULT", ("workflow", "    permissions: {}\n", "    permissions: null\n")),
    "empty workflow default": ("OMITTED_DEFAULT", ("workflow", "permissions: {}\njobs:", "permissions:\njobs:")),
    "null workflow default": ("OMITTED_DEFAULT", ("workflow", "permissions: {}\njobs:", "permissions: ~\njobs:")),
    "write beyond allow-write": ("EXCESS_SCOPE", ("workflow", "contents: read", "contents: write\n      packages: write"), {".github/workflows/ci.yml#test": {"packages"}}),
}


def fixture(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")


def self_test() -> list[str]:
    failures = []
    paths = {"workflow": ".github/workflows/ci.yml", "action": ".github/actions/setup/action.yml", "dependabot": ".github/dependabot.yml"}
    base = {"workflow": GOOD, "action": ACTION, "dependabot": DEPENDABOT}
    with tempfile.TemporaryDirectory() as tmp:
        good = Path(tmp) / "good"
        fixture(good, {paths[k]: v for k, v in base.items()})
        if problems := check(good, {}):
            failures.append(f"good fixture is red: {problems}")
        if check(good, {".github/workflows/ci.yml#test": {"contents"}}) != []:
            failures.append("allow-write changed a clean result")
        for name, (code, (kind, old, new), *allow) in PLANTED.items():
            if old not in base[kind]:
                failures.append(f"{name}: planted text not in fixture")
                continue
            root = Path(tmp) / re.sub(r"\W", "-", name)
            fixture(root, {paths[k]: (v.replace(old, new, 1) if k == kind else v) for k, v in base.items()})
            problems = check(root, allow[0] if allow else {})
            if not any(p.startswith(code + ":") for p in problems):
                failures.append(f"{name}: expected {code}, got {problems}")
        allowed = Path(tmp) / "allowed"
        fixture(allowed, {paths["workflow"]: GOOD.replace("contents: read", "contents: write\n      packages: write"), paths["action"]: ACTION, paths["dependabot"]: DEPENDABOT})
        if check(allowed, {".github/workflows/ci.yml#test": {"contents", "packages"}}):
            failures.append("--allow-write did not admit the listed scopes")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--allow-write", action="append", default=[], metavar="FILE#JOB=SCOPE,...")
    args = parser.parse_args()
    allow: dict[str, set[str]] = {}
    for entry in args.allow_write:
        label, _, scopes = entry.partition("=")
        names = {name.strip() for name in scopes.split(",") if name.strip()}
        if "#" not in label or not names:
            parser.error(f"--allow-write {entry!r}: expected FILE#JOB=SCOPE[,SCOPE...]")
        allow.setdefault(label, set()).update(names)
    if failures := self_test():
        print("workflow policy self-test: FAIL", *failures, sep="\n  ", file=sys.stderr)
        return 1
    root = args.root.resolve()
    if errors := check(root, allow):
        print(*errors, f"workflow policy: {len(errors)} problem(s)", sep="\n", file=sys.stderr)
        return 1
    count = len([p for p in (root / ".github" / "workflows").glob("*.y*ml")])
    print(f"workflow policy: {count} workflow(s) ok; self-test red on {len(PLANTED)} planted cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
