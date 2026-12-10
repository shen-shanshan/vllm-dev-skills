#!/usr/bin/env python3
"""Collect the PRs for the weekly report of the current gh user.

Searches every repository (``gh search prs --author @me``) for two sets of PRs:
the PRs created since last week's Tuesday (draft / open / merged are kept,
closed-unmerged ones are dropped), plus every PR that is still open now even if
it was created earlier ("carried over"). Fetches the details needed to draft the
weekly report: body, review state, CI summary, recent comments and commits.
Writes one JSON file and prints a short overview.

Usage:
    python3 collect_prs.py [--since YYYY-MM-DD] [--author LOGIN] [--out PATH]
"""

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
BODY_LIMIT = 8000
COMMENT_LIMIT = 1500
MAX_COMMENTS = 8


def gh_json(args):
    out = subprocess.run(["gh", *args], check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def last_week_tuesday(today):
    # Monday-start weeks: Tuesday of the previous calendar week.
    this_monday = today - dt.timedelta(days=today.weekday())
    return this_monday - dt.timedelta(days=6)


def summarize_checks(rollup):
    counts = {}
    for c in rollup or []:
        key = (c.get("conclusion") or c.get("state") or c.get("status") or "UNKNOWN").upper()
        counts[key] = counts.get(key, 0) + 1
    return counts


def trim(text, limit):
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + "\n...[truncated]"


def status_of(pr, view):
    if view.get("mergedAt"):
        return "Merged"
    if pr["state"].lower() == "closed":
        return "Closed"
    return "Draft" if pr.get("isDraft") else "Open"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", help="window start date YYYY-MM-DD (default: last week's Tuesday)")
    ap.add_argument("--author", default="@me", help="GitHub login (default: @me)")
    ap.add_argument("--out", help="output JSON path (default: <skill>/outputs/<since>_<today>/prs.json)")
    args = ap.parse_args()

    now = dt.datetime.now().astimezone()
    since = dt.date.fromisoformat(args.since) if args.since else last_week_tuesday(now.date())

    fields = "repository,number,title,url,state,isDraft,createdAt"
    found = gh_json([
        "search", "prs", "--author", args.author, "--created", f">={since.isoformat()}",
        "--limit", "200", "--json", fields,
    ])
    # Still-open PRs (draft included) created before the window are carried over.
    seen = {pr["url"] for pr in found}
    found += [
        pr for pr in gh_json([
            "search", "prs", "--author", args.author, "--state", "open",
            "--limit", "200", "--json", fields,
        ])
        if pr["url"] not in seen
    ]

    prs, skipped = [], []
    for pr in found:
        repo = pr["repository"]["nameWithOwner"]
        view = gh_json([
            "pr", "view", str(pr["number"]), "-R", repo, "--json",
            "body,mergedAt,closedAt,updatedAt,reviewDecision,latestReviews,comments,"
            "statusCheckRollup,commits,labels,additions,deletions,changedFiles,baseRefName,headRefName",
        ])
        status = status_of(pr, view)
        if status == "Closed":
            skipped.append(f"{repo}#{pr['number']} {pr['title']}")
            continue
        prs.append({
            "repo": repo,
            "number": pr["number"],
            "title": pr["title"],
            "url": pr["url"],
            "status": status,
            "carried_over": pr["createdAt"][:10] < since.isoformat(),
            "created_at": pr["createdAt"],
            "merged_at": view.get("mergedAt"),
            "updated_at": view.get("updatedAt"),
            "base": view.get("baseRefName"),
            "head": view.get("headRefName"),
            "labels": [lb["name"] for lb in view.get("labels") or []],
            "size": f"+{view.get('additions')}/-{view.get('deletions')} in {view.get('changedFiles')} files",
            "review_decision": view.get("reviewDecision") or "",
            "reviews": [
                {"author": r["author"]["login"], "state": r["state"]}
                for r in view.get("latestReviews") or []
            ],
            "checks": summarize_checks(view.get("statusCheckRollup")),
            "commits": [
                {"date": c.get("committedDate"), "headline": c.get("messageHeadline")}
                for c in view.get("commits") or []
            ],
            "recent_comments": [
                {"author": c["author"]["login"], "date": c["createdAt"],
                 "body": trim(c["body"], COMMENT_LIMIT)}
                for c in (view.get("comments") or [])[-MAX_COMMENTS:]
            ],
            "body": trim(view.get("body"), BODY_LIMIT),
        })

    # vllm-project/vllm first, then other repos; oldest PR first within a repo.
    prs.sort(key=lambda p: (p["repo"] != "vllm-project/vllm", p["repo"], p["created_at"]))

    out = Path(args.out) if args.out else (
        SKILL_DIR / "outputs" / f"{since.isoformat()}_{now.date().isoformat()}" / "prs.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "window_start": since.isoformat(),
        "window_end": now.isoformat(timespec="minutes"),
        "skipped_closed_unmerged": skipped,
        "prs": prs,
    }, indent=2, ensure_ascii=False))

    print(f"Window: {since.isoformat()} -> {now.isoformat(timespec='minutes')}")
    carried = sum(p["carried_over"] for p in prs)
    print(f"{len(prs)} PRs kept ({len(prs) - carried} created in window, {carried} carried over), "
          f"{len(skipped)} closed-unmerged skipped")
    for p in prs:
        mark = "  (carried over)" if p["carried_over"] else ""
        print(f"  [{p['status']:<6}] {p['repo']}#{p['number']}  {p['title']}{mark}")
    for s in skipped:
        print(f"  [skip  ] {s}")
    print(f"Details: {out}")


if __name__ == "__main__":
    sys.exit(main())
