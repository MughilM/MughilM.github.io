# /// script
# requires-python = ">=3.12"
# dependencies = ["model2vec>=0.6", "numpy", "pyyaml"]
# ///
"""Fill each post's `related_posts` front matter with similar posts.

Every post under `*/_posts/` is embedded with a small static embedding model
(model2vec, no PyTorch needed), and posts are compared by cosine similarity.
Each post gets its closest posts, then one "further" post in the last slot:
the most similar post, within its top ESCAPE_POOL, that neither the post nor
its closest posts already link to. Without that slot, tight groups of posts
(#2, #25 and #230 on Fibonacci numbers, say) only link to each other, and a
reader who follows the links can never leave the group.

Run from anywhere:

    uv run scripts/related_posts.py             # update the posts
    uv run scripts/related_posts.py --dry-run   # show matches, change nothing
    uv run scripts/related_posts.py --check     # exit 1 if any post is stale

How lists are marked in the front matter:

  related_posts:  # auto: scripts/related_posts.py
    - ...                      the script owns the whole list

  related_posts:
    - ...                      hand-picked: kept as is, never changed
    - ...  # auto              added by the script to fill the list; replaced on each run

To hand a post back to the script, delete its list. Hand-picked posts are
still offered as matches for other posts.

_includes/pro/related-posts.html shows up to 3 posts, in list order.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
MARKER = "# auto: scripts/related_posts.py"
AUTO_ITEM = "# auto"
DEFAULT_MODEL = "minishlab/potion-base-8M"
DEFAULT_COUNT = 3     # what _includes/pro/related-posts.html shows
ESCAPE_POOL = 10      # the further post comes from this many most similar posts
LOOP_SIZE = 10        # report closed groups of up to this many posts
SKIP_DIRS = {"_site", "_drafts", "#jekyll-theme-hydejack", "node_modules", "vendor", ".jekyll-cache"}
# Jekyll only builds posts named YYYY-MM-DD-title.ext
POST_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}-.+\.(md|markdown)$")
# Tags that say nothing about the topic (Project Euler difficulty buckets)
NOISE_TAG = re.compile(r"^\d+_diff$")
ITEM_LINE = re.compile(r"^(\s*)-\s+(.*?)\s*$")


@dataclass
class Post:
    path: Path        # absolute path on disk
    rel: str          # path as Jekyll's `post.path` gives it, e.g. wildfires/_posts/x.md
    newline: str      # "\r\n" or "\n", kept on write
    raw: str          # file contents as read
    fm_lines: list[str]   # front matter lines, without newlines or the --- fences
    body: str
    meta: dict
    title: str
    span: tuple[int, int] | None = None    # lines [start, stop) of the related_posts key
    owned: bool = True                     # True: the script owns the whole list
    kept_lines: list[str] = field(default_factory=list)   # hand-picked item lines, verbatim
    kept: list[str] = field(default_factory=list)         # their paths


# ---------------------------------------------------------------- reading

def find_posts() -> list[Path]:
    found = []
    for p in ROOT.rglob("_posts/**/*"):
        rel = p.relative_to(ROOT)
        if not p.is_file() or SKIP_DIRS & set(rel.parts):
            continue
        if POST_NAME.match(p.name):
            found.append(p)
    return sorted(found)


def item_value(text: str) -> tuple[str, bool]:
    """('path', is_auto) from the part of a list item line after '- '."""
    value, _, comment = text.partition(" #")
    return value.strip().strip("'\""), comment.strip() == AUTO_ITEM.lstrip("# ")


def read_related(post: Post) -> None:
    lines = post.fm_lines
    for i, line in enumerate(lines):
        if not re.match(r"^related_posts\s*:", line):
            continue
        stop = i + 1
        while stop < len(lines) and re.match(r"^(\s+\S|-\s)", lines[stop]):
            stop += 1
        post.span = (i, stop)
        post.owned = MARKER in line
        if post.owned:
            return
        inline = line.split(":", 1)[1].split(" #", 1)[0].strip()
        if inline:  # a flow list such as [a, b]: keep all of it as hand-picked
            value = post.meta.get("related_posts") or []
            post.kept = [str(v) for v in (value if isinstance(value, list) else [value])]
            post.kept_lines = []
            return
        for item in lines[i + 1:stop]:
            m = ITEM_LINE.match(item)
            if not m:
                continue
            path, auto = item_value(m.group(2))
            if not auto:
                post.kept_lines.append(item)
                post.kept.append(path)
        return


def load_post(path: Path) -> Post | None:
    raw = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.split(newline)
    if not lines or lines[0].strip() != "---":
        return None
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        return None
    fm_lines = lines[1:end]
    meta = yaml.safe_load("\n".join(fm_lines)) or {}
    if meta.get("published") is False:
        return None
    post = Post(
        path=path,
        rel=path.relative_to(ROOT).as_posix(),
        newline=newline,
        raw=raw,
        fm_lines=fm_lines,
        body=newline.join(lines[end + 1:]),
        meta=meta,
        title=str(meta.get("title") or path.stem),
    )
    read_related(post)
    return post


# ---------------------------------------------------------------- text

_CLEANERS = [
    (re.compile(r"```.*?```", re.S), " "),                       # fenced code
    (re.compile(r"~~~.*?~~~", re.S), " "),
    (re.compile(r"\{%\s*highlight.*?endhighlight\s*%\}", re.S), " "),
    (re.compile(r"\{%.*?%\}|\{\{.*?\}\}", re.S), " "),           # Liquid
    (re.compile(r"\$\$.*?\$\$", re.S), " "),                     # display math
    (re.compile(r"\$[^$\n]+\$"), " "),                           # inline math
    (re.compile(r"\{:[^}]*\}"), " "),                            # kramdown attributes
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), " "),                  # images
    (re.compile(r"\[([^\]]*)\]\([^)]*\)"), r"\1"),               # links -> text
    (re.compile(r"<[^>]+>"), " "),                               # HTML tags
    (re.compile(r"https?://\S+"), " "),
    (re.compile(r"`[^`]*`"), " "),                               # inline code
    (re.compile(r"[#>*_|\\-]+"), " "),                           # markdown punctuation
    (re.compile(r"\b\d[\d,.]*\b"), " "),                         # bare numbers
    (re.compile(r"\s+"), " "),
]


def post_text(post: Post) -> str:
    title = re.sub(r"^#\d+\s*-\s*", "", post.title)  # "#230 - Fibonacci Words" -> "Fibonacci Words"
    tags = [str(t) for t in (post.meta.get("tags") or []) if not NOISE_TAG.match(str(t))]
    head = " ".join([title, title, str(post.meta.get("description") or ""), " ".join(tags)])
    body = post.body
    for pattern, repl in _CLEANERS:
        body = pattern.sub(repl, body)
    return f"{head} {body}".strip()


# ---------------------------------------------------------------- matching

def embed(texts: list[str], model_name: str) -> np.ndarray:
    from model2vec import StaticModel

    model = StaticModel.from_pretrained(model_name)
    vecs = model.encode(texts, max_length=None)  # static model: no need to truncate long posts
    vecs = np.asarray(vecs, dtype=np.float32)
    # Subtract the average post before comparing. Without this, a few generic
    # posts ("hubs") come out as the best match for many unrelated posts.
    vecs -= vecs.mean(axis=0)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return vecs


def choose(posts: list[Post], sims: np.ndarray, count: int) -> list[list[int]]:
    """For each post, the indices to list: closest posts first, the further post last."""
    by_rel = {p.rel: i for i, p in enumerate(posts)}
    ranked = np.argsort(-sims, axis=1)

    # Closest posts: hand-picked ones first, then the most similar, up to count - 1.
    closest = []
    for i, post in enumerate(posts):
        picks = [by_rel[r] for r in post.kept if r in by_rel and by_rel[r] != i]
        for j in ranked[i]:
            if len(picks) >= count - 1:
                break
            if int(j) != i and int(j) not in picks:
                picks.append(int(j))
        closest.append(picks)

    chosen = []
    for i, post in enumerate(posts):
        picks = list(closest[i])
        if len(post.kept) < count:
            near = {i, *picks}
            for j in picks:
                near.update(closest[j])
            pool = [int(j) for j in ranked[i][:ESCAPE_POOL] if int(j) != i]
            further = next((j for j in pool if j not in near), None)
            if further is None:  # every candidate is already close: take the next most similar
                further = next(int(j) for j in ranked[i] if int(j) != i and int(j) not in picks)
            picks.append(further)
        chosen.append(picks[:max(count, len(post.kept))])
    return chosen


def closed_groups(links: list[list[int]]) -> list[set[int]]:
    """Groups of up to LOOP_SIZE posts whose links all stay inside the group."""
    index, low, on, stack, groups, counter = {}, {}, set(), [], [], [0]

    def visit(v: int) -> None:  # Tarjan's strongly connected components
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on.add(v)
        for w in links[v]:
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            group = set()
            while True:
                w = stack.pop()
                on.discard(w)
                group.add(w)
                if w == v:
                    break
            groups.append(group)

    sys.setrecursionlimit(max(1000, 4 * len(links)))
    for v in range(len(links)):
        if v not in index:
            visit(v)
    return [g for g in groups
            if len(g) <= LOOP_SIZE and all(w in g for v in g for w in links[v])]


# ---------------------------------------------------------------- writing

def rewrite(post: Post, related: list[str]) -> str:
    if post.owned:
        block = [f"related_posts:  {MARKER}"] + [f"  - {r}" for r in related]
    else:
        start = post.span[0]
        indent = ITEM_LINE.match(post.kept_lines[0]).group(1) if post.kept_lines else "  "
        added = related[len(post.kept):]
        block = [post.fm_lines[start], *post.kept_lines] + [f"{indent}- {r}  {AUTO_ITEM}" for r in added]
    fm = list(post.fm_lines)
    if post.span:
        fm[post.span[0]:post.span[1]] = block
    else:
        fm += block
    nl = post.newline
    return nl.join(["---", *fm, "---"]) + nl + post.body


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the matches; change no files")
    mode.add_argument("--check", action="store_true", help="change no files; exit 1 if any post would change")
    ap.add_argument("--count", type=int, default=DEFAULT_COUNT,
                    help=f"posts to list per post, the last one further away (default: {DEFAULT_COUNT})")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"model2vec model (default: {DEFAULT_MODEL})")
    args = ap.parse_args()
    if args.count < 2:
        ap.error("--count must be at least 2")

    posts = [p for p in map(load_post, find_posts()) if p]
    if len(posts) <= args.count:
        print(f"Only {len(posts)} posts found; nothing to do.")
        return 0

    vecs = embed([post_text(p) for p in posts], args.model)
    sims = vecs @ vecs.T
    np.fill_diagonal(sims, -np.inf)
    chosen = choose(posts, sims, args.count)

    changed, unchanged, hand = [], 0, 0
    for i, (post, picks) in enumerate(zip(posts, chosen)):
        related = [posts[j].rel for j in picks]
        if not post.owned:
            # keep hand-picked paths exactly as written, even ones that match no post
            related = post.kept + [r for r in related if r not in post.kept]
            related = related[:max(args.count, len(post.kept))]
            hand += 1
        text = rewrite(post, related)
        if text != post.raw:
            changed.append((post, text))
        else:
            unchanged += 1

        if args.dry_run:
            print(f"{post.title}  [{'update' if text != post.raw else 'unchanged'}"
                  f"{', hand-picked' if not post.owned else ''}]")
            for slot, j in enumerate(picks):
                label = ("kept" if posts[j].rel in post.kept
                         else "further" if slot == len(picks) - 1 else f"{sims[i, j]:.3f}")
                print(f"    {label:>7}  {posts[j].title}")

    loops = closed_groups(chosen)
    print(f"\n{len(posts)} posts: {len(changed)} to update, {unchanged} unchanged "
          f"({hand} with hand-picked lists).")
    if loops:
        print(f"{len(loops)} closed group(s) a reader cannot leave by following related posts:")
        for g in loops:
            print("    " + " | ".join(posts[i].title for i in sorted(g)))
    else:
        print("No closed groups: from every post, related links lead out of its own cluster.")

    if args.check:
        for post, _ in changed:
            print(f"  stale: {post.rel}")
        return 1 if changed else 0
    if args.dry_run:
        return 0

    for post, text in changed:
        with open(post.path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        print(f"  wrote {post.rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
