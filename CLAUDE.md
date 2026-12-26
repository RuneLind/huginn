# Huginn

Local RAG/knowledge search system. Python, FAISS + BM25 hybrid search, MCP integration.

Public repo: https://github.com/RuneLind/huginn

## Repo structure

```
huginn/                          # Public repo (this)
├── main/                        # Core library: indexing, search, graph, sources
├── *.py                         # Entry points (CLI adapters, MCP adapters, API server)
├── data/                        # Gitignored. Collections, sources, caches
│   ├── collections/             # Indexed collections (FAISS + BM25 indexes)
│   └── sources/                 # Raw source documents (confluence, jira, etc.)
├── docs/                        # Design docs, guides, plans
├── scripts/                     # Fetch/processing scripts (confluence, jira, etc.)
├── tests/                       # Pytest tests
└── huginn-*/                    # Private domain sub-repos (gitignored)
```

## Private sub-repos

Expect gitignored `huginn-*/` directories — these are private repos with their own `.git`, containing domain-specific collections, wikis, scripts, and credentials. See the "Advanced: Private Domain Collections" section in README.md for the pattern. Each may have its own CLAUDE.md with domain-specific instructions.

## Key entry points

- `knowledge_api_server.py` — HTTP API server
- `knowledge_api_mcp_adapter.py` — MCP server (single collection)
- `multi_collection_search_mcp_adapter.py` — MCP server (multi-collection)
- `files_collection_create_cmd_adapter.py` — Index local files into a collection
- `collection_update_cmd_adapter.py` — Update existing collection
- `collection_search_cmd_adapter.py` — CLI search

## Re-indexing a collection

Collections live in `data/collections/`. Source documents live in `data/sources/`. To re-index a collection after curating its source files:

```sh
.venv/bin/python files_collection_create_cmd_adapter.py \
  -collection <collection-name> \
  -basePath <source-path> \
  -excludePatterns '^\.excluded/.*' '^fetch_metadata\.json$'
```

**Escaping matters:** use single backslash in patterns (`^\.excluded/.*`), not double. Double backslashes produce broken regexes that silently index everything.

### Common collections

> **Private collection names stay out of this public repo.** The table below lists
> only collections whose names carry nothing private. A collection tied to an
> employer, customer, or person is configured through the gitignored
> `huginn-*/scripts/` routing files (`graph_routing.json`,
> `schedule_routing.json` — the latter's `labelCollections` key also feeds
> `scripts/backfill_indexing_runs.py`), never named here, in `docs/`, in
> docstrings, or in test comments. Use a neutral placeholder such as
> `notion-workspace` when an example needs a name.


| Collection | Source path | Exclude patterns |
|---|---|---|
| `melosys-confluence-v3` | `./data/sources/melosys-confluence` | `^\.excluded/.*` `^fetch_metadata\.json$` (+ a path-specific exclude — see manifest) |
| `jira-issues` | `./data/sources/jira-issues` | `^\.excluded/.*` |
| `nav-wiki` | `./<private-sub-repo-a>/wiki` | `index\.md` `log\.md` `CLAUDE\.md` `^\.obsidian/.*` `^\.claude/.*` |
| `wiki` | `./<private-sub-repo-b>/data/wiki` | `^index\.md$` `^log\.md$` `^CLAUDE\.md$` `^plans/.*` `^Clippings/.*` `^\..*` (dot-dirs: `.obsidian/`, `.smart-env/`, `.understand-anything/`) `^life/.*` `^trails\.json$` |
| `wiki-life` | `./<private-sub-repo-b>/data/wiki` | same, minus `^life/.*` — plus `includePatterns: ["^life/.*"]` |

> Exact `basePath`s are in each collection's `manifest.json` (private sub-repo names stay out of this file).
>
> The two wiki collections share a `basePath` and are **mutually exclusive**: `wiki` is the
> AI/tech corpus and excludes `^life/.*`; `wiki-life` includes only `^life/.*`. That exclude
> was missing until the 2026-08-16 lint, so every `life/` page was indexed into both and the
> AI corpus returned health/parenting hits. If a `life/` result ever shows up in a `wiki`
> search again, check this pattern first.

### Verify after re-indexing

Check `data/collections/<name>/manifest.json` — confirm `numberOfDocuments` matches expectations and `excludePatterns` show single backslashes in JSON (e.g. `"^\\.excluded/.*"`, not `"^\\\\.excluded/.*"`).

## Fetching a YouTube transcript

`GET /api/youtube/transcript/{video_id}` returns a video's transcript without
summarizing it — muninn's YouTube and Anthropic captures call it and run their own
model pass. Answer: `{video_id, transcript, char_count, timestamps}`.

```sh
curl "http://127.0.0.1:8321/api/youtube/transcript/<video_id>"
# {"video_id":"<video_id>","transcript":"This is a 3. It's ...","char_count":18430,"timestamps":false}

curl "http://127.0.0.1:8321/api/youtube/transcript/<video_id>?timestamps=1"
# {"video_id":"<video_id>","transcript":"### [00:00:00]\nThis is a 3. It's ...","char_count":18589,"timestamps":true}
```

(Both counts measured on one 19-minute video: 10 windows, +159 characters *for that
track* — 10 headings of `### [HH:MM:SS]\n` at 15 each, plus 9 of the joining spaces
widened to a blank line. It is not a general formula. The windowed form also
collapses whitespace runs and drops blank cues, neither of which the plain form
does, so a track whose cues carry double spaces or tabs comes out shorter than the
heading bytes alone predict. No transcript WORD is added or dropped; the character
count is not a conserved quantity.)

- **The default has no clock, deliberately.** `format_transcript_plain` joins the
  segments with spaces, and that is what every existing caller reads. This response
  is a cross-repo contract — muninn reads `transcript` out of it — so the default
  stays byte-identical; `timestamps` is an additive echo of the mode that was
  resolved, and the query parameter defaults to off.
- **`?timestamps=1` returns the WINDOWED form**: the segments collapsed into
  two-minute windows, each headed `### [HH:MM:SS]`
  (`format_transcript_windows`, `main/fetchers/youtube/youtube_transcript_downloader.py`).
  Boundaries are absolute (0, 120, 240 …), never relative to the first segment, so
  two fetches of one video window identically and a cue names one place.
- **A `###` heading, not a bare bracketed line, and 120 s, not 60** — the reasons
  live once, beside the code: `format_transcript_windows`'s docstring for the
  heading, `DEFAULT_WINDOW_SEC`'s comment for the width.
- Windows with no text are not emitted, each segment's whitespace runs (double
  spaces, tabs, line breaks) collapse to single spaces, and out-of-order or
  negative-start segments fold into their bucket rather than opening a second window
  with the same cue. The collapsing is a deliberate divergence from muninn's
  `parseVttCues` (`src/vimeo/vtt.ts`), which trims each of a cue's lines and joins
  them with one space: a line BREAK collapses on both sides, but a run *inside* a
  line survives there and is collapsed here.
- A video with no transcript is **422**, a segment with a `start` that `float()`
  cannot read is **422** (a `start` of some other shape entirely — a list, say — is
  a TypeError and a 500), and an empty or unparseable `timestamps` value is **422**
  — send the parameter only when you mean it (FastAPI's bool parsing:
  `1`/`true`/`yes`/`on` and their negatives). The windowing 422 is raised from a
  `try` around `format_transcript_windows` alone and catches `ValueError` only, so a
  failure in the download half is never dressed up as a windowing failure (today
  `download_transcript` catches everything itself and the route answers "No
  transcript available"; the narrow `try` keeps that true should that catch ever
  narrow, since a `requests` `JSONDecodeError` is a `ValueError` too).

## Reading a document's source file

`GET /api/document/{collection}/{doc_id}?raw=1` serves the source `.md` byte for
byte (`text/markdown; charset=utf-8`, plus `X-Huginn-Source-Path` carrying the
percent-encoded path relative to `reader.basePath`). The stored document JSON
carries only the CLEANED text — fenced code removed, images rewritten, a
breadcrumb prepended (`FilesDocumentConverter._clean_document_text`) — and the
source is not persisted beside it, so a caller that reads a document in order to
re-ingest it (muninn's capture re-run splits a summary at its `## Transcript`
heading and posts the transcript back) loses a little more of the file on every
pass without this.

```sh
curl "http://127.0.0.1:8321/api/document/x-articles/some-doc.md?raw=1"
```

- **`1` or `true` serves the source; `0`, `false` or an empty value serves the
  JSON; absent serves the JSON.** Anything else — `yes`, `on`, `2` — is a **400**
  naming the accepted values, and so is `?raw=1&raw=0` (every occurrence is read,
  not the last one). Falling through to the JSON form would answer a caller who
  asked for the source with the cleaned copy and no error: the silent loss this
  endpoint exists to prevent.
- **localFiles collections only** (400 otherwise): a query-based reader's
  documents have no file on disk.
- **One 404 for every id it will not serve**, detail `Document '<id>' is not
  available in collection '<c>'`: not indexed, indexed but gone from disk,
  excluded, traversing, symlinked and NUL-bearing all answer identically,
  differing only in the id echoed back. That holds because of the ORDER —
  index membership is checked FIRST, before the path is resolved and before it
  is stat'ed, so no id-dependent step touches the disk for something the
  collection does not own. The delete route resolves first and keeps its own,
  more specific 404: it is an operator action on a named file. Any wording (or
  status) that separated these makes an unauthenticated GET an existence oracle
  for anything under `reader.basePath` — a wiki's basePath is a live git repo
  root, so `.git/config` answering differently from `.git/nope` reports what is
  on the disk of a tree the collection does not own.
- The one **400** an id can still draw is an INDEXED document that is itself a
  symlink: the containment guard refuses to serve another document's bytes under
  this id. It distinguishes nothing — membership already answered. A trailing
  slash is normalized (`talk.md/` reads `talk.md`) for the JSON form as well as
  the raw one, matching the delete route.
- Response headers: `X-Huginn-Source-Path` (percent-encoded) and
  `X-Content-Type-Options: nosniff`. The encoding is **not** a response-splitting
  guard: Starlette does not reject CR/LF in a header value (its `Response`
  carries the bytes verbatim), but h11 — which uvicorn writes through — does,
  by refusing the value and dropping the connection, so a caller gets nothing
  rather than injected headers. What `quote()` buys is that a non-latin-1 name
  (`łódź.md`) does not raise at `Response` construction and a CR/LF-bearing one
  does not become a dropped connection. Both measured in
  `tests/test_document_raw_read.py`, which also measures the reader's own
  asymmetry: its `.*` include pattern never matches `\n`, so an LF-bearing
  name is never indexed, but it does match `\r`, so a CR-only name is indexed
  and is the case the encoder exists for.
- Errors carry no server path: the unreadable-source 500, the two shared
  helpers' 500s (unreadable manifest, unreadable index mapping) and the basePath
  400 all name only the collection or the document, and log the exception. Those
  helpers are shared with the delete route, so both routes gained this.
- Pure read — nothing moves, nothing reindexes.

## Deleting a document

`DELETE /api/document/{collection}/{doc_id}` (localFiles collections only) removes a
junk document — smoke-test residue, a bad capture — from a collection.

```sh
curl -X DELETE "http://127.0.0.1:8321/api/document/x-articles/some-doc.md"
# {"status":"deleted","collection":"x-articles","doc_id":"some-doc.md",
#  "movedTo":"data/deleted/x-articles/some-doc.md",
#  "reindex":{"x-articles":"started"},
#  "pollUrls":{"x-articles":"/api/collections/x-articles/update-status"}}
```

- **It deletes the SOURCE, not the derived JSON.** The listed document under
  `data/collections/<name>/documents/` is regenerated from the source markdown under
  the manifest's `reader.basePath`; deleting it leaves the index entry behind with a
  dangling `documentPath`. Removing the source is what sticks — the update's orphan
  pruning (`__prune_orphaned_documents`) then drops the index entries *and* the
  derived JSON. Never hand-edit `index_document_mapping.json`.
- **Soft delete.** The source is MOVED to `data/deleted/<collection>/<doc_id>`
  (`HUGINN_DELETED_DIR` overrides the root; `data/` is gitignored, so this is the only
  undo there is). A name collision is disambiguated (`x.1.md`), never overwritten.
  Move it back and reindex to restore.
- **Outside `basePath`, deliberately** — not a `.excluded/` folder inside it. Exclusion
  is purely `excludePatterns`, and none of the summary collections declare one; with
  `includePatterns: [".*"]` a file moved inside the tree is simply re-indexed under a
  new id. Moving out needs no manifest edit. The endpoint 400s if the deleted-dir
  resolves inside `basePath`.
- **Only real documents of the collection.** The doc id must be present in the
  collection's `reverse_index_document_mapping.json`, else **404** — `basePath` is not
  the collection. Several wikis' `basePath` is a live git repo root whose reader excludes
  most of what lives there (`CLAUDE.md`, `index.md`, dot-dirs) and skips `.git/` outright;
  without this check the endpoint would move those out of a real repository.
- **All collections sharing the `basePath` are reindexed**, not just the named one —
  `wiki` + `wiki-life`, the `nav-wiki*` family, `jira-issues` + baseline.
  Otherwise the siblings keep serving the deleted doc from a dangling index entry. `reindex` is therefore a **map** `{collection: status}` (named
  one first), and `pollUrls` a map for the `started` ones.
- **Not synchronous.** The move is immediate; the doc leaves search and the document
  listing only after the background update finishes — poll the collection's entry in
  `pollUrls`. A collection whose update was already running reports
  `skipped_already_running` and gets **no** `pollUrl` (the in-flight run's status would
  read `succeeded` without ever having seen this delete): the move still happened, and
  the caller must POST `/api/collections/{name}/update` for it later. It is never queued
  behind the running update, which may already be past its own enumeration step.
- **Last document of a collection is a no-op in the index.** `__prune_orphaned_documents`
  deliberately refuses to prune when the reader enumerates zero documents (a transient FS
  error or a mistyped pattern would otherwise wipe the whole index). So deleting a
  collection's *final* document moves the source and returns 200, but the index entry
  survives. Recreate the collection instead.
- **400s** (before anything moves) for a non-`localFiles` reader — query-based readers
  cannot enumerate their ids, so pruning never fires for them — an unresolvable
  `basePath`, or an unusable doc id: escaping `basePath` (realpath containment guard, so
  `../` and out-pointing symlinks both fail), being *itself* a symlink even when its
  target is inside (realpath would move the target and orphan the link), or containing an
  embedded NUL (`%00`). **404** for an unknown collection, a missing source file, or a
  file that is not an indexed document of the collection. A trailing slash in the id is
  normalized away.
- A relative `basePath` (e.g. x-articles' `./data/sources/x-articles`) resolves against
  the **server's CWD**, same as `FilesDocumentReader` and the update factory read it.
- CORS is unchanged (`GET`/`POST` only) — the endpoint is intended to be called
  server-side; a muninn proxy for it lands separately, and it is not meant for the
  browser extension.

## Build-time people aliasing (privacy)

Some collections index documents full of real colleagues' names. Those
collections must be copyable to another machine, so people are **aliased at
index build time**, inside `FilesDocumentConverter.convert()` — the built
collection under `data/collections/` never contains a real name, and the reverse
map stays local.

- `main/privacy/alias_registry.py` compiles the map into one regex pass:
  mapped people → their alias (`dev-06`), unmapped people → `[~ukjent-person]`,
  role nouns / test users / countries → left alone, `[A-Za-z]\d{6}` idents (bare
  or wrapped as `[~Q000124]`) → `[~person]`. A second pass turns any leftover
  dotted handle into `@person`, and in a dotted email *local part* the local part
  becomes `person` (`ola.nordmann@nav.no` → `person@nav.no`). `id` and `url` are
  never rewritten — they are the join keys to the source file and the index
  mapping. A **third** pass rewrites `/Users/<name>/` to `/Users/<user>/`: the
  account name in a macOS home path is a person, arriving through pasted stack
  traces and shell transcripts, and it is the one person the map is least likely
  to list because they are the operator rather than a document author. Every
  fingerprint check 10 found on the live collections was this shape. It needs
  the trailing `/` (`/Users/` at end of line has nothing to bound the segment
  against) and refuses a preceding word character, so `s3://bucket/Users/x` is
  untouched — check 10 keeps failing on the forms this deliberately leaves.
- **What that second pass leaves alone**, because the corpora are code-heavy:
  `@v1.2.3` versions; package paths under a known root (`@org.`, `@jakarta.`,
  `@kotlin.`, `@android.`, `@net.`, …); **code annotations**, i.e. a lowercase
  root plus a CamelCase segment (`@lombok.Setter`, `@dagger.Provides` — the
  annotation vocabulary is open-ended, so a root list alone cannot keep up); and
  hosts, decided by an **explicit** last-label list (TLDs plus `internal`,
  `local`, `test`, `dev`, `localhost`). The email rule additionally requires a
  real domain after the `@`, so Python's matmul (`np.eye@vec`, `A.T@B`) is not
  read as an address. There is deliberately no "short last segment looks like a
  TLD" heuristic: Norwegian surnames are short, and `@ola.berg` / `@kari.moe` /
  `@per.aas` survived into the built collection under it. The cost of the
  explicit list is that a Capitalized.Capitalized handle with no known root is a
  person, so `@Abac.Attr`-style shorthand redacts to `@person`.
- Multi-token variants match across a whitespace run **spanning at most one
  newline** (a blank line is a paragraph break, not a wrapped name) or `%20`, and
  their boundaries also accept `%2C`/`%20`/`%40`, so a name percent-encoded in a
  URL query string still matches. Bare single-token variants additionally block a
  preceding `.`, so a mononym cannot be welded onto a surviving dotted path
  segment — but not a preceding `-`, which is punctuation far more often than it
  is a path.
- **The map is validated at compile time** and a bad one refuses to build
  (`PrivacyMapInvalid`, a `PrivacyMapMissing`): blank literals, zero entries, an
  entry variant that is a bare given name (a single all-alphabetic token —
  hyphenated compounds like `Nord-Hansen` are fine), two distinct literals
  sharing a casefold key (`Weiss`/`Weiß`, where one would silently take the
  other's replacement), schema drift. Two discovered maps are `ambiguous` rather
  than first-wins.
- **Scope** is `main/privacy/scope.json` (public collection names + public source
  dirs) plus an optional private `huginn-*/privacy/scope.json` for the paths that
  are not public — the same glob convention as `graph_routing.json`. Matching is
  by collection name **or** reader `basePath`, so sibling/backup collections
  sharing a `basePath` arm too; `scoped_base_paths()` additionally reads the
  reader `basePath` out of every in-scope collection's built `manifest.json`,
  because scope is declared in two places and they drift. Everything else gets
  `alias_registry=None` and behaves exactly as before.
- **Discovery resolves against the repo root, never the CWD.** Every
  `huginn-*/privacy/*` glob and every relative `basePath` in a scope file goes
  through `alias_registry.REPO_ROOT` (derived from `__file__`;
  `HUGINN_PRIVACY_ROOT` relocates it for subprocess tests, and it fails closed).
  They used to resolve against the process CWD, so from anywhere but the repo
  root the whole scope evaporated — and `tag_documents.py`'s external-backend
  guard, whose entire job is to refuse, silently permitted the hosted backend.
- **Fail closed.** An in-scope collection whose map (`huginn-*/privacy/aliases.json`)
  is missing raises `PrivacyMapMissing` *before* the create path removes the
  collection folder. A clone with no private sub-repos simply builds nothing
  in scope.
- The manifest gets a `privacy: {policy_version, map_version, aliasedAt}` stamp on
  the **create branch only** — it asserts the whole index was built aliased, which
  a windowed nightly update (which re-converts only recent documents) cannot
  promise. The update branch preserves whatever stamp is already there and never
  adds one; that stamp is also what re-arms aliasing even if the scope files drift.
- **Rebuilding:** `.venv/bin/python scripts/audit/rebuild_aliased.py --collection
  <name>` builds into `<name>-aliased` (the create path deletes the target folder
  first, so never build in place), reusing the existing manifest's reader, indexers
  and contextual-prefix model, and passing the create adapter a `--contextual-cache`
  pointing at the REAL collection's cache. The build refuses to finish unless the
  new manifest's privacy stamp matches the current map/policy version and its
  reader block reproduces the source's. `--swap` re-checks the stamp, parks the
  live one under `data/prealias/<name>-<date>` (**outside** `data/collections/`, so
  no server glob serves it) and reloads the server — a failed reload exits non-zero.
  - **The swap rewrites the mapping's `documentPath` prefixes**
    (`<name>-aliased/documents/…` → `<name>/documents/…`, temp file +
    `os.replace`) — *this* is the canonical write-up of the incident behind it.
    The swap renames the *directory* and nothing else repointed those paths, so
    `get_chunk_texts` read nothing, the cross-encoder scored empty strings as
    uniform noise and the confidence filter dropped every result: perfect
    retrieval, empty answers, no error anywhere. All three live collections
    shipped that way for weeks, past a clean gate at every scan. (Everywhere
    else — `rebuild_aliased.py`, check 12, `query_privacy.py` — points here.)
  - **Order: rename → rewrite → verify → reload.** The rewrite happens at SWAP
    time, after the rename, never at build time: until the directory is `<name>`,
    `<name>-aliased/documents/…` is the correct answer, and a temp collection
    served or scanned in place has to read its own aliased documents. The build
    therefore leaves a collection that names *itself* in both the manifest and
    every `documentPath` — so a refused build cannot leave a directory whose
    manifest claims to be another collection, which is exactly what check 12
    now fails on. `--swap` refuses **before** renaming if there is no
    `indexes/index_document_mapping.json` to repoint (after the rename there is
    no live collection to fall back to), and after the rewrite re-derives the
    stale set rather than trusting it: **any** `indexes/` JSON still spelling
    the temp name is a non-zero exit naming the parked copy. The mapping is the
    only built artifact holding the collection name — the reverse mapping is
    keyed by document id, `index_info.json` is a counter, and the manifest's
    `collectionName` is rewritten in the same step.
- **The distribution gate** is `main/privacy/index_scan.py`, driven by
  `.venv/bin/python scripts/audit/scan_index.py --collection <name>` (add
  `--compare <name>` for the pre-alias twin invariants, `--collections-dir` for a
  staged copy or an untarred package, `--map` to pin the map). *This script was
  called `verify_aliased_collection.py` until the checks were promoted into
  `main/privacy/` so the packager could call them as a library; the flags are
  unchanged.* It decodes JSON rather than grepping bytes, checks the BM25 token
  list separately — a byte-grep of the pickle finds nothing while both name
  tokens sit adjacent in `corpus_tokens` — and scans **every** file under the
  collection dir, failing on a `.bak` or an unrecognised binary rather than
  skipping it. With `--compare` it also asserts `numberOfDocuments` /
  `numberOfChunks` equal the twin's (`--allow-count-drift` downgrades that to a
  warning; a count the twin's manifest does not record at all is skipped).
  Everything printed and everything in `--json-report` is a shape or a count;
  `--candidates-out` is the one output with real text in it. Passed bare it goes
  to `data/privacy/scan_candidates_<collection>.json` (`data/` is gitignored
  wholesale); an explicit path is refused unless `git check-ignore` already
  covers it.
  - A file the scan cannot read — a truncated `documents/*.json`, an
    undecodable binary, an unreadable manifest — is a check-8 failure naming the
    **directory** and the reason, never a traceback and never the filename: a
    file under `documents/` is named after its document id, ids are never
    aliased (that is what check 7 is for), and this detail goes into
    `--json-report`. The scan can only certify what it has read. So is
    **any symlink** anywhere under the collection dir, file or directory, and
    the walk never follows one.
  - **Check 9, capitalised-bigram candidates, is the one that finds people the
    map never knew** — every other check works *from* the map and is blind to
    them. A `Capitalised Capitalised(+)` run is **retained** as a candidate when
    its first token is a plausible given name (public `main/privacy/given_names.txt`
    ∪ the private map's given names and `bare_given_name_residual`, unioned at
    runtime), then `non_person_labels` and a reviewed allow-list
    (`huginn-*/privacy/non_person_bigrams.json`, gitignored) are subtracted.
    **Retention, not subtraction** — a filter that drops "things that look like
    names" removes exactly the target category. EVERY adjacent pair of a
    capitalised run is evaluated, not just the head pair (a name behind an
    acronym, a heading word or another name was invisible: recall against the
    map's own names went 0.53 → 0.76 on the public gazetteer alone); the initial
    capital is `str.isupper()` rather than `[A-ZÆØÅ]`; a hyphenated given name is
    probed part by part; a dot may precede the pair and one newline may sit
    inside it. The union of gazetteer + map given names has its own floor
    (`MIN_GAZETTEER_ENTRIES`), because a truncated gazetteer retains nothing and
    "no candidates" is what a clean collection looks like.
    The public gazetteer must never grow corpus-specific names. Four structural
    tests hold it: one alphabetic token per line, sorted and duplicate-free, no
    two lines concatenating into a mapped full name **whose second token is a
    surname in the map** (a two-token literal is not automatically `First Last`
    — the wider rule deleted ten ordinary given names for Norwegian double given
    names, and only three of the ten were unioned back in from the map, so seven
    `<given> <surname>` pairs went undetectable), and a carve-out narrowed to
    the map's GIVEN-name set plus a capped, runtime-derived set of
    given-name/surname overlaps — the old carve-out exempted every mononym and
    bare surname the map knew (see the comment there for why a list of common
    names with holes in it is a *reverse* fingerprint).
  - **Checks 10 and 11** are new categories rather than map lookups: distributor
    fingerprints (an absolute `/Users/` path or a `.bak` reference anywhere in
    the unit — this found another person's macOS username in a pasted stack
    trace) and `main/privacy/sensitivity_scanner.py`. The sensitivity categories
    that BLOCK are the ones measured precise enough to block on AND about
    something that must not leave the machine: fødselsnummer, bankkonto,
    credential, ident, dotted handle. Email, plaintext-password patterns, phone
    numbers **and organisasjonsnummer** are reported and do not fail the gate —
    an organisation number identifies a company in a public register, is not
    personal data, is legitimate content in an issue about an employer, and is
    the category that fires most. Anchoring is what makes that affordable: 23
    findings across the three collections, against 334 for the same detectors
    without the keyword anchors and leading-digit rules
    (`benchmarks/pii/RESULTS.md`, whose §2 is now a reproducible bench). The new
    categories are **never** wired into `PiiSanitizer.sanitize` — that is the
    live Jira ingest write path, where a false positive mangles a stored
    document irreversibly.
  - **Check 12** is the only one that walks the *join* rather than the content:
    every `documentPath` in `index_document_mapping.json` must start with
    `<directory name>/documents/` and resolve to a file that exists. Every other
    check reads `documents/*.json` directly and is structurally blind to an index
    that no longer points at them — which is why the swap bug above passed a
    clean gate at every scan for weeks. Its detail carries the offending path
    *prefix* (a collection directory name) and counts, never a path: a document
    filename is a document id, and ids are never aliased; a path with no `/` in
    it is reported as `(unrecognised)` rather than by its filename. On PASS it
    says how many chunks resolved and under which prefix.
    - **It keys off the DIRECTORY name, and requires `manifest.collectionName`
      to equal it.** The searcher resolves `documentPath` against the
      collections dir and `KnowledgeStore` loads a collection by its directory
      name, so keying off `collectionName` made the check self-consistent
      instead of true: a directory renamed or copied under another name (a
      backup, a scratch copy) agrees with its own manifest and serves nothing.
      Four backup directories on this machine fail on that mismatch, correctly.
      The untar path is unaffected — a package unpacks to
      `data/collections/<name>/`, which is the name its mapping already spells.
    - **An empty mapping FAILS.** Every other check reads the documents
      directly, so an index that maps nothing passes all of them, and a check-12
      that only iterated the mapping passed vacuously too. A `documentPath` of
      `null` is a failure, not a traceback.
  - Bare given names standing alone stay out of scope (the map's
    `bare_given_name_residual`, a documented campaign decision).
- **Packaging is the only hand-off path.** `.venv/bin/python
  scripts/audit/package_collection.py --collection <name> [--out dir]
  [--compare <twin>] [--allow-count-drift] [--force]` runs the scan and writes
  `<name>-<date>-map<map_version>-policy<policy_version>.tar.gz` **only** when
  every check passes; a failure prints the report, writes nothing and exits
  non-zero. The date alone made two tarballs built the same day from different
  maps indistinguishable, and an existing file of the same name is a refusal
  unless `--force`. It takes the same flags as the CLI so it certifies the same
  check set, and refuses outright for a collection out of privacy scope or
  without a manifest `privacy` stamp. It also consults the **local sensitivity
  sweep** (subsection below): a report with unknown persons, or one older than
  the collection's last rebuild, refuses; no report at all only warns. Copying
  the collection directory by hand is not a supported hand-off. Four guarantees,
  each of which was missing:
  - **atomic** — built under a temp name in the destination directory and
    `os.replace`d into place. A half-written `.tar.gz` has the name of a
    certified package and the contents of an interrupted one;
  - **exactly what was scanned** — the member list comes from the report
    (`ScanReport.scanned_members`), not a second walk, and every member's size
    and mtime is re-checked immediately before the tar. A file that appeared or
    changed in that window is a `REFUSED:` line, because it would otherwise be
    tarred without having been read;
  - **no builder identity** — `uid`/`gid`/`uname`/`gname` are zeroed on every
    member, and the **gzip** member is opened by hand with `filename=""`,
    `mtime=0` rather than through `tarfile.open(path, "w:gz")`, which writes the
    path it is currently writing (`.<name>.tar.gz.tmp-<pid>`, i.e. the builder's
    process id) into the FNAME header. `tar -tvf` does not show it; `gzip -l`
    does. Same class of fingerprint as the absolute `/Users/` path check 10
    looks for, just in the header instead of the content — and zeroing MTIME
    also makes two packages of the same input compare byte for byte;
  - **a legible stamp** — `PACKAGE-STAMP.json` carries collection, scan date,
    policy/map version, document and file counts, `allowlistSha256` and
    `gazetteerSha256` (a tarball certified against a longer allow-list was
    certified against a weaker gate), and `scanChecks` as
    `{check: {passed, count, ran}}` for **every known check**. `ran: false` is
    what a run without `--compare` reports for checks 3b and 5; a stamp that
    simply omitted them read exactly like one where they had passed.
- **`scripts/tagging/tag_documents.py` refuses an external backend on a scoped
  tree.** It reads RAW source markdown and defaults to `--backend claude-cli`,
  which ships an excerpt of every file off the machine. When `--source` resolves
  inside an in-scope basePath (`alias_registry.path_in_scope`, realpath
  containment, repo-root-relative, including the basePaths read out of in-scope
  collections' manifests) and the backend is not `ollama`, it aborts before
  opening a single file. Only this script: the two graph extractors read the same
  trees but are deterministic and local.
- **`scripts/knowledge_graph/extract_jira_graph.py` gates its own WRITE.** It is
  the one graph step that reads a raw source tree rather than a built
  collection's aliased `documents/`, and it writes into a repo. Repointing
  `--source` at `documents/` was measured and rejected: `parent` does not survive
  the build, so 718 of 2373 issues (30 %) lose their subtask edge, and the
  `.excluded/` stub enrichment goes with it. So `gate_output` runs the produced
  graph through `index_scan.blocking_forms_in_payload` — the same needles, the
  same per-shape boundaries, the same NUL join as check 1, never a re-derived
  boundary — and exits **3** without writing when a blocking form survives; the
  previous graph file is untouched, and the message carries shapes, never a name.
  - **Every blocking category, not only check 1.** A graph committed to a repo
    is a distribution surface, so checks 3, 4, 10 and 11's blocking set (NAV
    idents, dotted handles, distributor fingerprints, fødselsnummer, bankkonto,
    credential) ride along with the mapped-person needles; check 1 alone let an
    ident or a bank account in an issue title straight through the one free-text
    field this gate protects. Advisory categories stay advisory — an
    organisasjonsnummer identifies a company in a public register.
  - **Exit 3, not 2.** `argparse` exits 2 on any usage error and so can `uv`, so
    a mistyped flag would otherwise be reported by the caller as a privacy
    incident that never happened.
  - Armed by `path_in_scope(--source)`, so a clone with no NAV source tree is
    byte-identical to before it existed; in scope with a missing, ambiguous,
    sub-floor, schema-drifted or unreadable map it refuses. Latent, not a
    repair: the extractor copies only structural frontmatter, and on 2026-08-25
    the whole corpus measured **0** hits in every one of those categories — a
    guard on a path that is clean today is cheap, the same guard after a leak is
    a rebuild. The jira daily runs it in a **non-fatal** `graph` phase, so a
    refusal degrades the run on the dashboard instead of scrolling past in a
    log. The two paths that used to print an error and exit 0 (missing source
    dir, unresolvable output route) now exit 1, because a phase cannot report
    `succeeded` for a graph that was never written.
- **Derived caches carry pre-alias text.**
  `.venv/bin/python scripts/audit/purge_prealias_caches.py` retires them (LLM graph
  caches deleted, dormant contextual caches renamed to `.pre-alias.bak`). The
  extractor's own policy check only discards a stale cache **in memory** — the file
  keeps the pre-alias extractions until this script removes it. The contextual cache
  of an actively-prefixed collection is kept on purpose: the pipeline invalidates
  exactly the documents aliasing changed (`ContextualCache.invalidate_doc`), instead
  of re-prefixing every chunk.
- **Query seam** (`main/privacy/query_privacy.py`). An aliased index cannot be
  searched by name, and a typed name must not come back out, so the query is
  rewritten with the **same** substituter — `dealias_query(q, registry)`, which is
  `registry.apply` and therefore idempotent. `KnowledgeStore` resolves one
  registry per served collection at load and at `POST
  /api/collections/{name}/reload` (`store.get_searchers_and_registries` hands
  the searchers and the registries back from **one** lock hold, so a reload
  cannot pair a rebuilt searcher with the previous registry); a missing map here
  **logs one error and serves the collection unaliased for querying** — the index
  on disk is already clean, and only *indexing* may fail closed. A collection
  whose manifest stamp names a different `map_version` than the map on disk logs
  one WARNING: queries de-alias with today's map, the index holds yesterday's.
  - Rewritten **per collection**, inside `search_pipeline.search_and_shape`, so a
    mixed request searches an aliased collection in alias space and an
    out-of-scope one in name space (the common case: `/api/search` with no
    `collection` hits all 30+).
  - **`title_boost_query` is name space for every collection.** Document
    filenames are never aliased (an id is a join key), so an alias token cannot
    legitimately match a title — but `apply_title_boost` tokenises with `\w+`,
    so `dev-01` contributes the token `01` and boosts every `…-01-…` filename in
    the collection.
  - If **any served** collection is armed — not just a targeted one — the
    request's *shared* text (trace `query.raw`, the query log, `augment_query`,
    `retryHints`, `corrective.queriesTried`) is the de-aliased one. Scoping a
    request to an out-of-scope collection does not make the typed name safe to
    log. The same holds for the MCP seam (`mcp_search_tool.build_search_tool_fn`
    takes both this collection's registry and the `shared_registry` across all
    served ones); both transports share one preamble,
    `query_privacy.prepare_aliased_request`.
  - **The twins.** Out-of-scope collections get the raw query plus the
    expansion terms *before* de-aliasing (`augment_query` returns both lists) —
    not the alias-space suffix, and not conditional on the query itself having
    changed, because the graph alone can introduce an alias token into a clean
    query. The corrective rescue query has no typed twin (it is derived from the
    hints), so it is mapped back through the map's own names
    (`AliasRegistry.to_names`). An out-of-scope index never receives an alias
    token on either leg.
  - **The knowledge graph is a pre-alias artifact** — its `*_llm_graph.json`
    files were extracted before the corpus was aliased, so node labels, ids
    (`entity:<name>`), expansion terms and entity contexts still spell people by
    name, and they reach `retryHints.relatedTerms`, `graph_answer`,
    `graph_context` and the trace's expansion. Measured on the 10-probe sweep:
    19 graph-contributed strings still spelled a mapped person before this seam
    and 0 after (per-probe table in PR #117). So `GraphSearchAugmenter`
    takes the same registry (`alias_registry=`) and every string it contributes
    is de-aliased — the trace's entity ids included, while the lookup keeps
    using the raw ones. A request that touches no aliased collection passes
    `None` and is byte-identical to before.
  - **Two term classes are dropped, not de-aliased**: the redaction tokens
    (`[~ukjent-person]`, `[~person]`, `@person`) and any term equal to a bare
    given name of a mapped entry (`AliasRegistry.given_names`). Bare given names
    are deliberately never substituted, so one surfacing in `relatedTerms`
    beside its own alias re-pairs the two.
  - **Other callers of the seam**: `collection_search_cmd_adapter.py` (CLI) and
    `routes/ingest.py::_find_similar_documents` — the ingest similarity query is
    document text, which carries names as readily as a typed query does.
  - **An alias query needs nothing else.** `fag-01` reranks and scores normally
    (measured live on the repaired indexes: 5 results, best 0.958). The "the
    cross-encoder scores every candidate as uniform noise" reading was a
    *symptom* of the swap bug above — `get_chunk_texts` was reading nothing, so
    the CE was scoring empty strings. The hot path is unchanged by this seam,
    with one honest caveat: the reranker-skip decision
    (`_should_skip_reranker`) reads the word count and langdetect's verdict on
    the text a collection is actually searched with, which can differ from the
    typed query. Several collections are scored together or not at all, so one
    collection whose text is skipped leaves the whole answer unscored.

### Local sensitivity sweep

The **second opinion** on a built collection: the gate proves no *listed* name
survived; the sweep asks a local model who is named that the map never heard of.
Reasoning is in the docstrings of `main/privacy/sensitivity_sweep.py` and its CLI
`scripts/audit/sensitivity_sweep.py` (`--baseline` = all documents, default =
the changed ones, `--limit N` = a priced sample).

- **Local by requirement** — transport is `main/utils/ollama_cli.py`, no
  `--backend` flag, `--model` defaults to `ollama_cli.DEFAULT_MODEL`. The graph
  extractor and contextual-prefix backend pin their own: those caches are keyed
  by doc id, not model, so a swap yields a hybrid artifact.
- **The model does not judge.** Answers are filtered deterministically (verbatim
  containment, aliases, redaction tokens, `non_person_labels`, reviewed bigrams)
  into `alias`/`mapped_residual`/`role`/`unknown_person`; only the last blocks.
  Cache `data/state/sensitivity/<collection>.json` keys on text + policy + model
  + map version + allow-list sha; unread window = uncached, cached unknowns keep
  their strings.
- **An unreadable answer is not an empty one.** `parse_references` returns `[]`
  only for an answer the model gave; anything it cannot read is `None`, which
  counts as a parse failure, leaves the document uncached and — past
  `MAX_PARSE_FAILURE_RATIO` (0.2) of the run's windows — makes the verdict
  INCONCLUSIVE (exit stays 0; the ledger row and the packaging gate carry the
  degradation). The parser reads an answer from four places: the reply itself,
  the reply with its reasoning removed, a fenced block in it, a top-level object
  in it. The embedded two must be an `{"references": …}` OBJECT — a bare list in
  prose is a footnote or the prompt's own list of kinds — and drift or two
  disagreeing answers fail the reply rather than being resolved by position.
  Refusing costs one re-ask; reading "no one is named here" out of a reply that
  did not say it is a clean, cached, wrong verdict. One limit is declared and
  tested: a name that appears only in the model's PROSE, beside one
  answer-shaped object, is not caught (huginn #132).
- **Report** — gitignored, the only output with real strings:
  `sweep_<collection>_<date>_<mode>[-limitN].json` under a private sub-repo's
  `privacy/` else `data/privacy/`; stdout is counts and shapes. Exit `0` clean,
  `2` an unknown person survived, `1` no collection / no map / no Ollama.
- **Packaging gate** (`sweep_gate`, `--sweep-reports` to relocate):
  `unknownCount > 0` refuses; what only makes a *clean* verdict unreliable warns
  — no report, a limited/partial one, unreadable answers, a different
  map/policy/model, a moved `lastModifiedDocumentTime` (not `updatedTime`,
  which a no-op reindex bumps).
- **Ledger** key `sensitivity-audit`, one fatal `sweep` phase, `variant`
  `rebuild` for `--baseline`, swept collection in `detail.collection`. Per the
  routing convention a helper-wired daily script may add a non-fatal
  `sensitivity` phase after its reindex — every daily whose collection is in
  privacy scope now does. **Non-fatal is the whole point**: exit 2 (an unknown
  person) must degrade the run so the dashboard shows it, while what actually
  blocks a hand-off is `package_collection.py` reading the same report; exit 1
  (Ollama unreachable) must never stop indexing. The phase measures only how
  long that job spent sweeping — the sweep writes its own run under its own key.
  A daily that adds the phase must **await** its reindex (poll
  `/update-status`) rather than fire-and-forget it, or the sweep reads the
  documents the reindex has not written yet and reports a clean window it never
  looked at.

## LLM entity extraction (knowledge graph)

Extract entities and relationships from a collection using a local Ollama model. Outputs a `*_llm_graph.json` used for query expansion and graph context enrichment at search time.

```sh
.venv/bin/python scripts/knowledge_graph/extract_entities_llm.py --collection <collection-name>
.venv/bin/python scripts/knowledge_graph/extract_entities_llm.py --collection <collection-name> --limit 20  # test run
```

- Requires Ollama running locally with `qwen3.6:35b-a3b-coding-nvfp4` (or pass `--model`)
- Incremental: uses a `.cache.json` file, safe to stop and resume. It is written as
  `{"policy_version": N, "map_version": M, "entries": {...}}` — an envelope, not a
  sentinel key beside the doc ids, because a doc id may itself start with `_`. For a
  collection the privacy registry arms, a cache under a different (or absent) policy
  or map version is discarded **in memory** rather than replaying extractions that
  spell someone the documents no longer do; deleting the file is
  `purge_prealias_caches.py`'s job. The map version is the manifest's
  `privacy.map_version` — the map the documents were BUILT with — and the map on
  disk only when the manifest has no stamp: a map bumped before the rebuild would
  otherwise stamp extractions of not-yet-rebuilt documents with the new version and
  replay them after it. Out-of-scope collections load their legacy flat cache
  unchanged.
- Output routing (no private collection names live in this public repo):
  1. `--output <path>` always wins.
  2. Else a `graph_routing.json` in one of the private sub-repo dirs (`huginn-*/scripts/knowledge_graph/`) or `./scripts/knowledge_graph/`. Each routing file either lists owned collections (`{"collections": [...]}`) or is the catch-all (`{"default": true}`). A listed collection writes into that file's dir; unlisted collections go to the `default` dir. Two files listing the same collection (or, for an unlisted one, two `default` files) is a refusal, not first-wins: a git worktree of a sub-repo carries a copy of its routing file and sorts before it, and first-wins once moved a nightly's output and its extraction cache into the worktree. `extract_entities_llm.py` exits 1 on a routing refusal.
  3. Else the run fails and asks for `--output`.
- The output graph is stamped with a `source_stamp` (`collection`, `document_count` from the manifest's `numberOfDocuments`, `last_modified_document_time` from `lastModifiedDocumentTime` — chosen because `updatedTime` moves on every reindex run, even no-ops). A `--limit` run stamps the truncated count so partial graphs report stale. At load time the server compares the stamp against the collection's current `manifest.json` and logs a warning on divergence — a staleness signal, nothing rebuilds. Old unstamped graphs load unchanged.
- `extract_jira_graph.py` routes its `jira_graph.json` output the same way, keyed by the `--source` directory name — and **gates that write** when the source tree is in privacy scope (see "Build-time people aliasing").
- The API server auto-loads all `*_llm_graph.json` files from those paths at startup
- See `docs/graph-enhanced-rag.html` for full architecture documentation

## Building the serve image

A serve-only image (search API, both models, packaged collections) is built
from a **staging folder**, never from the repo root, because the root on a
build machine can hold private sub-repos, raw sources and archives of `data/`.

```sh
.venv/bin/python scripts/container/image_build.py --commit <sha> \
  --package data/packages/<a>.tar.gz [--package ...] \
  --platform linux/arm64 --tag huginn-serve:<tag> [--no-cache]
```

- **Staging** (`$TMPDIR/huginn-image-<sha>-*`, deleted after the build):
  `src/` is `git archive <sha>`, `collections/` the tarballs unpacked with each
  `PACKAGE-STAMP.json` relocated into its collection. Every staged file must be
  a blob of the commit or a tarball member with the same hash, or nothing
  builds. A stamp passes when `sensitivitySweep.status` is `pass` and every
  check with `ran: true` passed.
- **`.dockerignore` is an allowlist that makes a hand-run build fail**: it
  re-includes only `Dockerfile` and `requirements/`, so `docker build .` has no
  `src/` or `collections/`. `.gitattributes` keeps it out of `git archive`.
  Never re-include `scripts/` (gitignored graph JSON lives there) or `data/`.
- **Dependencies** come from `requirements/serve.txt`, compiled with hashes from
  `serve.in` (the public list minus `unstructured`, `playwright`, `yt-dlp`) and
  `pins.txt`; one file serves x86_64 and aarch64. Recompile with
  `uv pip compile requirements/serve.in -c requirements/pins.txt --python-version 3.12 --python-platform x86_64-manylinux_2_28 --torch-backend cpu --generate-hashes -o requirements/serve.txt`.
  Run it from the repo root: it also reads the `[tool.uv] constraint-dependencies`
  floors in `pyproject.toml` (the `-c (workspace)` annotations), so recompile when
  a floor changes. For the same reason, `uv pip install --require-hashes -r
  serve.txt` fails on those `>=` floors when run anywhere inside the repo (uv finds
  `pyproject.toml` in a parent directory); run it from a directory outside the
  repo, as the Dockerfile does (working directory `/`).
  The build log must show only `torch` from `*.pytorch.org` (uv resolves at
  `download.pytorch.org`, downloads from `download-r2.pytorch.org`); that check
  needs `--no-cache`, since a cached install step logs nothing.
- **Models** are the files `scripts/container/models.lock.json` lists, at its
  revisions (`fetch_models.py lock` refills the hashes from the Hub). The fetch
  writes `refs/main`, because a download by sha writes none and huginn loads
  both models by name under `HF_HUB_OFFLINE=1`.
- **`scripts/container/image_check.py`** runs after the build and before any
  push: name rules and whiteout refusal over every layer of `docker save`,
  provenance for `/app` (git tree, tarball member, or pinned model file — in
  every layer, not only the final filesystem), then `scan_index.py` over the
  collections read out of the image, then a non-blocking needle report.
  `site-packages` and the OS get the name and whiteout checks only (declared
  limit). Nothing it prints names a path under `documents/`.

## Development

- Python venv at `.venv/` — always use `.venv/bin/python` for entry points
- `uv` is also configured (`pyproject.toml` + `uv.lock`); `uv run <script>` works for ad-hoc scripts (e.g. the LLM extractor above)
- Tests: `.venv/bin/python -m pytest tests/`
- Detailed docs in `docs/` — check there for design decisions, architecture, and plans

## Indexing run ledger

Durable per-collection history of indexing runs, so a dashboard can show when each
job last ran, how long it took, and whether it failed. Backed by JSONL files at
`data/state/runs/<collection>.jsonl` (gitignored), written by
`main/runtime/indexing_run_ledger.py`.

- Read it over HTTP: `GET /api/indexing/jobs` — per collection returns `current`
  (live status + elapsed), `lastRun`, `history`, `medianDurationSeconds` split by
  variant, `schedule` (from the installed `~/Library/LaunchAgents/com.huginn.*.plist`),
  `nextRunAt`, and `loaded`. Rows are the union of ledger files and served
  collections; a collection this server does not serve appears with
  `loaded: false` rather than being hidden. The response is a pinned contract
  (the muninn dashboard couples to it): `lastRun` is the fixed `LAST_RUN_FIELDS`
  projection, never the raw folded record; `current` is the single running
  channel merging in-memory reindex state and ledger-side script runs
  (`source`: `reindex`/`script`/`both` — API-triggered reindexes report `both`
  because `try_begin_update` writes the ledger's opening partial); `nextRunAt`
  is UTC while the raw `schedule` dict stays launchd machine-local wall-clock,
  tagged `timezone: "local"`; the median window is fixed (`MEDIAN_WINDOW_RUNS`),
  independent of the `history` param.
- **Schedule routing:** `main/runtime/indexing_schedule.py` maps job → collections
  by script basename. That table is **empty in this public repo by design** —
  most of the scheduled collection names were never public and one is
  customer-adjacent, which `CLAUDE.local.md` bans outright. The names live in
  each private sub-repo's `scripts/schedule_routing.json`, discovered under
  `huginn-*/scripts/`, mirroring the `graph_routing.json` precedent. No routing
  file ⇒ `schedule: null`, the designed degradation. The same file's optional
  `labelCollections` key (marker label → collections) is read by
  `scripts/backfill_indexing_runs.py` for the same reason: labels whose
  collection this repo names publicly are compiled in, the rest route
  privately. An empty or blank entry there is ignored rather than allowed
  to clobber a public default. A plist whose
  `StartCalendarInterval` is 24 entries at one minute reports
  `{kind: "hourly"}` rather than the first entry's wall-clock time.
- Writers: `KnowledgeStore.__finish_update` (the API path) and
  `collection_update_cmd_adapter.py` (the CLI fallback). Both emit a `reindex`
  phase. `try_begin_update` also appends an *opening* partial, so a server
  restarted mid-reindex leaves a trace instead of nothing.
- **Script phases:** every shell job reports its own phases via
  `scripts/lib/indexing_run.sh` — `run_begin` / `run_variant` / `phase_begin` /
  `phase_end` / `run_end`. This is what makes the non-reindex work visible: the
  fetch-then-index jobs fold to a whole-job duration several times their
  reindex (one measured 110s against 19s), and the hourly feed job's
  fetch/score phases were previously outside any record at all. Each converted
  step is classified fatal or non-fatal explicitly — the scripts genuinely
  differ, and wrapping them mechanically would silently change which failures
  are fatal.
  `run_variant` reclassifies a run already in flight, for the hourly feed job:
  it only learns whether it is an incremental update or a full rebuild after cleanup
  reports what it deleted, and the two differ by an order of magnitude. The
  closing record outranks the opening partial's guess.
  `run_end` POSTs to `POST /api/indexing/runs`, falling back to
  `(cd "$PROJECT_DIR" && ./.venv/bin/python -m main.runtime.indexing_run_ledger
  append --file -)` when the API is down — `uv run python -m ...` where the
  checkout has no `.venv`. The fallback MUST run from `PROJECT_DIR` (the `-m`
  import resolves `main` from cwd, and launchd runs jobs from `/`); if
  `PROJECT_DIR` is unset it logs one line to **stderr** and writes nothing rather
  than losing the record silently. Never `>>` the JSONL from shell: macOS has no
  `flock(1)`, so a redirect cannot take the `LOCK_EX` every other writer holds.
  Three rules the helper exists to enforce, all of which otherwise abort an
  unattended job under `set -euo pipefail` — trading "no observability" for
  "no indexing", which is worse. `tests/test_indexing_run_helper.py` asserts all
  three, so read that before editing the helper:
  1. Every exported helper returns 0, and every call site adds `|| true`.
  2. `RUN_ID` is defaulted in the stub block; call sites use `${RUN_ID:-}`.
  3. `indexing_run.sh` **ends with an explicit `return 0`** — `.` exits with the
     status of the sourced file's last command, and neither the `&&`/`||` nor
     the `if/else` sourcing form fixes that.
  Everything the helper exports is **observational**, which is what makes the
  no-op stub guard sound. `poll_update_status` stays duplicated in each script
  on purpose: it is functional, so stubbing it to `:` would make a script treat
  every reindex as instantly complete.
- Phases carry a per-phase `startedAt` (all three writers: `__record_run`, the
  CLI adapter, and `phase_begin` in the shell helper — identical fixed-width UTC
  format, so lexicographic sort is chronological). The fold sorts phases by it;
  legacy phases without the field keep their arrival position — do not "fix"
  that fallback, a naive sort scrambles backfilled history.
- A run whose writer appended a `stage: "begin"` but never a matching
  `stage: "end"` folds to `running`, then `incomplete` past a threshold that is
  cadence-aware: the jobs endpoint derives `max(2 × schedule cadence, 2h)` per
  collection, falling back to the flat `INCOMPLETE_AFTER_SECONDS` (6h) when no
  schedule is known. The ledger itself never imports the schedule module — the
  caller passes `incomplete_after`; keep that layering.
- `POST /api/indexing/runs` bounds the request body (256 KiB, Content-Length
  check plus a bounded streamed read for chunked bodies). `load_schedules()` is
  cached on an mtime signature over the plists and routing files; it returns
  the shared cached dict — treat it as read-only.
- `POST /api/collections/{name}/reload` swaps in a rebuilt on-disk index
  without a server restart (404 for unserved collections; a failed reload keeps
  the previous searcher). The x-feed full rebuild uses it after building into a
  temp collection name and two-rename-swapping into place — the collection dir
  is no longer deleted in place, and the running server picks up the new index
  immediately.
- **`skipped` is not `succeeded`.** A reindex skipped because the API answered
  409 exits 0, and huginn writes no record at all on that path (`try_begin_update`
  returns False before the opening partial), so recording the phase as
  `succeeded` would assert an index freshness the run never delivered — every
  hour, for the hourly job where 409 is the likeliest outcome. Call sites pass
  the literal `skipped` to `phase_end`. It is deliberately NOT a degradation
  (another process is doing that exact work; alarming would train the reader to
  ignore `degraded`): neutral beside real work, `skipped` when every phase was,
  loses to any genuine failure, and excluded from `medianDurationSeconds`.
  A phase with no status at all degrades the run — absence of an outcome is not
  evidence of a good one.
- **Correlation:** `POST /api/collections/{name}/update` takes an optional body
  `{runId, job, trigger}`, and the CLI adapter takes `--run-id/--job/--trigger`.
  Records sharing a `runId` are folded at read time, which is how a wrapping
  script's tagging phase and huginn's reindex phase become one run. Passing no
  body is still valid and unchanged.
- `HUGINN_RUNS_DIR` overrides the ledger directory (the test suite points it at a
  tmp dir).
- Locking is load-bearing: take the flock on `<collection>.lock` BEFORE opening
  the JSONL, never cache the data fd. Compaction swaps the inode via `os.replace`,
  so an fd opened before the lock writes into an unlinked inode and the record is
  lost silently. `tests/test_indexing_run_ledger.py` has a test that fails if this
  ordering is inverted.

One-off backfill from the existing `logs/daily_*.log` files (already run; it is
idempotent, keyed on `runId`):

```sh
.venv/bin/python scripts/backfill_indexing_runs.py --dry-run   # summary only
.venv/bin/python scripts/backfill_indexing_runs.py
```

## Running the API server

Local dev uses a personal `start.sh` (gitignored) that launches `knowledge_api_server.py` with the user's full set of collections and `KNOWLEDGE_GRAPH_PATH` / `JIRA_GRAPH_PATH` env vars. It's the canonical record of which collections are live and which graph JSONs auto-load — see `start.sh.example` for the template. To run a slimmer subset manually:

```sh
uv run knowledge_api_server.py --collections <name> [<name> ...] --port 8321
```

- **`GET /ready`** is the readiness probe for a container: 503 unless every
  `--collections` entry is served with a non-zero chunk count. `/health` stays
  200 when a collection fails to load (the store logs and skips it), so it
  cannot gate a probe.
- **`HUGINN_RERANK=off`** skips constructing the cross-encoder in
  `KnowledgeStore.load_collections`, so its memory is never resident; a
  caller's `rerank=false` only skips scoring. Read once at load, before any
  model; unset or empty keeps reranking, and an unrecognised value stops
  startup. The CLI search path
  (`search_collection_factory.py`) does not read it.
