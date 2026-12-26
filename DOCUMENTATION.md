# bicardinal

bicardinal is a multimodal retrieval engine. You give it files (PDF, Word
documents, spreadsheets, images, audio, or plain text). It extracts their contents,
summarizes each piece, turns the summaries into vectors, and stores them in a
searchable index. You then run text queries and get back the most relevant
pieces of content across every file you added.

Every file is also kept as a readable document, its exact content with its
structure: a PDF's pages, a sheet's rows, a JSON file's own keys. You can read
any part of it by path, find lines by regular expression, or run a jq query
over it. A file can be added for reading only, without indexing, when its
content is clean enough to be read directly and needs no search by meaning.

The library handles the full path from raw bytes to search results, so you do
not write extraction, chunking, embedding, or indexing code yourself.

## Contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [Provider keys](#provider-keys)
- [Supported file types](#supported-file-types)
- [Core concepts](#core-concepts)
- [Quick start](#quick-start)
- [Use cases](#use-cases)
- [Reading documents](#reading-documents)
- [API reference](#api-reference)
  - [Bicardinal](#bicardinal-1)
  - [Collection](#collection)
  - [Config](#config)
  - [Result types](#result-types)
  - [Exceptions](#exceptions)
- [Dual encoding](#dual-encoding)
- [Behavior notes](#behavior-notes)

## How it works

When you add a file, bicardinal runs these steps:

1. Detect the file type from its bytes.
2. Extract text. PDFs go through optical character recognition, images go
   through a vision model that writes a description and transcribes any text,
   audio goes through speech transcription, and Word, spreadsheet and plain
   text files are read directly.
3. Split the extracted text into overlapping chunks sized by token count.
4. Generate a short description (summary) for each chunk.
5. Create a vector for each chunk by embedding its description.
6. Store the vectors in a vector index, and store the original chunk text and
   description alongside.
7. Keep the extracted content as the file's readable document, with the
   structure the chunks flatten away.

A file added with `index=False` stops after step 2: it is extracted and kept
as a readable document, and nothing is described, embedded or indexed.

One detail matters when reading results: the vector is built from the generated
description, not from the raw text. Search therefore matches the meaning of each
chunk. The original text is still kept and returned to you for display.

By default that vector comes only from the description. You can instead enable dual
encoding, which embeds both the raw text and the description and stores them together
so search can match either. See [Dual encoding](#dual-encoding).

Search reverses the path. Your query is embedded and compared against the stored
vectors. You get back the closest chunks, each with its file name, position,
original text, description, and a distance score.

Indexing and search are powered by brinicle, a vector search engine written in
C++. The storage and query paths run in native code, which keeps search fast
even as a collection grows.

## Installation

```bash
pip install bicardinal
```

Audio support needs an optional dependency and the system tool `ffmpeg`:

```bash
pip install "bicardinal[audio]"
```

bicardinal requires Python 3.12 or newer.

## Provider keys

bicardinal calls external services for some steps. Set the keys for the services
you use:

```bash
export OPENAI_API_KEY=sk-...
export MISTRAL_API_KEY=...
```

You can also pass keys directly to the constructor instead of using environment
variables (see [Bicardinal](#bicardinal-1)).

Which service is used for which step:

| Step | Service | Always needed |
| --- | --- | --- |
| Plain text, Word and spreadsheet extraction | None, runs locally | No external call |
| PDF text extraction | Mistral OCR | When ingesting PDFs |
| Image description and transcription | OpenAI vision | When ingesting images |
| Audio transcription | OpenAI transcription | When ingesting audio |
| Chunk descriptions (summaries) | OpenAI | When ingesting text, Word, PDF, or audio, and spreadsheets with `sheet_summarize` on |
| Embeddings | sentence-transformers (local) by default, or Voyage AI | Always |

Note that ingesting any text based file (plain text, Word, PDF, audio) calls the
summarizer, so an OpenAI key is needed for those. Images do not call the
summarizer because the vision model already produces a description, and
spreadsheets do not call it unless `sheet_summarize` is on. The default
embedding model runs locally and needs no key; it is downloaded on first use.

## Supported file types

The file type is detected from the content of the bytes, not from the file name
extension.

| Modality | Detected types |
| --- | --- |
| Text | any `text/*` content, for example `.txt` or `.md`, and JSON or JSON Lines |
| Word | `.docx` |
| Spreadsheet | `.xlsx`, `.xlsm`, and delimited text such as `.csv` or `.tsv` |
| PDF | `.pdf` |
| Image | PNG, JPEG, WebP, GIF |
| Audio | MP3, WAV, M4A or MP4 audio, OGG, FLAC |

Spreadsheets are read as rows rather than as running text; see
[Index a spreadsheet](#index-a-spreadsheet). Delimited text is recognised when
its opening lines all split into the same number of fields, two or more;
anything else stays plain text. The old binary `.xls` format is not supported.

A file whose type is not in this list raises `UnsupportedFileType`. A file with
zero bytes raises `EmptyFile`.

## Core concepts

**Store.** A `Bicardinal` instance owns a directory on disk and the shared models
and clients. You create one store per root directory.

**Collection.** A named group of files inside a store. Searches run within a
single collection. A store can hold many collections.

**Lifecycle.** A collection is filled in batches. The order is:

1. `init(mode)` opens the collection for adding files.
2. `ingest(...)` adds one file. Call it once per file.
3. `finalize()` builds the index so the collection can be searched.
4. `search(...)`, `search_in_files(...)`, and `most_similar_files(...)` query it.
5. `close()` releases resources.

Everything is written to disk under the store directory, so a collection can be
reopened later with `store.open(name)`.

**Searchable and read-only files.** A file added normally is indexed: it can
be found by meaning with `search` and read exactly with `read`, `grep` and
`query`. A file added with `ingest(..., index=False)` is read-only: it can be
read the same ways, but `search` does not see it, and `search_in_files` raises
`DocumentNotIndexed` for it. `documents()` tells you which file is which.

**Scores.** A score is a distance. Smaller means closer to the query. Results are
returned in ascending order, so the first result is the best match.

## Quick start

```python
from pathlib import Path
from bicardinal import Bicardinal

store = Bicardinal("./data")     # a directory that holds collections
col = store.create("docs")       # make a new collection
col.init("build")                # open it for the first batch of files

# Add any supported file.
for path in Path("./my_files").glob("*"):
    col.ingest(path.name, path.read_bytes())

col.finalize()                   # build the index

# Search across every file in the collection.
for hit in col.search("quarterly revenue growth", k=5):
    print(f"{hit.score:.3f}  {hit.filename}#{hit.chunk_index}  {hit.raw_text[:80]}")

col.close()
```

## Use cases

### Build a searchable knowledge base from a folder of mixed files

```python
from pathlib import Path
from bicardinal import Bicardinal, ExtractionError

store = Bicardinal("./data")
col = store.create("knowledge")
col.init("build")

for path in sorted(Path("./inbox").glob("*")):
    try:
        result = col.ingest(path.name, path.read_bytes())
        print(f"{path.name}: {result.n_chunks} chunks")
    except ExtractionError as e:
        print(f"skip {path.name}: {e}")

col.finalize()
col.close()
```

### Search within a single document

Use this when you already know which file you care about and want the most
relevant passages inside it.

```python
for hit in col.search_in_files("payment terms", "contract.pdf", k=5):
    print(hit.chunk_index, hit.raw_text[:120])
```

### Search within several documents

The same method takes a list of files. It embeds the query once and returns the
best chunks among all of them; `per_file` keeps any one file from filling the list.

```python
hits = col.search_in_files("payment terms", ["contract.pdf", "addendum.docx"], k=5, per_file=3)
for hit in hits:
    print(hit.filename, hit.chunk_index, hit.raw_text[:120])
```

If you run many searches with the same query, embed it yourself and pass the
vector in place of the string. Every search method accepts either.

```python
vec = col.embed_query("payment terms")
col.search(vec, k=5)
col.search_in_files(vec, "contract.pdf", k=5)
col.most_similar_files(vec, k=3)
```

### Search among chunks you choose

`search_among` takes a list of chunk IDs and ranks those chunks by meaning. Use
it for one section of a file, for your own filters, or to rank what a keyword
search found.

```python
found = col.search_keywords("late payment", k=300)
for hit in col.search_among("what happens if we pay late?", [h.chunk_id for h in found], k=5):
    print(hit.filename, hit.raw_text[:120])
```

### Read a document's chunks directly

Use this when you want a file's content in order, rather than the passages that
match a query. Useful for displaying a document, or paging through it.

```python
# All chunks of one file, in order
for c in col.read_chunks("report.pdf"):
    print(c.chunk_index, c.raw_text[:120])

# Page through a long file
first_page = col.read_chunks("report.pdf", start=0, limit=20)
next_page = col.read_chunks("report.pdf", start=20, limit=20)
```

### Read the chunks around a hit

A hit is often one part of a longer passage. `around` returns each hit with the
chunks just before and after it in its file, and joins the spans of one file
that meet, so nothing is read twice.

```python
hits = col.search("what happens if we pay late?", k=20)
for span in col.around(hits, before=1, after=1, first=3):  # neighbours for the first three only
    print(span.filename, span.start, span.end, span.score)
    print(span.text)
```

### Rank whole files by relevance

Use this to find which documents are most about a topic, rather than which
individual passages.

```python
for f in col.most_similar_files("budget forecast", k=3):
    print(f"{f.score:.3f}  {f.filename}")
    print("   best passage:", f.best_chunk.raw_text[:100])
```

`most_similar_files` ranks files by their single best passage, so a long general
work with one good page can come first. `search_files` ranks them by one vector
per file instead: `by="profile"`, the mean of all its chunks, finds the files
written on a topic; `by="opening"`, its first chunk, finds a file by its title,
author or introduction, even when the query is in another language.

```python
col.search_files("budget forecast", k=5)                          # what files are about
col.search_files("the annual report of 2024", k=5, by="opening")  # which file this is
```

### Reopen a collection later

The collection is on disk. A new process can open it without re-adding files.

```python
store = Bicardinal("./data")
col = store.open("knowledge")
hits = col.search("renewal date")
col.close()
```

### Track progress and usage during ingestion

`ingest` accepts a callback that reports each stage, and returns a usage summary
you can use for cost accounting.

```python
def show(stage, done, total):
    print(f"  {stage:<8} {done}/{total}")

result = col.ingest("report.pdf", Path("report.pdf").read_bytes(), on_progress=show)
print("OCR pages:", result.usage.ocr_pages)
print("summary tokens in/out:",
      result.usage.summarizer_input_tokens,
      result.usage.summarizer_output_tokens)
```

### Work out what an operation cost

Every `Usage` prices itself. `cost()` returns an itemized `Cost` whose amounts
are `Decimal`, so the numbers are exact rather than floating point.

```python
result = col.ingest("report.pdf", Path("report.pdf").read_bytes())
cost = result.usage.cost()

print(cost)                    # itemized, one line per rate
print(cost.total_usd)          # Decimal('0.0184')
print(cost.by("operation"))    # {'ocr': Decimal('0.048'), 'summarize': ...}
```

`Collection.usage()` accumulates everything billed through the handle, queries
included, so you can price a whole session:

```python
col.search("renewal date")
print(col.usage().cost().total_usd)   # ingestion plus that query
```

A model bicardinal has no published rate for is never counted as free. It lands
in `cost.unpriced`, and `cost.is_complete` goes false:

```python
cost = result.usage.cost()
if not cost.is_complete:
    print("no rate for:", cost.unpriced)   # total_usd is an undercount

result.usage.cost(strict=True)             # or raise UnknownRate instead
```

### What the rates account for

Costing is done per API call, not over totals, because four things change the
rate and only the individual call knows them.

**Short and long context.** A request whose *input* passes
`LONG_CONTEXT_INPUT_THRESHOLD` (272,000 tokens) is billed at the model's
long-context rate: 2x input and 1.5x output, applied to the whole request rather
than only the tokens above the line. This is decided per request. A hundred
small chunks that add up to 500,000 tokens are a hundred short-context calls,
not one long-context call, and pricing them as a total would roughly double the
input charge.

**Cache reads and cache writes.** Cached input tokens are billed at up to 90%
off. Cache *writes* go the other way: on the gpt-5.6 and gpt-6 families they cost 1.25x the
uncached input rate, where earlier families wrote to cache for free. Reads and
writes are disjoint slices of the input count, never additions to it, so a
request's input is billed as reads at the cached rate, writes at the write
rate, and whatever is left at the plain input rate. A cold call on a cacheable
prompt therefore costs *more* than an uncached one, and the warm call that
follows costs far less.

**Service tier.** Flex costs about half of standard. Because
`summarizer_use_flex` falls back to standard when flex is failing, one ingestion
can span both tiers; each call is bucketed under the tier that actually served
it, as reported by the API.

**Model.** The rate follows the model that ran the call, including when the API
resolves an alias to a dated snapshot, which prices as its base model.

Rates live in `bicardinal/office/pricing.py`, transcribed from the published
price lists. To override one, assign into the tables:

```python
from decimal import Decimal
from bicardinal.office.pricing import OCR_RATES

OCR_RATES["mistral-ocr-latest"] = Decimal("2") / 1000   # your negotiated rate
```

### Update a document

There is no in place update. Delete the file, then add the new version.

```python
col.delete("policy.txt")
col.init("insert")
col.ingest("policy.txt", new_bytes)
col.finalize()
```

### Manage several collections

```python
store = Bicardinal("./data")
print(store.list())          # names of existing collections
store.delete("old_project")  # remove one collection
```

### Ingest a long file in pieces, and resume after a failure

`ingest` runs extraction, description, embedding and the write as one call.
For a thousand-page PDF that is twenty minutes of OCR and summaries, and a
provider failure or a restart in the middle throws away what was already
paid for. The same work can be run in pieces, keeping each as it lands:

```python
usage = Usage()
segments = []
for batch in store.extract_batches(data, start=done_batches):
    segments.extend(batch.segments)      # keep the text of this piece
    usage = usage + batch.usage          # and bill it now
    done_batches = batch.index + 1       # resume from here if the next fails

chunks = col.chunk(segments)             # deterministic: the same text, the same chunks
todo = [c for i, c in enumerate(chunks) if i not in described]
fresh, cost, errors = col.describe(todo) # only what still lacks a description
usage = usage + cost

col.init("insert")
result = col.ingest_prepared("report.pdf", chunks, descriptions, usage=usage, errors=errors)
col.finalize()
```

A PDF yields one piece per page batch, every other type one piece. A piece
that fails raises `ExtractionError` carrying only its own usage; what was
yielded before is yours. `ingest_prepared` costs nothing beyond embedding,
which is local, and stages the file for `finalize` exactly as `ingest` does.

### Add files whose vectors you already have

Embedding a large library costs money and time, so it is often done once and
elsewhere. Read one file's chunks and vectors at a time: `ingest_prepared`
writes them to disk at once, and `finalize` builds the index from there when
all are written, so the library never has to fit in memory.

```python
col.init("insert")
for name in names:
    chunks, vectors = read_from_disk(name)
    col.ingest_prepared(name, chunks, vectors=vectors)
col.finalize()
```

### Index a spreadsheet

A workbook or a CSV file is ingested like any other file. It is read as rows,
not as running text, so a chunk never cuts a row in half and never loses the
headers that give its values meaning. Each chunk is a run of consecutive rows
of one sheet, as many as fit in `chunk_size`, opened by the sheet's name and
the rows it covers, with every value labelled by its column:

```text
[Sheet: Sales] rows 4-7 Quarterly sales report
Date: 2026-03-01 | Customer: Kaveh Trading | Amount: 4200000 | Status: paid
Date: 2026-03-02 | Customer: Shiraz Co | Amount: 1850000 | Status: due
```

```python
col.ingest("sales.xlsx", Path("sales.xlsx").read_bytes())
col.finalize()
col.search("what did Kaveh Trading pay in March", k=3)
```

By default no model is called: each chunk's rows are embedded as its own
description, so a spreadsheet costs only the embedding. Set
`Config(sheet_summarize=True)` to have the summarizer describe each run of
rows as it does for text, billed like text.

How a sheet is read:

- The header is the first row that fills at least half the width of the
  table and is not a title, looked for among the first ten rows, so a title
  or a note above the table is skipped as the header and carried in every
  chunk's opening line instead. A title is a row of one cell, in column `A`,
  over a table of two or more columns. A column with no header is labelled
  by its letter, `A`, `B`, ..., and a repeated header is told apart as
  `name`, `name (2)`.
  In a two-column table whose header has a label over column `A` only, as
  `Item,`, that header looks exactly like a title and is read as one.
- Values are what Excel last calculated. A formula with no stored result, as
  in a workbook written by a script and never opened in Excel, shows its
  formula, for example `=SUM(C4:C63)`.
- A merged range gives its value to every cell it covers.
- Hidden sheets are skipped. Empty rows and empty cells are left out.
- Dates are written as `2026-03-01`, whole numbers without a decimal point.
- A single row too long for one chunk is split into pieces, each opened by
  the same sheet and row line.

Search finds rows; it does not compute over them. A question such as the
total of a column needs every row, and a search returns only the closest
few.

### Use Voyage AI embeddings instead of the local model

```python
from bicardinal import Bicardinal, Config

config = Config(
    embed_provider="voyage",
    embed_model="voyage-4",
    embed_output_dimension=1024,
)
store = Bicardinal("./data", config=config, voyage_api_key="...")
```

When `embed_provider` is `"voyage"` you must set `embed_model` to a Voyage model
and set `embed_output_dimension`. Leaving `embed_model` at the default raises a
`ValueError`.

### Collections with their own settings

A collection keeps the settings it was built with in its `embedding.json`: the
embedding provider, model, output dimension and prompts, `dual_encoding`,
`chunking`, `chunk_size`, `overlap` and `keywords` (the names are in
`bicardinal.RECORDED`). `open` uses them over the store's config, so one store
holds collections built in different ways:

```python
store = Bicardinal("./data", voyage_api_key="...")  # its own model is local
col = store.create(
    "library",
    embed_provider="voyage",
    embed_model="voyage-4-large",
    embed_output_dimension=2048,
    chunking="passages",
    keywords=True,
)
...
store.open("library")       # Voyage, passages and keywords again
store.settings("library")   # what it was built with
```

Each model is loaded or connected once and shared by every collection that
uses it. A collection whose model cannot run here, because the store has no
key for its provider or the model will not load, raises `EmbedderUnavailable`
on `open`. Usage stays with the collection handle that made the call, also
when several handles share one model from different threads.

## Reading documents

Every file is kept as a readable document: a tree of plain JSON values, made
from what extraction produced, with its structure kept. Reading it calls no
model and costs nothing.

| File | Document |
| --- | --- |
| JSON | the file's own tree |
| JSON Lines | a list of its records |
| Text, Markdown | the text, one string, read by lines and characters |
| Word | the text, headings marked `#`, each table row one line `\| a \| b \|` |
| CSV | a list of rows, each `{header: value}` |
| Workbook | `{sheet name: [rows]}`, each row `{header: value}` |
| PDF | `{"pages": [markdown, ...]}`, `pages[0]` the first page |
| Image | `{"text": transcription, "description": description}` |
| Audio | `{"segments": [{"start", "end", "text"}, ...]}`, times in seconds |

A document is plain JSON, at most 100 levels deep, with finite numbers.

- **JSON** is told by the name first: a `.jsonl` or `.ndjson` file is a list
  of its records, even of one, split on newlines only, and a `.json` file
  any JSON value but `null`. Any other
  text that is one JSON object or array, or several lines that are each an
  object, is read as JSON too. JSON that does not parse, nests deeper than
  100 levels, or holds `NaN`, `Infinity` or a lone surrogate (`"\ud800"`)
  stays text.
- **Sheets**: empty cells and empty sheets are left out, and so is a title
  above the table, which the chunks carry. Values are text, written as in
  the chunks: `"3"`, `"2026-03-01"`. The header rules are the chunks'; see
  [Index a spreadsheet](#index-a-spreadsheet).
- **Word**: a merged cell is written once, a line break inside a cell
  becomes a space, and `|` in a cell is escaped as `\|`. Only a heading
  style makes a heading: any line of a paragraph that opens with `#`, or
  with a code fence that would hide the headings after it, is escaped with
  `\`.
- **CSV**: a delimited file of fewer than three lines is not told apart from
  text, and is read as text.

### Add a file for reading only

```python
col.ingest("prices.json", Path("prices.json").read_bytes(), index=False)
```

Without indexing a file is extracted and stored, and that is all: no
description, no embedding, and no `init` or `finalize`, because nothing goes
into the index. A text, JSON or spreadsheet file costs nothing. A PDF, image
or audio file still costs its OCR, vision or transcription, since that is how
its text is obtained. To store a document you extracted yourself, use
`add_document`.

### See a document's shape

```python
print(col.outline("manual.json"))
```

```text
{book_explanation: text(1,675 chars, 17 lines),
 chapters: [14 × {title: text, pdf_page_start: int, pdf_page_end: int, page_indexes: [8 × int]}],
 pages: [287 × {index: int, markdown: text(1,661 chars, 18 lines), images: [], ...}],
 page_count: int}
```

An outline is a few lines whatever the size of the document: its keys and
their kinds, how many items each list holds and what one looks like, and how
long each text is. A text's outline lists its Markdown headings with their
line numbers. It is what a reader, a model above all, needs to ask for a path
without seeing the content.

### Read by path

```python
col.read("manual.json", [
    ["chapters", "*", "title"],                      # every chapter's title
    ["pages", 39, "markdown", {"chars": [0, 500]}],  # the start of one page
    ["pages", [10, 13], "index"],                     # items 10 to 12
]).text
```

A path is a list of steps from the top of the document:

| Step | Reads |
| --- | --- |
| `"key"` | an object's key |
| `3`, `-1` | a list's item, negative from the end |
| `"*"` | every key of an object, or item of a list |
| `[10, 20]` | items 10 to 19 of a list |
| `{"chars": [0, 500]}` | characters 0 to 499 of a text |
| `{"lines": [10, 30]}` | lines 10 to 29 of a text |
| `{"key": "*"}` | a key taken literally, whatever it looks like |

Lists, lines and characters count from 0, and a range stops before its end.
`paths` is a list of at most 100 paths. A path may also be a JSON Pointer string
([RFC 6901](https://www.rfc-editor.org/rfc/rfc6901)), such as
`"/pages/39/markdown"`, and one pointer may be passed alone in place of the
list. A pointer's parts are keys; one of ASCII digits reads a list's item
when it meets a list. `""` is the whole document.

A wildcard over items that do not all have the rest of the path reads those
that do, and says how many it left out.

A path that leads nowhere is answered with what is there instead, so the
next read can be right:

```text
chapter:
[error] no key "chapter" at (the whole document); its keys: "book_explanation", "chapters", ...
```

### Limits

Every answer is bounded, and wherever something was left out it says so and
names the path that reads the rest:

| Option | Default | Effect |
| --- | --- | --- |
| `limit` | `8000` | Tokens in the whole answer, notes included; at least `100`. |
| `max_items` | `50` | Items shown of any list, keys of any object, and values one path may match. |
| `max_text` | none | Characters shown of any text. |
| `depth` | none | Levels of objects and lists expanded; deeper ones are summarised as `{3 keys: ...}` or `[40 items]`. |

```text
pages[0].markdown:
In accordance with Federal civil rights law ... …[cut at char 500 of 1,661; next: ["pages", 0, "markdown", {"chars": [500, 1661]}]]
```

When an answer would pass `limit`, texts are shortened first, then lists,
until it fits; what still does not fit is listed for another read. The whole
answer is counted, so `ReadResult.tokens` is never above `limit`. An outline
is cut to the limit too. No answer is counted at fewer tokens than one per 8
characters, whatever the counter says: a tokenizer can score a long run
with no spaces, such as base64 or a row of emoji, as a single unknown token,
and the size still has to be paid for. Tokens are counted
with bicardinal's tokenizer; pass `count_tokens`, any function from a string
to a count, to count with your model's. `ReadResult.truncated` tells you
whether anything was cut.

### Find lines by pattern

```python
col.grep(r"sodium|salt", ignore_case=True, max_matches=20).text
```

```text
187 matching lines; showing 1–20
manual.json: chapters[10].title: Reduce the Sodium
manual.json: pages[29].markdown line 20: …Vitamin C | 6.8 mg | Sodium | 40 mg  |
...
[More: ask again with skip=20, or narrow the pattern or `within`.]
```

`grep` runs a regular expression over the given files, or every readable
file, and returns the matching lines with their paths and line numbers, which
a `{"lines": [n, n + 1]}` step reads back. `within` limits it to a path, with
wildcards, such as `["pages", "*", "markdown"]`; items a wildcard spans
that lack the rest of the path are passed by. A line counts once, however
many matches it holds, and is shown around its first match: `context`
characters either side, and at most 200 characters of the match itself.
Pages are exact: every line is shown once as you follow `skip`. A page holds
at most 1,000 lines. Counting stops 10,000 lines past the page asked for,
and the answer says so. Patterns run on RE2, whose time is linear in the
text; RE2 has no backreferences or lookaround. A pattern whose compiled
program is too large to run quickly, such as `.{999}` repeated, is refused
with `QueryError`, and a search that runs past `timeout` seconds (`5` by
default) is stopped the same way.

### Query with jq

```python
col.query("manual.json", '[.pages[] | select(.markdown | test("sodium"; "i")) | .index]').text
col.query("manual.json", ".chapters[] | select(.pdf_page_start <= 130 and .pdf_page_end >= 130) | .title").text
```

For what a path cannot say, such as filtering, counting, sorting or
reshaping, `query` runs a [jq](https://jqlang.org/manual/) expression over a
document. It runs in an isolated child process held to `timeout` seconds
and `memory_mb` of memory beyond what holding the document takes. The child
gets none of your environment variables (`$ENV` holds only the locale Python
sets for itself), does not load code from the working directory, and gets
the expression on its input, never on its command line. jq's `import`,
`include` and `modulemeta`, which read files from disk, are refused,
wherever they appear outside a string or a comment. At most 4 MB of output
comes back: a longer text is cut and marked, and a result larger than that
is refused with a hint to slice it.

The CPU and memory caps are set by the operating system on Linux. On macOS
the memory cap is not enforced by the kernel, and on Windows neither cap is
set; only the `timeout` holds there. A query that runs over, does not compile or
fails raises `QueryError`, with a message meant to be shown to whoever wrote
it. Its outputs are cut to the same limits as a read.

## API reference

Public names are importable from the top level package:

```python
from bicardinal import (
    Bicardinal, Collection, Config, CollectionStatus,
    AddResult, SearchHit, FileHit, Chunk, Usage, Modality,
    Cost, CostLine, price, UnknownRate, LONG_CONTEXT_INPUT_THRESHOLD,
    BicardinalError, DuplicateDocument, DocumentNotFound,
    CollectionExists, CollectionNotFound, UnsupportedFileType,
    EmptyFile, ExtractionError,
    ExtractBatch, join_documents, DocumentInfo, ReadResult,
    DocumentNotIndexed, DocumentNotReadable, QueryError,
)
```

### Bicardinal

A store that owns a root directory and the shared models. Create one per root
directory.

```python
Bicardinal(
    root_dir,
    *,
    config=None,
    openai_api_key=None,
    mistral_api_key=None,
    voyage_api_key=None,
)
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `root_dir` | str or Path | required | Directory that holds the collections. Created if missing. |
| `config` | Config or None | `None` | Settings for chunking, models, index, and search. A default `Config` is used when omitted. |
| `openai_api_key` | str or None | `None` | Key for OpenAI. Falls back to the `OPENAI_API_KEY` environment variable. |
| `mistral_api_key` | str or None | `None` | Key for Mistral. Falls back to the `MISTRAL_API_KEY` environment variable. |
| `voyage_api_key` | str or None | `None` | Key for Voyage AI, used only when `embed_provider` is `"voyage"`. |

Methods:

| Method | Returns | Description |
| --- | --- | --- |
| `create(name, **settings)` | Collection | Create a new collection, built with the store's config or with any of `RECORDED` given over it. Raises `CollectionExists` if the name is taken, `ValueError` for a setting not in `RECORDED`. |
| `open(name)` | Collection | Open an existing collection with the settings it was built with. Raises `CollectionNotFound` if it does not exist, `EmbedderUnavailable` if its model cannot run here, `SettingsMismatch` if it was built before its settings were kept. |
| `settings(name)` | dict | The settings a collection was built with, without opening it. |
| `list()` | list of str | Names of existing collections, sorted. |
| `delete(name)` | None | Remove a collection and its files. Raises `CollectionNotFound` if it does not exist. |
| `destroy()` | None | Remove every collection in the store. |

Collection names may contain letters, digits, and underscores only. Other
characters raise `ValueError`.

#### extract_batches

```python
extract_batches(data, *, start=0, filename=None) -> Iterator[ExtractBatch]
```

Extract in pieces, yielding each as it lands. A PDF yields one `ExtractBatch`
per page batch, every other type one. Each carries `index`, `total`,
`segments`, its own `usage`, and `descriptions` when the type comes described: an
image, and a spreadsheet unless `sheet_summarize` is on. Each also carries
its `modality` and its piece of the readable `document`: a PDF batch its own
pages, every other type the whole document. A piece that
fails raises `ExtractionError` with only that piece's usage. `start` skips
pieces already held. `filename`, when given, reads the file as `ingest`
would: a `.jsonl` file is a list of records even when it holds one.

#### join_documents

```python
join_documents(parts) -> Any
```

One readable document from the `document` of each batch, in order: a PDF's
page batches become one `{"pages": [...]}`; a single piece is returned as it
is. Pass the result to `ingest_prepared` or `add_document`.

### Collection

A named group of files. Obtain one from `store.create(name)` or
`store.open(name)`. A collection can be used as a context manager, which calls
`close()` on exit.

```python
with store.open("docs") as col:
    hits = col.search("topic")
```

#### init

```python
init(mode="insert")
```

Open the collection for a batch of `ingest` calls. Call this before adding
files.

| `mode` value | Use |
| --- | --- |
| `"build"` | First time you fill an empty collection. |
| `"insert"` | Add new files to a collection that already has content. |
| `"upsert"` | Add files and overwrite entries that share an identifier. |

Until something has been indexed there is nothing to insert into, so
`"insert"` and `"upsert"` build instead. A collection that holds only files
added with `index=False` can therefore be opened with `"insert"`.

#### ingest

```python
ingest(filename, data, *, index=True, on_progress=None) -> AddResult
```

Add one file. `data` is the raw bytes of the file. `filename` is the name you
will see in results and use to scope or delete the file later.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `filename` | str | required | Identifier for the file inside the collection. Must be unique. |
| `data` | bytes | required | Raw file content. The type is detected from these bytes. |
| `index` | bool | `True` | Index the file for search. `False` keeps it only as a readable document, written at once without `init` or `finalize`; see [Add a file for reading only](#add-a-file-for-reading-only). |
| `on_progress` | callable or None | `None` | Called as `on_progress(stage, done, total)` during ingestion. |

The `stage` value passed to `on_progress` is one of `"extract"`, `"describe"`,
`"embed"`, or `"write"`.

Returns an [`AddResult`](#addresult). Raises `DuplicateDocument` if the file name
already exists, `EmptyFile` for zero byte input, `UnsupportedFileType` for an
unknown type, and `ExtractionError` if extraction fails.

Per chunk description failures do not raise. They are reported in the
`errors` list of the returned `AddResult`, and the raw chunk text is used in
place of the missing description.

#### chunk

```python
chunk(segments) -> list[str]
```

Window extracted text into the chunks `ingest` would describe and index.
Deterministic, so text kept from an earlier run chunks the same way again.

#### describe

```python
describe(chunks, *, on_tick=None) -> tuple[list[str], Usage, list[str]]
```

Describe chunks for indexing, as `ingest` would. Returns the descriptions in
order, what they cost, and the errors; a chunk whose description failed gets
its raw text as its description. Call it on only the chunks you still lack.

#### ingest_prepared

```python
ingest_prepared(filename, raw_texts, descriptions=None, *, usage=None, errors=None, on_progress=None, document=None, modality=None, passages=None, vectors=None) -> AddResult
```

Add a file from chunks and descriptions you already hold: embed, write, and
stage for `finalize`, as `ingest` does from bytes. `usage` is what producing
the parts cost and is counted on the handle and returned in the result.
`document` is the file's readable document, from
[`join_documents`](#join_documents), and `modality` its kind, such as
`"pdf"`; without a document the file is searchable but not readable.
`passages` are what `col.passages(segments)` returned, when `raw_texts` are
their texts; they give each chunk its place and headings.
Without `descriptions`, each chunk is its own description. `vectors` is an
array with one row for each chunk, for vectors you already have: they are used
as they are, brought to length 1, and nothing is embedded or billed. They must
come from the model the collection embeds its queries with. Only their size can
be checked, so vectors of another model with the same size give wrong results
without an error. With `dual_encoding`, vectors can only be given for chunks
without a description of their own.

Raises `DuplicateDocument` for a name already in the collection and
`ValueError` when the two lists differ in length, or `vectors` do not fit.

#### optimize

```python
optimize(*, force=False) -> bool
```

Merge what was added or deleted since the index was built into one graph, and
compact the keyword index. Files added to an existing index go to a second,
smaller graph, which is built again at every `finalize` and searched beside the
main one. `optimize` builds the whole graph again, so call it after large
additions and not after every file. Without `force` it does so only when a tenth
or more of the index has changed. Returns whether it did. It also makes the
file vectors of [`search_files`](#search_files) for any file that has none.

#### add_document

```python
add_document(filename, document, *, modality=None, usage=None) -> AddResult
```

Add a file as a readable document only, not indexed: what
`ingest(..., index=False)` does, for a document you extracted yourself.
`usage` is what extracting it cost, counted on the handle even when the
document is refused. Written at once. Raises `DuplicateDocument` for a name
already in the collection, and `ValueError` for an empty name, an unknown
`modality`, or a document that is not plain JSON within 100 levels, before
anything is written. `ingest_prepared` checks its `document` the same way.

#### finalize

```python
finalize(*, max_retries=3) -> dict[str, str]
```

Build the index for everything added since `init`. Call this before searching.

Returns a dictionary. An empty dictionary means every file was stored. A non
empty dictionary maps a file name to the error that prevented it from being
stored after retries.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `max_retries` | int | `3` | How many times to retry files whose write step failed. |

#### search

```python
search(query, k=None, *, n_jobs=None, efs=None, fusion_weight=None) -> list[SearchHit]
```

Search across every file in the collection.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `query` | str | required | The text to search for. |
| `k` | int or None | `None` | Maximum number of results. Falls back to `Config.default_k` (10). |
| `n_jobs` | int or None | `None` | Parallel workers for the search. Falls back to `Config.n_jobs`. |
| `efs` | int or None | `None` | Search breadth for this query. Higher can improve recall at the cost of speed. Falls back to `Config.efs`. |
| `fusion_weight` | float or None | `None` | Only used on dual-encoded collections. Weight on the description half for this query; the raw text half gets the rest. Falls back to `Config.fusion_weight`. |

Returns a list of [`SearchHit`](#searchhit), closest first. Returns an empty list
if nothing has been finalized yet.

#### search_among

```python
search_among(query, chunk_ids, k=None, *, fusion_weight=None) -> list[SearchHit]
```

Search only among the given chunks. Each of them is compared with the query, so
the result is complete, whatever `Config.efs` is.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `query` | str or ndarray | required | The text to search for, or a vector from [`embed_query`](#embed_query). |
| `chunk_ids` | list[str] | required | The chunks to search, from `SearchHit.chunk_id` or [`read_chunks`](#read_chunks). |
| `k` | int or None | `None` | Maximum number of results. Falls back to `Config.default_k`. |
| `fusion_weight` | float or None | `None` | Only used on dual-encoded collections. Ignored when `query` is a vector. |

Returns a list of [`SearchHit`](#searchhit), best first. IDs that are unknown,
deleted or not finalized yet are passed over, and an ID given twice counts
once. With no IDs the result is empty and nothing is embedded. The time grows
with the number of chunks: a few milliseconds for ten thousand. For most of a
large collection, `search` is faster.

#### search_in_files

```python
search_in_files(query, filenames, k=None, *, per_file=None, fusion_weight=None) -> list[SearchHit]
```

Search only within the given files: the best `k` chunks among all of their
chunks, best first. Every chunk of them is compared with the query, as in
[`search_among`](#search_among), so nothing is missed. The query is embedded
once, whatever the number of files.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `query` | str or ndarray | required | The text to search for, or a vector from [`embed_query`](#embed_query). |
| `filenames` | list[str] or str | required | The files to search inside; one name searches one file. Duplicates are searched once. |
| `k` | int or None | `None` | Maximum number of results in all. Falls back to `Config.default_k`. |
| `per_file` | int or None | `None` | At most this many results from any one file. `None` sets no limit. |
| `fusion_weight` | float or None | `None` | Only used on dual-encoded collections. Ignored when `query` is a vector. |

Returns a list of [`SearchHit`](#searchhit). Every name is checked before the
query is embedded: `DocumentNotFound` names every missing file, and
`DocumentNotIndexed` every file added without indexing. To get the best `k` of
each file, pass `k = k * len(filenames)` and `per_file = k`.

#### search_keywords

```python
search_keywords(query, k=None, *, filenames=None, rescore=None) -> list[SearchHit]
```

The chunks that hold any word of the query, best first. Case, accents, vowel
marks and letter variants make no difference. Nothing is embedded or billed,
and a file is found as soon as it is added, before `finalize`.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `query` | str | required | The words to search for. |
| `k` | int or None | `None` | Maximum number of hits. Falls back to `Config.default_k`. |
| `filenames` | list of str or None | `None` | Search only these files. |
| `rescore` | int, float or None | `None` | In a search over more than 20,000 chunks, how many of the best are scored again by every word of the query, common ones included: a number, or a fraction of those found. By default a tenth, between 100 and 300. |

`score` is the BM25 score below zero, so a smaller one is better, as in every
search. It cannot be compared with the score of a search by meaning. Raises
`KeywordsNotEnabled` for a collection created without `Config(keywords=True)`,
`DocumentNotFound` and `DocumentNotIndexed`.

#### catalog

```python
catalog(query=None, *, limit=50, offset=0) -> CatalogPage
```

The files of the collection with their titles, descriptions and metadata, in
the order added, or those that match `query`, best first. `limit=None` returns
them all. The page has `entries`, `total` and `next_offset`, which is None at
the end.

#### set_entry

```python
set_entry(filename, *, title=..., description=..., metadata=...) -> None
```

Set what `catalog` says about a file. Only what is given changes, and None
removes it. The file is not indexed again.

#### embed_query

```python
embed_query(query, *, fusion_weight=None) -> np.ndarray
```

Embed a query once so the vector can be passed to any search method instead of
the string. On a dual-encoded collection the returned vector is already fused
with `fusion_weight`, so it matches the index dimension. Query embedding is
billed here, not at search time, when the embedder is hosted.

#### search_files

```python
search_files(query, k=None, *, by="profile", fusion_weight=None) -> list[FileHit]
```

Files ranked by one vector each, made from the stored vectors of their chunks
when they were written; nothing is embedded but the query. Every file is
compared, so none is missed.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `query` | str or ndarray | required | The text to search for, or a vector from [`embed_query`](#embed_query). |
| `k` | int or None | `None` | Maximum number of files. Falls back to `Config.default_k`. |
| `by` | str | `"profile"` | `"profile"`: the mean of all of a file's chunks, what it is about as a whole. `"opening"`: its first chunk, where a title, an author or an introduction usually is. |
| `fusion_weight` | float or None | `None` | Only used on dual-encoded collections. Ignored when `query` is a vector. |

Returns a list of [`FileHit`](#filehit): the file's distance by that vector, and
its chunk nearest to the query as `best_chunk`. A file without indexed chunks has
no vector and is not found. The vectors are made at `finalize` for the files
written since, and kept beside the index (two per file). A collection made
before there were file vectors gets them at its next `finalize` or `optimize`.

#### most_similar_files

```python
most_similar_files(query, k=None, *, candidate_k=100, n_jobs=None, efs=None, fusion_weight=None) -> list[FileHit]
```

Rank whole files by how well their best passage matches the query.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `query` | str or ndarray | required | The text to search for, or a vector from [`embed_query`](#embed_query). |
| `k` | int or None | `None` | Maximum number of files to return. Falls back to `Config.default_k`. |
| `candidate_k` | int | `100` | How many passages to consider before grouping them by file. Raise it if you have many files and want wider coverage. |
| `n_jobs` | int or None | `None` | Parallel workers. Falls back to `Config.n_jobs`. |
| `efs` | int or None | `None` | Search breadth. Falls back to `Config.efs`. |
| `fusion_weight` | float or None | `None` | Only used on dual-encoded collections. Weight on the description half for this query. Falls back to `Config.fusion_weight`. |

Returns a list of [`FileHit`](#filehit), best file first. Returns an empty list
if nothing has been finalized yet.

#### read_chunks

```python
read_chunks(filename, *, start=0, limit=None) -> list[Chunk]
```

Read a file's stored chunks directly, in order, without a search query. Use this
when you want the document's content as it was chunked, rather than the passages
that match some query.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `filename` | str | required | The file whose chunks to read. |
| `start` | int | `0` | Index of the first chunk to return. Offsets into the ordered list. |
| `limit` | int or None | `None` | Maximum number of chunks to return. `None` returns all remaining. |

Returns a list of [`Chunk`](#chunk), ordered by `chunk_index` starting at 0.
Raises `DocumentNotFound` if the file is not in the collection. A registered file
that produced no chunks (for example a whitespace only file) returns an empty
list rather than raising.

`start` and `limit` follow normal slicing: a `start` past the end returns an
empty list, and a `limit` larger than the number of remaining chunks returns
whatever is left.

#### around

```python
around(hits, before=1, after=1, *, first=None, join=True) -> list[Span]
```

Each hit with the chunks just before and after it in its file. Only the chunks
returned are read, never the whole file, so it costs about as much as the
search itself.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `hits` | list of `SearchHit` or chunk IDs | required | What to widen, best first. One string is refused. |
| `before` | int | `1` | Chunks to add before each hit. |
| `after` | int | `1` | Chunks to add after each hit. |
| `first` | int or None | `None` | Only the first so many hits get neighbours; the others come alone. `None` widens every hit. |
| `join` | bool | `True` | Spans of one file that overlap or touch become one span. |

Returns a list of [`Span`](#span), in the order of each span's first hit as
given. A span never crosses the start or end of its file. A hit given twice
counts once; IDs that are unknown or deleted are passed over. A hit that falls
inside another hit's span joins that span and is listed in its `hit_ids`.

#### info

```python
info(filename) -> DocumentInfo
```

How a file was added: its modality, whether it is searchable by meaning, and
whether it is readable. See [`DocumentInfo`](#documentinfo).

#### documents

```python
documents() -> list[DocumentInfo]
```

`info` for every file, in the order they were added.

#### document

```python
document(filename) -> Any
```

A file's readable document, whole, read from storage on every call: a
copy, and what another handle or process wrote last. Raises
`DocumentNotReadable` for a file added by `ingest_prepared` without one.

#### outline

```python
outline(filename) -> str
```

The document's shape in a few lines. See
[See a document's shape](#see-a-documents-shape).

#### read

```python
read(filename, paths=None, *, depth=None, max_items=50, max_text=None, limit=8000, count_tokens=None) -> ReadResult
```

The values at `paths` in a file's document, exactly, within `limit` tokens;
the outline when no path is given. See [Read by path](#read-by-path) and
[Limits](#limits).

#### grep

```python
grep(pattern, filenames=None, *, within=None, ignore_case=False, max_matches=20, skip=0, context=60, limit=8000, count_tokens=None, timeout=5.0) -> ReadResult
```

The lines where an RE2 regular expression matches, in `filenames` or in every
readable file. `filenames` may be one name. Each line is its path and line
number, with up to `context` characters either side of the first match. With
one file named the lines are labelled by path alone, with more by file and
path. Unknown names raise `DocumentNotFound`, all of them named. `skip` pages past lines
already seen. A pattern that does not compile raises `QueryError`. See
[Find lines by pattern](#find-lines-by-pattern).

#### query

```python
query(filename, expression, *, timeout=2.0, memory_mb=256, max_items=50, max_text=None, limit=8000, count_tokens=None) -> ReadResult
```

A jq expression over a file's document, in an isolated child process held to
`timeout` seconds and `memory_mb` beyond what holding the document takes. Raises
`QueryError` when it does not compile, fails, or runs over. See
[Query with jq](#query-with-jq).

#### status

```python
status() -> CollectionStatus
```

Return counts and file names for the collection. See
[`CollectionStatus`](#collectionstatus).

#### usage

```python
usage() -> Usage
```

Everything billed through this handle since it was opened: ingestion and
queries both. Call `.cost()` on it to price a session. See [`Usage`](#usage).
Counts start over when the collection is reopened.

#### delete

```python
delete(filename) -> None
```

Remove one file and all of its passages from the collection. Raises
`DocumentNotFound` if the file is not present.

#### close

```python
close() -> None
```

Release the collection resources. Call this when you are done, or use the
collection as a context manager.

#### destroy

```python
destroy() -> None
```

Remove all stored data for the collection.

### Config

Settings passed to `Bicardinal`. Every field has a default, so you only set what
you want to change.

```python
from bicardinal import Config
config = Config(chunk_size=512, overlap=0.1)
```

Chunking:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `chunk_size` | int | `512` | Maximum size of each chunk, measured in tokens. |
| `overlap` | float | `0.1` | Fraction of overlap between neighboring chunks, from 0 up to but not including 1. Not used by `"passages"`. |
| `chunking` | str | `"windows"` | `"windows"` cuts every `chunk_size` tokens. `"passages"` cuts at headings, paragraphs and sentences, across pages, at up to `chunk_size` tokens, and each chunk knows its place and headings. |

Keyword search:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `keywords` | bool | `False` | Keep a keyword index, for [`search_keywords`](#search_keywords). Decided when a collection is created. Needs SQLite 3.43 or later. |

Spreadsheets:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `sheet_summarize` | bool | `False` | Describe each run of spreadsheet rows with the summarizer, billed like text. Off, the rows are embedded as their own description and no model is called. |

Extraction models:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `ocr_model` | str | `"mistral-ocr-latest"` | Model used to read PDFs. |
| `image_model` | str | `"gpt-6-luna"` | Vision model used to describe and transcribe images. |
| `transcribe_model` | str | `"whisper-1"` | Model used to transcribe audio. |

Embeddings:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `embed_provider` | str | `"sentence-transformers"` | Embedding backend. Either `"sentence-transformers"` (local) or `"voyage"`. |
| `embed_model` | str | `"sentence-transformers/all-MiniLM-L6-v2"` | Embedding model name. For Voyage, set this to a Voyage model. |
| `embed_output_dimension` | int or None | `None` | Vector size. Required for Voyage. The local default model determines its own size (384). |
| `embed_batch_size` | int | `64` | Number of texts embedded per batch. |
| `embed_device` | str or None | `None` | Device for the local model, for example `"cpu"` or `"cuda"`. Applies to sentence-transformers only. |
| `embed_doc_prompt` | str or None | `None` | Optional prompt prefix applied to stored text. Applies to sentence-transformers only. |
| `embed_query_prompt` | str or None | `None` | Optional prompt prefix applied to queries. Applies to sentence-transformers only. |

Dual encoding:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `dual_encoding` | bool | `False` | Embed each chunk twice, once from its raw text and once from its description, and concatenate the two into one vector. Doubles the index dimension. Fixed when the collection is created. |
| `fusion_weight` | float | `0.65` | How much the description half counts at search time, from 0 to 1; the raw text half gets `1 - fusion_weight`. Only used when `dual_encoding` is on, and can be overridden per query. |


Summaries:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `summarize` | bool | `True` | Describe the chunks of text, Word, PDF and audio files with the summarizer, billed. Off, `ingest` calls it for nothing, `sheet_summarize` included, and each chunk's own text is what is embedded. |
| `summarizer_model` | str | `"gpt-6-luna"` | Model used to describe each chunk. |
| `summarizer_max_concurrency` | int | `8` | How many descriptions are requested in parallel. |
| `summarizer_reasoning_effort` | str | `"medium"` | Reasoning effort passed to the summarizer model. Reasoning tokens are billed as output, so lowering this lowers the cost per chunk. |

Index:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `M` | int | `16` | Index graph connectivity. Higher uses more memory and can improve recall. |
| `ef_construction` | int | `200` | Index build breadth. Higher builds a better index more slowly. |
| `efs` | int | `256` | Default search breadth. Can be overridden per query. |
| `build_n_threads` | int | `1` | Threads used while building the index. |

Storage and search:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `shard_count` | int | `1` | Number of storage shards. |
| `default_k` | int | `10` | Default number of results when `k` is not given. |
| `file_scope_threshold` | float | `2.0` | Distance limit used when searching inside a single file. |
| `n_jobs` | int | `1` | Default parallel workers for search. Raise it when `shard_count` is above 1. |

### Result types

#### AddResult

Returned by `ingest`.

| Field | Type | Description |
| --- | --- | --- |
| `filename` | str | The file that was added. |
| `n_chunks` | int | Number of chunks created from the file. |
| `usage` | Usage | Resource use for this file. |
| `errors` | list of str | Per chunk description failures, if any. |

#### SearchHit

Returned by `search`, `search_among`, `search_in_files` and `search_keywords`, and held inside `FileHit`.

| Field | Type | Description |
| --- | --- | --- |
| `chunk_id` | str | Identifier of the chunk. |
| `filename` | str | File the chunk came from. |
| `chunk_index` | int | Position of the chunk within the file, starting at 0. |
| `raw_text` | str | Original chunk text. |
| `description` | str | Generated description that was embedded. |
| `score` | float | Distance from the query. Smaller is closer. |
| `start`, `end` | tuple or None | Where the chunk starts and ends: the segment of the file, such as a page, counted from 0, and the character in it. Only with `chunking="passages"`, as the two below. |
| `headings` | list of str or None | The headings the chunk is under, outermost first. |
| `table_header` | str or None | The column names of the table the chunk starts inside. |

#### FileHit

Returned by `most_similar_files` and `search_files`.

| Field | Type | Description |
| --- | --- | --- |
| `filename` | str | The file. |
| `score` | float | Distance of the file's best chunk (`most_similar_files`), or of its file vector (`search_files`). Smaller is closer. |
| `best_chunk` | SearchHit | The best matching chunk in the file. |

#### Chunk

Returned by `read_chunks`. Like a `SearchHit` without a score, since reading
chunks is not a query and has no distance.

| Field | Type | Description |
| --- | --- | --- |
| `chunk_id` | str | Identifier of the chunk. |
| `filename` | str | File the chunk came from. |
| `chunk_index` | int | Position of the chunk within the file, starting at 0. |
| `raw_text` | str | Original chunk text. |
| `description` | str | Generated description that was embedded. |


#### Span

Returned by `around`. Consecutive chunks of one file.

| Field | Type | Description |
| --- | --- | --- |
| `filename` | str | File the chunks came from. |
| `start` | int | `chunk_index` of the first chunk. |
| `end` | int | `chunk_index` of the last chunk, included. |
| `chunks` | list of [`Chunk`](#chunk) | The chunks, in order. |
| `hit_ids` | list of str | The given hits inside the span, in the order they were given. |
| `score` | float or None | Best (smallest) score of those hits; `None` when chunk IDs were given. |
| `text` | str | The chunks' texts joined by newlines (a property). |


#### DocumentInfo

Returned by `info` and `documents`.

| Field | Type | Description |
| --- | --- | --- |
| `filename` | str | The file. |
| `modality` | str or None | `"text"`, `"docx"`, `"sheet"`, `"pdf"`, `"image"` or `"audio"`; `None` for a file with no readable document. |
| `indexed` | bool | Searchable by meaning. |
| `readable` | bool | Has a readable document for `read`, `grep` and `query`. |
| `n_chunks` | int | Chunks in the index; 0 for a file not indexed. |

#### ReadResult

Returned by `read`, `grep` and `query`.

| Field | Type | Description |
| --- | --- | --- |
| `text` | str | The answer, ready to show: every cut marked, with the path to the rest. |
| `truncated` | bool | Whether anything was cut or left out for a limit. |
| `tokens` | int | Tokens in `text`, by the counter used. |
| `values` | list | `(path, value)` pairs, the values uncut. For `grep`, the matched lines; across several files the path is `(filename, path)`. |

#### CollectionStatus

Returned by `status`.

| Field | Type | Description |
| --- | --- | --- |
| `n_files` | int | Number of files in the collection, indexed or not. |
| `n_chunks` | int | Total number of chunks across all files. |
| `filenames` | list of str | Names of the files. |

#### Usage

Billable work, recorded finely enough to price exactly. Two `Usage` values can
be added together with `+`.

Tokens are not kept as one running total. They are bucketed by
`(operation, model, service tier, context class)`, because each of those four
changes the rate. Call `usage.cost()` to price the buckets.

| Field | Type | Description |
| --- | --- | --- |
| `tokens` | dict | `TokenKey` to `TokenTally`. One bucket per distinct rate. |
| `audio` | dict | Transcription model to `AudioTally`. |
| `ocr` | dict | OCR model to `PageTally`. |
| `embeddings` | dict | `(model, operation)` to `EmbeddingTally`. Empty for local embedders, which are not billed. |

| Method | Returns | Description |
| --- | --- | --- |
| `cost(strict=False)` | Cost | Price this usage. With `strict=True`, raises `UnknownRate` instead of collecting unpriced items. |

Flat totals are available for reporting:

| Property | Type | Description |
| --- | --- | --- |
| `summarizer_input_tokens` | int | Tokens sent to the summarizer. |
| `summarizer_output_tokens` | int | Tokens returned by the summarizer. |
| `image_input_tokens` | int | Tokens sent to the image model. |
| `image_output_tokens` | int | Tokens returned by the image model. |
| `cached_input_tokens` | int | Input tokens served from cache, across all models. A subset of the input totals, not an addition to them. |
| `cache_write_tokens` | int | Input tokens written to cache. Also a subset of the input totals. Billed at 1.25x the input rate on the gpt-5.6 and gpt-6 families, and free on earlier ones. |
| `reasoning_tokens` | int | Reasoning tokens, across all models. Already counted inside the output totals. |
| `embedding_tokens` | int | Tokens sent to a hosted embedding model. |
| `audio_seconds` | float | Seconds of audio transcribed. |
| `ocr_pages` | int | Pages read by OCR. |

`TokenKey` carries `operation`, `model`, `service_tier` and `long_context`.
`TokenTally` carries `requests`, `input_tokens`, `cached_input_tokens`,
`cache_write_tokens`, `output_tokens` and `reasoning_tokens`.

The rates are checked against the live APIs by `tests/test_live.py`, which is
skipped unless you opt in with both provider keys and `BICARDINAL_LIVE_TESTS=1`.
Its payloads are deliberately tiny; a full run bills well under a cent, most of
it the single OCR page.

```bash
BICARDINAL_LIVE_TESTS=1 pytest tests/test_live.py
```

#### Cost

An itemized price, returned by `usage.cost()` or `price(usage)`. Every amount is
a `Decimal`.

| Field | Type | Description |
| --- | --- | --- |
| `lines` | list of CostLine | One line per priced bucket. |
| `unpriced` | list of str | Anything used that had no published rate. |

| Property or method | Returns | Description |
| --- | --- | --- |
| `total_usd` | Decimal | Sum of every line. |
| `is_complete` | bool | False when `unpriced` is non-empty, meaning the total is an undercount. |
| `by(field)` | dict | Totals grouped by any `CostLine` field, for example `by("operation")` or `by("model")`. |

`CostLine` carries `kind`, `operation`, `model`, `usd`, `detail`,
`service_tier` and `long_context`.

#### Modality

An enumeration of the file kinds: `TEXT`, `DOCX`, `PDF`, `IMAGE`, `AUDIO`,
`SHEET`.

### Exceptions

All exceptions derive from `BicardinalError`, so you can catch that one type to
handle any library error.

| Exception | Raised when |
| --- | --- |
| `BicardinalError` | Base class for the exceptions below. |
| `DuplicateDocument` | A file with this name already exists in the collection. |
| `DocumentNotFound` | No file with this name exists in the collection. |
| `DocumentNotIndexed` | The file was added without indexing, so it cannot be searched by meaning. It can still be read. |
| `EmbeddingModelMismatch` | The collection was made with another embedding model. Only the last part of the name is compared, so a local copy of the same model opens it. |
| `SettingsMismatch` | A subclass of `EmbeddingModelMismatch`: the collection was built with other settings of `RECORDED` than the config it is opened with, or by a version before 0.3.0, which kept only the model's name. Such a collection is built again. |
| `EmbedderUnavailable` | The collection's embedding model cannot run here: no key for its provider, or the model would not load. |
| `DocumentNotReadable` | The file has no readable document: it was added with `ingest_prepared` and no `document`. |
| `QueryError` | A `grep` pattern or a `query` expression did not compile, failed, ran too long or used too much memory. Its message is meant to be shown to whoever wrote it. |
| `UnsupportedFileType` | The detected file type has no extractor. |
| `EmptyFile` | The input was zero bytes. |
| `ExtractionError` | An extractor (OCR, transcription, decoding) failed. Its `usage` attribute holds what was billed before the failure, such as OCR batches that succeeded; `ingest` folds this into the collection's `usage()` before re-raising. |
| `CollectionExists` | A collection with this name already exists. |
| `CollectionNotFound` | No collection with this name exists. |

## Scaling and performance

Indexing and search are handled by brinicle, a vector search engine written in
C++. Because the index build and the query run as native code rather than
Python, search stays fast as the number of chunks grows.

For large collections you can split the stored data across several shards by
setting `shard_count` above 1 in `Config`. Sharding spreads the stored vectors
and records, which helps when a single collection holds a large amount of data.
When you use more than one shard, raise `n_jobs` (either in `Config` or per
query) so the shards are searched in parallel.

```python
from bicardinal import Bicardinal, Config

# Spread a large collection across 8 shards and search them in parallel.
config = Config(shard_count=8, n_jobs=8)
store = Bicardinal("./data", config=config)
```

`shard_count` is fixed when the collection is created, so choose it before you
start adding files. `n_jobs` can be changed at any time, including per call to
`search` and `most_similar_files`.


## Dual encoding

By default each chunk is represented by a single vector built from its generated
description. Dual encoding instead embeds the chunk twice, once from the raw text and
once from the description, and concatenates the two into one vector. Search matches
against both at once, so a query can be answered by the meaning of the summary and by
the specifics of the original text, such as exact names, numbers, or rare terms that a
summary may drop.

Turn it on in `Config`:

```python
from bicardinal import Bicardinal, Config

config = Config(dual_encoding=True, fusion_weight=0.65)
store = Bicardinal("./data", config=config)
```

fusion_weight sets how much the description half counts at search time; the raw text
half gets the rest. It is applied only to the query, so you can change it per search
without rebuilding the index:

```python
col.search("exact invoice number", fusion_weight=0.2) # lean on raw text
col.search("overall theme of the report", fusion_weight=0.9) # lean on the summary
```

dual_encoding doubles the vector dimension and is fixed when the collection is
created, like shard_count, so reopen the collection with the same dual_encoding
setting. fusion_weight is not stored and may differ from call to call.


## Behavior notes

- Search matches the generated description of each chunk, while the returned
  `raw_text` is the original content. Expect results to match meaning rather
  than exact wording.
- Call `init` before adding files and `finalize` before searching. Searching a
  collection that has not been finalized returns an empty list.
- File names must be unique within a collection. Adding the same name twice
  raises `DuplicateDocument`. To replace a file, delete it and add it again.
- A file added with `index=False` is in `status()` and `documents()`, and is
  read like any other, but `search` and `most_similar_files` never return it.
- Several processes may add and delete files in one collection at once: the
  file list is changed under a lock (on Linux and macOS). Indexing is still
  one writer at a time, between `init` and `finalize`.
- A filename is kept as given: `café.txt` written with a composed `é` and
  with `e` plus a combining accent are two files.
- Readable documents are not cached: every `read`, `grep`, `query` and
  `document` goes to storage, so a handle sees what another handle or
  process wrote last.
- A file whose indexed write was deferred to `finalize` holds its name until
  then: adding another file under that name raises `DuplicateDocument`.
- A readable document is what extraction produced, no more: a PDF's pages are
  its OCR Markdown, an image's text is what vision transcribed.
- A file whose extracted content is empty or only whitespace is registered with
  zero chunks. It appears in `status().filenames` but produces no search
  results.
- `read_chunks` returns a file's chunks in `chunk_index` order without running a
  search. It raises `DocumentNotFound` for an unknown file, but returns an empty
  list for a registered file that has no chunks.
- Requesting more results than exist is safe. You receive at most as many
  results as there are chunks.
- Scores are distances. Sort ascending and treat the first result as the best
  match.
- The collection is stored on disk. Reopen it later with `store.open(name)`
  without adding the files again.
- With `dual_encoding` on, search matches both the raw text and the description of
  each chunk, and `fusion_weight` sets the balance at query time (overridable per
  call). It doubles the index dimension and must be set the same way when you reopen
  the collection.