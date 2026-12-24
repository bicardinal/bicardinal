<p align="center">
  <img
    src="./docs/bicardinal-header.png"
    alt="bicardinal - multimodal retrieval engine"
    width="100%"
  />
</p>
<center>
  
<p align="center">
  <a href="https://github.com/bicardinal/bicardinal/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/bicardinal" alt="License"></a>
  <a href="https://pypi.org/project/bicardinal/"><img src="https://img.shields.io/pypi/v/bicardinal?label=pypi&color=blue" alt="PyPI version"></a>
</p>

# bicardinal

**Multimodal retrieval engine.** Drop in PDFs, Word docs, spreadsheets, images,
audio, or plain text, bicardinal extracts, summarizes, embeds, and indexes them so you
can search across everything with one call.

## Install

```bash
pip install bicardinal
```

Set your provider keys (used for OCR, vision, transcription, and summaries):

```bash
export OPENAI_API_KEY=sk-...
export MISTRAL_API_KEY=...
```

## Deadly simple

```python
from pathlib import Path
from bicardinal import Bicardinal

store = Bicardinal("./data")          # a home for your collections
col = store.create("docs")            # make a collection
col.init("build")                     # open it for ingestion

# Throw any file at it, pdf, docx, xlsx, csv, png, mp3, txt...
for path in Path("./my_files").glob("*"):
    col.ingest(path.name, path.read_bytes())

col.finalize() # build the index

# Search across everything
for hit in col.search("quarterly revenue growth", k=5):
    print(f"{hit.score:.3f}  {hit.filename}#{hit.chunk_index}  {hit.raw_text[:80]}")

col.close()
```

That's it. No pipelines to wire, no embedding code to write.

## A little more

```python
# Rank whole files by relevance
for f in col.most_similar_files("budget forecast", k=3):
    print(f.score, f.filename)

# Search within a single document
col.search_in_files("conclusion", "report.pdf", k=5)

# Reopen later, it's all on disk
col = store.open("docs")
```

## Search by words

Names, terms and quoted phrases are often found better by their words than by
meaning. Turn both settings on before creating a collection:

```python
store = Bicardinal("data", config=Config(chunking="passages", keywords=True))

for hit in col.search_keywords("béchamel nutmeg", k=5):
    print(hit.filename, hit.start, hit.headings, hit.raw_text[:80])

col.search_keywords("nutmeg", filenames=["sauces.md"])
```

`chunking="passages"` cuts at headings, paragraphs and sentences instead of
every so many tokens, and each hit says where it is and what it is under.

## Read exactly

Every file is also kept as a readable document, its exact content with its
structure. Clean data, such as JSON, needs no search by meaning: add it for
reading only, then read it by path, grep it, or query it with jq.

```python
col.ingest("manual.json", data, index=False)   # no summaries, no vectors

print(col.outline("manual.json"))              # its shape in a few lines
col.read("manual.json", [["chapters", "*", "title"],
                         ["pages", 39, "markdown", {"chars": [0, 500]}]])
col.grep(r"sodium|salt", ignore_case=True)     # every readable file
col.query("manual.json", ".pages | length")    # jq, sandboxed
```

PDFs read as pages, sheets as rows, audio as timed segments. Every answer
fits a token budget and says how to read the rest.

## Know what is there

Every collection has a catalog: its files, with a title, a description and
metadata where you give them. All three are optional.

```python
col.set_entry("pb7.pdf", title="Professional Baking", description="Doughs, cakes, pastry",
              metadata={"author": "Wayne Gisslen"})

page = col.catalog(limit=50)                   # in the order added
col.catalog(limit=50, offset=page.next_offset or 0)
col.catalog("baking gisslen", limit=10)        # best match first
col.catalog(limit=None)                        # everything
```

See [`examples/quickstart.py`](examples/quickstart.py) for a fuller tour.

## License

Apache-2.0
