# Asking a statute a question

Retrieval-augmented generation over **Minnesota Statutes chapter 245D**, Home and
Community-Based Services Standards: 32 sections, 212 subdivisions, about 190,000
characters of regulatory text.

It is a small system. The reason it exists is the part most RAG demos skip: an
evaluation harness that measures whether the retrieval is any good, and a
measured answer to the question *what does it do when the corpus does not
contain the answer*.

Everything below is produced by `npm run eval` and `npm run eval:judge` on the
committed question set. Re-run them and you get the same numbers; the embedding
model is local and deterministic.

---

## 1. Chunking is worth more than the retriever

Same embeddings, same index, same questions. The only thing that changes is
where the chunk boundaries fall.

| chunking + retrieval | R@1 | R@5 | R@10 | MRR@10 |
|---|---|---|---|---|
| fixed window + BM25 | 10.0% | 32.0% | 42.0% | 0.202 |
| fixed window + hybrid | 14.0% | 46.0% | 60.0% | 0.280 |
| fixed window + vector · *the usual default* | 22.0% | 50.0% | 66.0% | 0.350 |
| structural + BM25 | 34.0% | 52.0% | 58.0% | 0.420 |
| structural + hybrid | 42.0% | 74.0% | 92.0% | 0.560 |
| **structural + vector** | **56.0%** | **86.0%** | **94.0%** | **0.679** |

**36 points of recall@5** between the sliding window everyone starts with and
chunking on the subdivision boundary the law already defines. A statute has an
obvious unit of meaning and an obvious unit of citation, and they are the same
unit; a fixed window splits rules in half and staples unrelated ones together.

Two results worth noting because they are not what I expected:

- **Hybrid retrieval lost to pure vector here** (74% vs 86% at R@5). Reciprocal
  rank fusion with BM25 pulled in chunks that shared statutory vocabulary with
  the question but not its meaning, and those displaced correct hits. Hybrid is
  usually the right default. On this corpus it is not, and the only way to know
  that was to measure it.
- Scoring is on the **citation**, not the chunk id, because several chunks come
  from one subdivision and a hit on any of them is a hit on the right law.

## 2. You cannot abstain on a similarity score

Twelve of the 62 questions are real things a 245D provider asks that chapter
245D does not answer: reimbursement rates, MHCP enrollment, EVV vendors, 837P
claim formats, HIPAA breach deadlines. A retriever always returns its best
match, so without a floor the system cites a statute for a question the statute
does not address, which in a regulated domain is the worst failure available.

The obvious floor is the top result's similarity. It does not work:

| signal | AUC (structural + vector) |
|---|---|
| top-1 cosine | 0.610 |
| margin between top-1 and the middle of the list | 0.675 |
| how much the top 10 agree on one section | 0.693 |

AUC is the chance a random answerable question outranks a random unanswerable
one; 0.5 is a coin flip. The best threshold on top-1 similarity refuses **1 of
12** out-of-corpus questions. An off-topic question about billing codes still
looks a great deal like regulatory prose to a sentence encoder.

## 3. What does work: ask the model whether the passages answer the question

Hand the retrieved passages to a model with one narrow job. Not *answer this*,
only *do these passages contain the answer*. It is a far easier call, because
the model only has to read what is in front of it.

| | judge says answerable | judge says it does not know |
|---|---|---|
| **answerable (50)** | 41 | 9 |
| **unanswerable (12)** | **0** | **12** |

- **12 of 12** out-of-corpus questions correctly refused, against 1 of 12 for the
  best score threshold.
- **39 of the 41** it accepted cited a correct subdivision.
- It wrongly refused 9 of 50. **Five of those nine were retrieval misses** where
  the right subdivision was not in the top 5 at all, so refusing was the correct
  behaviour and the fault is upstream.
- The remaining four are the judge being stricter than my own gold labels, and
  reading its reasons it has a point on at least two. Asked whether anyone may
  smoke indoors, it refused because 245D.26 subd. 4 only requires compliance
  with the Clean Indoor Air Act and never says who may smoke. That is correct,
  and my label was the sloppy one.

Judging costs one model call per query. On this evidence it is the only one of
the four signals tested that is worth shipping.

---

## Running it

```
npm install
npm run ingest        # fetch and parse the chapter -> data/units.json
npm run eval          # retrieval metrics, no API key needed
npm run serve         # http://localhost:4500
```

Retrieval, the index and every number in sections 1 and 2 run with **no API key
and no network** after ingest. Only the grounding judge and the web app's
verdict banner need credentials: set `CLAUDE_CODE_OAUTH_TOKEN` for a Claude
subscription, or `ANTHROPIC_API_KEY` for the metered API. `npm run eval:judge`
reproduces section 3.

## How it is built

| | |
|---|---|
| embeddings | `all-MiniLM-L6-v2`, 384-dim, mean-pooled and L2-normalised, running locally through ONNX. Deterministic, free per query, and the reason these numbers reproduce. |
| vector index | `sqlite-vec`, cosine metric. |
| lexical index | Okapi BM25, written out rather than imported, so the fusion weighting is visible. |
| fusion | reciprocal rank fusion, which needs no score calibration between a cosine and a BM25 score. |
| judge | Claude Haiku through the Agent SDK, no tools, forced to JSON with the verdict first so it cannot be talked into existence by the reasoning after it. |
| corpus | fetched live from the Revisor of Statutes. |

## Three things that were wrong first

- **`sqlite-vec` defaults to L2, not cosine.** The vectors were normalised, so
  `1 - distance` produced numbers near zero that looked like plausible
  similarities and were meaningless. Every abstention number in the first run
  was nonsense. Declaring `distance_metric=cosine` fixed it.
- **The last section absorbed the website's footer.** "Official Publication of
  the State of Minnesota ... Visiting the Capitol ..." was indexed as part of
  245D.33 and surfaced in a screenshot. The `History:` amendment trail was being
  embedded too, dragging unrelated years and chapter numbers into the vectors.
  Stripping both moved the naive baseline from 54% to 50% at R@5 and the gap
  from 32 points to 36.
- **The citation comparison matched on the section only**, so when the judge
  cited 245D.26 subd. 5 every other subdivision of 245D.26 was marked as used,
  and the "cited correctly" metric read 0 out of 42. It is 39 out of 41.

## What this is not

One chapter, one jurisdiction, 62 questions I wrote myself. The thresholds are
tuned on the same set they are reported on, which is a demonstration of method
and not a constant to ship. A gold set written by the same person who built the
retriever shares its blind spots, and the judge disagreeing with four of my
labels is direct evidence of that. It is not legal advice and every answer links
back to the Revisor so a human reads the actual law.
