# LARP RAG Pipeline: Engineering Decision Log

A record of **what** we built in each phase, **why**, what we **measured**, and whether the layer **earned its place**.
Newest decisions are appended at the bottom. Raw results live in `results/*.json`.

> **The governing rule (mentor):** *"Too many layers make the process slow. Introduce something only if it adds marginal value. Test it phase by phase."*
> No layer is accepted unless we can show **Δ accuracy** and **Δ latency** and argue that the gain justifies the added complexity.

---

## Scoreboard

Same embedder (`BAAI/bge-small-en-v1.5`), same `top_k=4`, same answer model (`gemini-3.5-flash-lite`).

### Eval v2: 26 questions, 4-company corpus (current)

| Phase | Layer | Chunks | Fact recall@4 | Page hit@4 | **Answer accuracy** | Retrieval P50 | Index build | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | Naive 500-char chunks + dense search | 80 | 0.449 | 0.870 | *pending LLM run* | ~41 ms | ~3.8 s | Baseline |
| 2 | Structure-aware ingestion | 224 | 0.536 | **0.696** ⚠️ | *pending LLM run* | ~42–44 ms | ~5.5 s | Re-evaluating; see [D-010](#d-010-finding--phase-2-chunks-lost-their-document-identity) |

### Eval v1: 5 questions, 1 document (retired: ceiling reached, see D-008)

| Phase | Layer | Chunks | Fact recall@4 | **Answer accuracy** | Distractor hits | LLM P50 / P95 | Retrieval P50 | Index build | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Naive 500-char chunks + dense search | 20 | 0.667 | **0.467** | 0 | 1.81 s / 3.47 s | ~15–43 ms\* | ~1.1 s | Baseline |
| 2 | Structure-aware ingestion | 56 | **1.000** | **1.000** | 0 | 0.84 s / 1.13 s\* | ~15–43 ms\* | ~1.1–2.1 s\* | ✅ Accepted on v1 |

\* Noisy measurement. See [Measurement caveats](#measurement-caveats). Don't read these differences as effects of the layer.

---

## How we measure (applies to every phase)

### Two levels of metrics, always reported together

| Level | Metric | Question it answers | How it's computed |
|---|---|---|---|
| Retrieval | `fact_recall@k` | Did the exact facts reach the LLM? | Fraction of a question's `key_facts` that appear in the top-k retrieved text |
| Retrieval | `page_hit@k` | Did any chunk come from the right page? | Overlap of retrieved pages with `expected_pages` |
| Answer | `answer_fact_accuracy` | Did the final answer contain the exact facts? | Fraction of `key_facts` present in the LLM's answer |
| Answer | `distractor_hits` | Did the answer state a known **wrong** number? | Any `distractors` string in the answer |
| Cost | P50 / P95 latency | How slow is it, typically and at the tail? | Retrieval repeated 20× per question; LLM once per question |

**Why both levels:** in Phase 1, question q3 scored **1.00 on retrieval but 0.00 on the answer**. The right number was retrieved, but without its column headers it was unusable. If we had reported only retrieval metrics, we would have concluded the column trap was solved and skipped the fix that was actually needed. Retrieval metrics tell us *where* things broke; answer metrics tell us *whether* they broke.

**Why percentiles, not averages:** averages hide slow outliers. Production latency targets (SLOs) are written as P50/P95/P99.

**Why deterministic string checks instead of RAGAS (for now):** they're free, instant and reproducible. RAGAS needs an LLM to act as the judge, which adds cost and its own variance. It's planned as an extra layer of evaluation, not a replacement.

### Controlled-experiment rule
Each phase changes **one thing**. Phase 2 imports the embedder, index class, `top_k`, LLM client and evaluator unchanged from `phase1_naive_rag.py`. If two things changed at once, we couldn't attribute the result to either.

### Measurement caveats
- **n = 5.** One question flipping moves accuracy by 0.20. Results are *directional*, not statistically significant.
- **Retrieval latency is CPU noise at this scale.** Phase 1 measured 15 ms on one run and 43 ms on another with no code change. Treat differences under about 30 ms as noise.
- **LLM latency is dominated by the provider's load.** Phase 1 ran during a period when Gemini was returning `503 high demand`; Phase 2 ran on a different day. Part of the 1.8 s → 0.84 s improvement is plausibly real (Phase 2's top-4 chunks are ~170-char table rows instead of 500-char slices, so there are fewer input tokens), but we **can't separate that from server load** without repeated, interleaved runs.
- **Index build time:** Phase 2 measured 2.1 s on a cold run and 1.1 s on a warm one. The honest statement is "comparable to Phase 1, within noise."

---

## D-000: Environment

**Decision:** Python 3.13 in a project `.venv`; in-memory Qdrant (`QDRANT_LOCATION=:memory:`); config via `.env` + `python-dotenv`.

**Why:**
- **In-memory Qdrant** needs no Docker or server process while we iterate. The same client code points at a real Qdrant server later by changing one env var.
- **`.env` for config and secrets** follows the 12-factor rule: config lives in the environment, not in code. The same code then runs in dev, CI and prod with different keys, and secrets never reach git (`.env` is gitignored; `.env.example` documents the variable names).

**Verified by:** `verify_setup.py` (venv active, env vars present, all imports OK, Qdrant starts).

---

## D-001: A synthetic test document instead of a real 10-K

**Decision:** Generate `data/sample_10k.pdf` with `scripts/generate_sample_pdf.py`: a 5-page 10-K for a **fictional** company (Nimbus Dynamics, ticker NMBD).

**Why synthetic:** with a real Apple 10-K we wouldn't be certain of every correct answer, so we couldn't grade the pipeline. Here we set every number, so the answer key is exact.

**Why fictional:** it avoids misrepresenting a real company's financials.

**Design choices inside the generator:**

| Choice | Reason |
|---|---|
| Only raw line items are typed in; every total is **computed** in code, and the balance sheet asserts Assets = Liabilities + Equity | Single source of truth. The statements can't silently stop adding up (same idea as computed columns or a view in a database) |
| The page-2 narrative is computed from the same numbers (`4.8%`, `46.2%`, `$383.3 billion`) | Prose and tables always agree with each other |
| `OverflowError` if a paragraph doesn't fit on the page | Silently cut-off text would mean silently wrong answers later. The build fails loudly instead |

**Traps deliberately built in** (each targets a known way naive RAG fails):

| Trap | Where | Targets |
|---|---|---|
| Rounded vs exact: `$383.3 billion` in prose, `383,285` in the table | p.2 vs p.3 | Does the answer come from the right source? |
| Same row label, different value per year (`Term debt (1)`: 85,750 / 95,281) | p.4 | Column confusion |
| `Term debt` appears under **both** current and non-current liabilities | p.4 | Section confusion |
| Exact codes in 6.5–7.5 pt fine print (`TLF-2031-B`, `Form 8-K`) | p.4–5 | Exact-identifier lookup |
| Running header/footer repeated on every page | all | Noise in chunks |

---

## D-002: Evaluation dataset + data-contract tests

**Decision:** `data/eval_dataset.json` holds 5 questions (1 narrative, 2 table, 2 footnote). Each has `user_input`, `reference`, `expected_pages`, `key_facts`, optional `distractors`, and a `tests_failure_mode` note. `tests/test_eval_dataset.py` checks it against the PDF.

**Why these fields:**
- `user_input` / `reference` match RAGAS's field names, so items can be passed straight to RAGAS later.
- `expected_pages` lets us grade retrieval separately from generation.
- `key_facts` gives a deterministic pass/fail check.
- `distractors` detects *confident wrong* answers, which are worse than "I don't know".

**Why contract tests:** if someone changes a number in the generator but not in the JSON, every later score becomes silently wrong. The tests prove every key fact really exists on the claimed page, so they fail loudly instead. This is the same idea as a contract test between two services.

**Run:** `python -m pytest tests/ -v` → 4 passed.

---

## D-003: Phase 1, the naive baseline (control group)

**Decision:** concatenate all page text → slice every 450 chars (500-char window, 50 overlap) → embed with `bge-small-en-v1.5` → in-memory Qdrant (cosine) → top-4 → LLM answer.

| Choice | Reason |
|---|---|
| Deliberately naive chunking | It's the control group. Every later layer must beat it by enough to justify its cost |
| `bge-small-en-v1.5` (384 dimensions, runs on CPU) | Small and fast, a well-known baseline embedder, no GPU needed |
| BGE **query prefix** (`"Represent this sentence for searching relevant passages: "`) added to queries only | BGE was trained this way. Leaving it out silently lowers retrieval quality |
| `top_k = 4` | Matches the final architecture's "top-4 after reranking" target, so `k` stays constant across phases |
| Prompt rule: *"If the context does not contain the answer, say 'I don't know'"* | A refusal is far cheaper than a confident wrong number in finance |
| Track each chunk's source pages even though chunking ignores pages | Needed only to grade retrieval |
| Save results to `results/phaseN_*.json` | Phase deltas are computed from files, not compared by eye |

### Phase 1 results: what failed and why

| Q | Retrieval | Answer | Root cause |
|---|---|---|---|
| q1 narrative | 1.00 | 1.00 | Plain prose, the easy case |
| q2 exact revenue | **0.00** | **0.00**: said "$383.3 billion" | Embeddings encode *meaning*. A chunk that's mostly digits (`294,866 / 289,512 / …`) has little meaning to encode, so the prose sentence "Total net revenue for fiscal 2024 was $383.3 billion", which nearly paraphrases the question, outranked the table |
| q3 column trap | 1.00 | **0.00**: "I don't know" | `95,281` was retrieved, but its column headers `Sep 28, 2024 / Sep 30, 2023` were in a different chunk. The LLM correctly declined to guess (so no distractor hit) |
| q4 Form 8-K | 0.33 | 0.33: answer ended "…Completion of **Acqu**)." | The 500-char boundary cut the word "Acquisition" in half. `Arcturus Photonics` and `$2,750` were in the next chunk, which wasn't retrieved |
| q5 TLF-2031-B | 1.00 | 1.00 | The code and the rate happened to fall in the same chunk |

**Takeaway:** naive chunking fails in two ways. It makes facts **hard to find** (q2: no matching words) and **hard to read once found** (q3: no headers; q4: cut mid-sentence).

---

## D-004: Answer LLM, provider abstraction and model pinning

**Decision:** two adapters, `GeminiLLM` and `ClaudeLLM`, behind one method: `complete(system, user) -> str`. The provider is chosen by `--provider`, then `LLM_PROVIDER`, then whichever key is present (`GEMINI_API_KEY` is checked before `ANTHROPIC_API_KEY`). With no key, the run is retrieval-only.

**Why an adapter interface:** the pipeline shouldn't care which vendor writes the answer. This is the repository/adapter pattern (like `PostgresUserRepo` and `MongoUserRepo` behind one `UserRepo`). Each adapter translates its vendor's exceptions into the same small set of outcomes, so the caller handles errors one way.

**Why Gemini:** the user has a Gemini subscription, and Google AI Studio API keys include a free tier.

**Why `gemini-3.5-flash-lite` and why it's pinned:** we started with `gemini-3.8-flash`, which returned `503 This model is currently experiencing high demand`. Flash-Lite is stable and fast. It must **stay the same across all phases**; otherwise a phase delta would measure the model swap, not the new layer. The Phase 2 report prints both phases' model names and warns if they differ.

**Low thinking/effort settings:** these are short factual lookups, so we chose low reasoning effort to keep latency down.

---

## D-005: Reliability. Failed calls are not wrong answers

**Incident (Phase 1, first run):** all 5 Gemini calls returned 503. The original code scored them as wrong answers (`answer_fact_accuracy 0.000`) and counted their time in latency (`llm_p95 20,040 ms`). **That would have corrupted the baseline**, and every later phase would have looked better than it really was.

**Decisions:**
1. **Retry with exponential backoff + jitter** on 429/500/502/503/504 (4 attempts, 2 s initial delay, 30 s cap, 60 s timeout per attempt). This uses the SDK's built-in `HttpRetryOptions`.
   - *Backoff:* don't hammer a server that's already overloaded.
   - *Jitter:* avoid many clients retrying at the same instant (the "thundering herd" problem).
   - *Only temporary errors are retried.* A 400 or 401 will never succeed on retry, so it stops the run with a clear message.
2. **Catch transport-level failures too.** A later test hit `WinError 10054: connection forcibly closed`. That error happens below HTTP, so there's no status code and it isn't a Gemini error object. `httpx2.TransportError` is now caught as well.
3. **Separate infrastructure failures from quality failures.** A failed call raises `LLMUnavailable`. That question is shown as `NOT SCORED`, left out of both accuracy and latency, and the summary reports `llm_answered: N/5`.

**Interview line:** *"An outage counted as a wrong answer corrupts the baseline, and every later comparison inherits the error. I separate 'the system was down' from 'the system was wrong'."*

---

## D-006: Phase 2, structure-aware ingestion ✅ ACCEPTED

### Hypothesis (written before building)
> Phase 1 failed because blind slicing (a) separated table numbers from their row and column headers and (b) cut sentences mid-word. If every chunk is a **self-contained unit** (one table row carrying its title, section and column headers, or one whole paragraph carrying its heading), answer accuracy should rise sharply while query latency stays flat, because all the extra work happens at ingestion.

### What we built (`phase2_structured_rag.py`)
1. **Tables → one chunk per row, carrying its full context.** For example:
   `CONSOLIDATED BALANCE SHEETS (in millions) | LIABILITIES AND SHAREHOLDERS' EQUITY > Non-current liabilities > Term debt (1) | As of Sep 28, 2024: 85,750 | As of Sep 30, 2023: 95,281`
2. **Prose → one chunk per paragraph, prefixed with its heading.** For example, `[Notes to Consolidated Financial Statements (Selected)] Note 12 - Subsequent Events On November 4, 2024 …`. Paragraphs over 900 chars are split on sentence boundaries, never mid-word.
3. **Noise removal:** the running header and page-number footer (top and bottom 50 pt) are dropped.
4. **Everything else is unchanged** from Phase 1 (embedder, index, `k`, LLM, evaluator).

### Design decisions and rejected alternatives

| Decision | Why | Rejected alternative |
|---|---|---|
| Use `page.find_tables()` for **structure only**, then re-read each cell by clipping the page to the cell's rectangle | The detector found rows and columns correctly, but its own text output was mangled (`'Netrevenue'`, `'294866\n,'`), which would break exact matching on `383,285` | Trusting `table.extract()` as-is |
| **Denormalize**: copy title, section and column header into every row chunk | A search index can't JOIN at query time, so each chunk must make sense on its own (same trade as flattening data into an Elasticsearch document or a materialized view) | Leaving headers in a separate chunk (this was Phase 1's failure) |
| `Total …` row closes its subsection | Accounting convention. Without it, chunks read `Operating expenses > Net income`, which is *wrong* context and can mislead as much as missing context. Caught with `--dump-chunks` | — |
| All-bold block = heading; ≥ 10 pt = section, smaller = subsection | Cheap, deterministic heading detection from font metadata | An ML layout model (Docling): heavier, and not yet justified (see caveats) |
| Footnotes kept as their own prose chunks (headed by the table title) | Simple. q5 already retrieves them | Merging footnote text into its marked row (e.g. `Term debt (1)`): its text "as of September 28, 2024" could steer the LLM toward the wrong year |
| No "parent document" (whole-table) chunk | No current question needs a whole table. Under the mentor's rule it gets added only when a question requires it (e.g. "list all current liabilities") | Adding it now on speculation |
| `--dump-chunks` debug flag | The ingestion equivalent of SQL `EXPLAIN`. It caught 2 bugs that raised no errors | — |

### Results (Δ vs Phase 1, same answer model)

| Metric | Phase 1 | Phase 2 | Δ | Attributable to Phase 2? |
|---|---|---|---|---|
| fact_recall@4 | 0.667 | 1.000 | **+0.333** | ✅ Yes |
| **answer_fact_accuracy** | 0.467 | 1.000 | **+0.533** | ✅ Yes |
| distractor_hits | 0 | 0 | 0 | — |
| retrieval P50 | 42.9 ms | 14.8 ms | −28 ms | ❌ Noise (Phase 1 also measured 15 ms on other runs) |
| LLM P50 / P95 | 1.81 / 3.47 s | 0.84 / 1.13 s | −0.97 / −2.34 s | ⚠️ Partly. Fewer input tokens is plausible, but provider load differed between runs |
| index build | 1.06 s | 1.12 s (cold run: 2.13 s) | ≈ 0 to +1 s | Ingestion now embeds 56 chunks instead of 20 |

### Per-question outcome

| Q | Phase 1 answer | Phase 2 answer | Fixed by |
|---|---|---|---|
| q2 | "$383.3 billion" ❌ | "$383.3 billion, or exactly 383,285 million dollars" ✅ | The row chunk `Total net revenue \| Years ended Sep 28, 2024: 383,285` now contains words that match the question |
| q3 | "I don't know" ❌ | "As of Sep 30, 2023 … 95,281 million" ✅ | Column headers travel with the row; the section path separates current from non-current |
| q4 | "…Completion of Acqu)." ❌ | Full Form 8-K / Arcturus / $2,750 ✅ | Whole-paragraph chunks: no mid-word cuts |

### Why query latency didn't go up (write path vs read path)
A query embeds **only the question** (one embedding, the bulk of the ~15–40 ms) and compares it against vectors that were **already computed at ingestion**. Going from 20 to 56 stored vectors adds microseconds. The extra work moved to the write path, which runs once per document. It's the same trade a database index makes: slower `INSERT`, fast `SELECT`. At millions of chunks, Qdrant's ANN index (HNSW) keeps search sub-linear, like a B-tree compared with a full table scan.

### Verdict: ✅ accept
+0.53 answer accuracy for roughly 1 s of one-time ingestion cost and no extra query latency. This clearly passes the marginal-value test.

### Known limitations (carried forward)
- **Heuristics are tuned to this PDF** ("empty first column = header row", "ALL CAPS = top section", "bold = heading"). Real 10-Ks vary (merged cells, tables spanning pages, scanned pages). A heavier parser (Docling) would only be justified by measured failures on real documents.
- **The answer grader is lenient:** q2's answer contains both `$383.3 billion` and `383,285` and scores 1.00. Acceptable here, but an LLM-judge metric (RAGAS Faithfulness / Answer Correctness) would catch hedged or mixed answers.

---

## D-007: Phase 3 hypothesis (hybrid BM25 + dense, fused with RRF)

> Dense embeddings struggle with exact tokens (tickers, codes like `TLF-2031-B`, specific figures) because they encode meaning, not exact strings. BM25 scores exact-token overlap, like an inverted index. Fusing both rankings with Reciprocal Rank Fusion should improve retrieval on **exact-identifier and number-lookup questions**, at a cost of a few ms per query.

**Expected cost:** building a BM25 index (in-memory, milliseconds at this size) plus one extra ranking and a fusion step per query.

---

## D-008 (RESOLVED by D-009): The eval set has hit its ceiling

**Problem:** Phase 2 scores **1.000 on every metric**. Phase 3 can't show *any* improvement on this eval set, because there's nothing left to improve. Under the mentor's rule, a layer that shows no measurable gain **must not be added**. So right now, Phase 3 would be rejected by our own process for reasons that say nothing about whether BM25 is useful.

**Why this happened:** the eval set was designed to break naive chunking, and Phase 2 fixed exactly those failures. Five questions over a 56-chunk index is also too easy for dense retrieval. With so few candidates, the right chunk almost always makes the top 4.

**Options:**

| Option | Pros | Cons |
|---|---|---|
| **A. Expand the eval set** to ~20–30 questions: exact-code lookups (`SEG-SVC-02`, `EU-DSL-2024/117`, `LIT-2023-0442`), ambiguous near-duplicates (the two `Marketable securities` rows, current vs non-current `Term debt`), paraphrased questions with no shared words, and "not in document" questions that should get "I don't know" | Measures exactly what Phase 3 claims to fix; also catches hallucination | More ground truth to maintain (the contract tests keep it honest) |
| **B. Grow the corpus**: several synthetic companies or years, so many chunks look alike (e.g. 5 companies × "Total net revenue") | Realistic; dense retrieval gets confused by near-duplicates, which is where BM25 and reranking actually help | More generator work |
| **C. Skip Phase 3** | Simplest | Unproven either way: we'd have no evidence |

**Recommendation:** **A + B together, before writing Phase 3.** Then re-run Phases 1 and 2 on the harder set to get a new baseline. Scores will drop below 1.000, which is expected and gives the later phases room to prove their value.

**Decision taken:** A + B. Phase 3 is not started until both phases are re-baselined on a harder set. (User's reasoning: *"if Phase 3 scores even 99.99% the rule eliminates it; with 5 questions we'd be building for the sake of it."*)

---

## D-009: Eval v2, a 4-company corpus with 26 questions in 9 categories

### Corpus (`scripts/generate_sample_pdf.py`)
Four fictional companies generated from **one shared 10-K template**:

| Company | Ticker | Fiscal year end | Revenue FY2024 ($M) |
|---|---|---|---|
| Nimbus Dynamics, Inc. | NMBD | Sep 28, 2024 | 383,285 |
| Corvane Systems, Inc. | CRVN | Dec 31, 2024 | 161,075 |
| Halberd Semiconductor Corp. | HLBD | Dec 31, 2024 | 223,098 |
| Orinoco Logistics Technologies, Inc. | ORLT | Jun 30, 2024 | 92,955 |

| Choice | Reason |
|---|---|
| One shared template | Many chunks become near-duplicates across companies ("Total net revenue \| …"), which is what a real collection of filings looks like and where retrieval actually gets hard |
| Nimbus keeps its original numbers | Eval v1 stays valid for regression checks (`--eval v1`) |
| Other companies are derived by **seeded** random scaling of Nimbus's line items (one factor per line plus ±2–3% per-year jitter), with totals still computed | Plausible, internally consistent statements; the same PDFs every run (reproducible) |
| Liabilities scaled down slightly; asserts on positive equity and net income | Guarantees the statements stay valid |
| Different fiscal year-ends (Sep / Dec / Jun) | "Fiscal 2024" maps to different dates per company. That's a real 10-K ambiguity |
| Each company gets distinct codes (`TLF-2029-C`, `SEG-PWR-01`, `LIT-2023-0958`, …) | Exact-identifier questions get real competition from similar-looking codes |

### Eval set (`scripts/build_eval_dataset.py` → `data/eval_dataset_v2.json`)
**Ground truth is generated, not hand-typed.** The builder imports the same profiles and the same functions that produce the PDF numbers, so the answer key can't drift from the documents.

| Category | n | What it stresses |
|---|---|---|
| narrative | 4 | Prose lookup across four near-identical paragraph templates |
| table_exact | 4 | Exact figures, including the oldest (third) column and a June fiscal year |
| table_multicolumn | 3 | Same row, different year (column trap) |
| table_section | 2 | Same label under current *and* non-current (`Marketable securities`, `Term debt`) |
| footnote | 4 | Codes, filings and levies in 6.5–7.5 pt fine print |
| reverse_lookup | 2 | "Which company has code X?": only an exact token identifies the answer |
| paraphrase | 2 | The question shares few words with the source ("tax bill" vs "provision for income taxes") |
| comparison | 2 | Needs the same fact from **two** documents inside one top-4 |
| unanswerable | 3 | Not in the corpus. The only correct answer is a refusal (distractors catch "helpful" hallucinations, e.g. giving 2022 revenue when asked for 2021) |

### Scoring changes in the evaluator
- **Unanswerable:** score 1 if the model refuses and states no distractor, else 0. They're excluded from retrieval metrics, since there's nothing correct to retrieve.
- **`false_refusals`:** answerable questions the model declined. This catches an over-cautious model, the opposite failure from hallucination.
- **`page_hit` now requires the right *document*** as well as the right page.
- **Per-category breakdown**, so a later layer can be credited for the category it targets (e.g. BM25 → `reverse_lookup`, `footnote`).
- The LLM now sees each chunk's **source filename** (`[source: corvane_systems_CRVN_10k | page [3] | chunk 41]`), as any production RAG with citations would show. This applies identically to all phases.

### New contract tests (`tests/test_eval_dataset_v2.py`)
Beyond "every fact is on its page":
- **Ambiguity guard:** every graded figure in table and paraphrase questions must be *unique to its company*. Otherwise an answer copied from the wrong company could still score as correct.
- Distractors must exist in the corpus and be absent from the reference.
- Unanswerable questions are spot-checked to confirm the information really is absent.

10 tests pass (v1 + v2).

---

## D-010 (FINDING): Phase 2 chunks lost their document identity

**Retrieval-only results on v2:**

| Metric | Phase 1 | Phase 2 | Δ |
|---|---|---|---|
| fact_recall@4 | 0.449 | 0.536 | +0.087 |
| **page_hit@4** (right document + page) | **0.870** | **0.696** | **−0.174** |

| Category (fact recall) | Phase 1 | Phase 2 | Δ |
|---|---|---|---|
| narrative | 0.62 | 1.00 | +0.38 |
| **table_exact** | **0.50** | **0.25** | **−0.25** |
| table_multicolumn | 0.33 | 0.67 | +0.33 |
| table_section | 0.50 | 0.50 | 0 |
| footnote | 0.50 | 0.50 | 0 |
| reverse_lookup | 0.25 | 0.50 | +0.25 |
| paraphrase | 0.50 | 0.50 | 0 |
| comparison | 0.17 | 0.17 | 0 |

**Root cause (confirmed with `--ask … --show-chunks`):** for *"What was Corvane Systems' net income for fiscal year 2023?"*, Phase 2 returned Corvane's page-1 prose and two other companies' MD&A paragraphs, but **not** Corvane's `Net income` row. That row chunk reads:

`CONSOLIDATED STATEMENTS OF OPERATIONS | Net income | Years ended Dec 31, 2024: 45,103 | …`

**Nothing in it says "Corvane."** On table pages, the company name appeared only in the **running header**, which Phase 2 deliberately strips as noise. Phase 1 kept the header by accident, which is why its page hits are *higher*.

On a single-document corpus (v1) this didn't matter, because every chunk was from Nimbus. With four documents, Phase 2's row chunks are **identical across companies except for the numbers**, and the question's strongest disambiguating word (the company name) has nothing to match.

**Lessons:**
1. *"Noise" is context-dependent.* The running header was boilerplate within one document but the **only document identifier** within a corpus.
2. **This is also why Phase 3 can't simply come next.** BM25 matches exact tokens, but `Corvane` isn't *in* the row chunk, so there's nothing for BM25 to match either. Document identity has to be in the chunk (or in filterable metadata) first.
3. The v1 eval couldn't have revealed this. It's the clearest justification for D-009.

**Candidate fix, to be tested as its own controlled step (not yet built):** prefix every chunk with its document context, e.g. `[Corvane Systems, Inc. (CRVN) | Form 10-K FY ended Dec 31, 2024]`. That's cheap (ingestion-only), with no query-time cost. An alternative is a Qdrant **payload filter** on `doc_id`, which needs the company to be identified from the question first. That's more machinery, deferred until measured as necessary.

**Status:** waiting for the LLM runs on v2 (both phases) to get answer-level numbers before deciding.

---

## D-011 (INCIDENT): A retrieval-only run overwrote an LLM result file

**What happened:** while checking for v1 regressions, `phase2_structured_rag.py --eval v1 --retrieval-only` wrote to `results/phase2_structured_v1.json`, **overwriting the Phase 2 run with Gemini answers** (accuracy 1.000). The numbers survive in this log (D-006), but the raw per-question JSON is lost.

**Root cause:** the result filename depended only on the phase and eval set, not on the **run mode**.

**Fix:** retrieval-only runs now save to `*_retrieval.json` and can never replace an LLM run. Phase 2's delta compares against the Phase 1 file **of the same mode**. Existing files were renamed to match:

| File | Contents |
|---|---|
| `phase1_naive_v1.json` | Phase 1, v1, with Gemini answers (intact) |
| `phase2_structured_v1_retrieval.json` | Phase 2, v1, retrieval-only (the LLM version was lost; recover it by re-running with a key) |
| `phase1_naive_v2_retrieval.json`, `phase2_structured_v2_retrieval.json` | v2 retrieval-only |

**Lesson:** experiment outputs are data. Writes should never silently overwrite a different kind of result. This is the same principle as not letting a dry run write to production tables.

---

## Appendix: commands

```powershell
.\.venv\Scripts\python.exe verify_setup.py                     # environment check
.\.venv\Scripts\python.exe scripts\generate_sample_pdf.py      # rebuild the 4-company corpus
.\.venv\Scripts\python.exe scripts\build_eval_dataset.py       # rebuild eval v2 from the same numbers
.\.venv\Scripts\python.exe -m pytest tests/ -v                 # data-contract tests (v1 + v2)
.\.venv\Scripts\python.exe phase1_naive_rag.py                 # Phase 1 on eval v2
.\.venv\Scripts\python.exe phase2_structured_rag.py            # Phase 2 + delta vs Phase 1
.\.venv\Scripts\python.exe phase2_structured_rag.py --eval v1  # regression check on the old set
.\.venv\Scripts\python.exe phase2_structured_rag.py --dump-chunks   # inspect ingestion
# Add --llm-delay 4 if Gemini's free tier starts returning 429 (rate limit)
```

---

## D-012 — Process change: build all layers first, benchmark at the end (2026-11-28)

**Decision:** Stop gating each layer on measured marginal value. Build Phases 3–6, then benchmark every phase side by side at the end.
**Why:** The step-by-step measurement loop made the project hard to follow. The eval and results files stay in place, so the benchmarks can still be run later.

## D-013 — Phase 3: company labels + hybrid BM25/dense search (RRF)

- Every chunk is prefixed with its document's running header (e.g. `[Corvane Systems, Inc. (CRVN) | Form 10-K | ...]`). This fixes D-010.
- Retrieval runs dense (top 20) and BM25 (top 20) in parallel, then merges them with Reciprocal Rank Fusion (k=60). The LLM still sees the top 4 chunks.
- Smoke test, eval v2, retrieval only: page_hit 0.957, fact_recall 0.928 (Phase 2: 0.696 / 0.536). Retrieval P50 is about 44 ms.
- Two changes were made at once (the label and BM25), so this number does not show how much each one contributed. Splitting that out is deferred to the final benchmark.

## D-014 — FastAPI service (`api.py`) wiring every layer together (2026-11-28)

- Phase 4 (reranker + Redis semantic cache) and Phase 5 (citations + NLI verifier) were written outside this log; they were reviewed, and they pass their tests and demo.
- `api.py` request flow: semantic cache → hybrid + rerank → structured LLM answer → citation and NLI checks → cache the *verified* response.
- Models and the index load once, at startup, via `lifespan` (about 37 s). Requests reuse them.
- Endpoints are plain `def`, because the work is CPU-bound and FastAPI runs plain `def` endpoints in a thread pool.
- Endpoints: `GET /health`, `POST /query`, `DELETE /cache`.
- Smoke test, one question each way:
  - Cache miss: about 2.9 s total (retrieval 1.7 s, LLM 1.1 s, NLI 0.1 s).
  - Paraphrase cache hit: about 19 ms.
  - The CEO question was correctly refused; input under 3 characters returned 422.
- **Known costs, left for the benchmark stage:**
  - The reranker dominates latency: about 1.7 s in the API, and P50 was 4.6 s in the Phase 4 eval run.
  - Cache lookup scans every key, so it is O(n). That's fine for a demo; at scale it needs a vector index (e.g. Redis vector search).

## D-015 — Phase 6 benchmark results (2026-11-28)

`phase6_benchmark.py` re-ran every phase on eval v2 with real Gemini answers. RAGAS (0.4.4) graded the answers, with Gemini as the judge through its OpenAI-compatible endpoint. Full table: `docs/BENCHMARK.md`.

| Phase | answer acc | false refusals | RAGAS faithful | RAGAS ctx recall | RAGAS relevancy | retrieval P50 |
|---|---|---|---|---|---|---|
| p1 naive | 0.52 | 10 | 0.89 | 0.37 | 0.53 | 41 ms |
| p2 structured | 0.62 | 8 | 0.74 | 0.52 | 0.56 | 41 ms |
| p3 hybrid + labels | **0.94** | 2 | **0.96** | **0.91** | **0.75** | 44 ms |
| p4 + reranker | 0.94 | 2 | (429) | (429) | (429) | **2,502 ms** |
| p5 + citations/NLI | (429) | — | — | — | — | 2,899 ms |

**Findings**
- **Phase 3 carries the project.** Answer accuracy rose from 0.52 to 0.94 for +3 ms of retrieval.
- **The reranker added no measurable value on this eval.** Accuracy, page hit and fact recall are identical to Phase 3, while retrieval P50 grew about 57×. By the marginal-value rule it should be off by default, or kept only for corpora where Phase 3's top 4 is noisy.
- **RAGAS context recall agrees with our own fact_recall** (0.37 / 0.52 / 0.91 vs 0.45 / 0.54 / 0.93). Two independent graders reach the same ranking, which raises confidence in the eval.
- **Hypothesis (not yet verified):** Phase 2's faithfulness dip (0.74) is the units problem. Table-row chunks drop "(in millions)", so an answer saying "41,238 million" is judged unsupported. Spot check: the judge rejected exactly that statement in a probe.

**Incomplete:** the Gemini API key hit its quota limit ("You exceeded your current quota") during p4's RAGAS grading and all of p5's answers. After the quota resets, re-run:
`python phase6_benchmark.py --run --phases p5` then `python phase6_benchmark.py --ragas --phases p4 p5`.

## D-016 — Compliance refactor: LlamaIndex, Markdown tables, semantic chunks, verified citations (2026-11-29)

Full audit: `docs/COMPLIANCE.md`. Structured rationale: `docs/DESIGN_DECISIONS.md`.

**What changed**
- **LlamaIndex is now the data model and ingestion pipeline.** `Document` → custom `StructureAwareNodeParser` → `TextNode`s → `IngestionPipeline` → `QdrantVectorStore`. BM25, RRF and the reranker sit behind `BaseRetriever` / `BaseNodePostprocessor`. Shared code lives in `rag_core.py`.
- **Phase 1 reproduces its old numbers exactly through LlamaIndex** (page hit 0.870, fact recall 0.449 on v2, retrieval-only). The swap changed the plumbing, not the behaviour.
- **Phase 2** now emits Markdown table parents (docstore, not embedded) and self-contained row children, detects bold-lead sub-headings ("Revenue", "Note 7 - Debt"), removes headers/footers only when they repeat, and chunks prose semantically (BGE similarity breakpoints at the document's 20th percentile, 384/480-token target/max, 64-token sentence-aligned overlap). The company label moved from Phase 3 into Phase 2 metadata, so it fixes D-010 at the layer where it belongs.
- **Phase 3** tokenizer keeps identifiers whole and also emits their parts (`TLF-2029-C`, `ERR_CONNECTION_RESET`, `v2.1.0`).
- **Phase 4 cache** puts pipeline version, corpus version and document filter **in the Redis key**, adds quarter/identifier/entity/negation guards, a bounded per-scope index, graceful degradation on Redis errors, and an explicit production mode (no silent FakeRedis).
- **Phase 5** citations carry a verbatim `evidence_quote`, checked against the chunk text and the page span. Deterministic numeric checks (numbers, scale words, year column, sign) and arithmetic checks for derived claims run before NLI. The answer is built only from passing claims. Only fully verified answers are cached.
- Eval **v3** = v2 + 6 items (derived, cross-section, citation-sensitive, exact identifier, unanswerable). v2 is unchanged.
- Old result files moved to `results/legacy_47b7704/`; they describe the old code and are not mixed with new runs.

**Retrieval-only measurements on eval v2 (new code, 2026-11-29)**

| Phase | page hit | recall@4 | MRR@4 | fact recall | retrieval P50 |
|---|---|---|---|---|---|
| p1 naive | 0.870 | 0.826 | 0.630 | 0.449 | 41 ms |
| p2 structured (dense) | 0.783 | 0.761 | 0.696 | 0.754 | 18 ms |
| p3 hybrid | 0.913 | 0.913 | 0.808 | 0.884 | 20 ms |
| p4 + rerank (lean passage) | 0.957 | 0.957 | 0.837 | 0.884 | ~4.5 s |

**Findings**
- New p2 fact recall is 0.754 (old p2: 0.536). Several things changed at once (document label as visible metadata, units, sub-headings, semantic chunks), so this run does not say which one caused the gain. Not ablated.
- New p3 (0.884) is one question below old p3 (0.928): `paraphrase_orlt_tax_bill` lost the tax row to the MD&A tax paragraph at the top-4 cutoff. Not tuned away.
- The reranker raises page hit and MRR, but on fact recall it only *matches* hybrid, and only after a change to its input: feeding it the full metadata header (with the ~30-token units caption) gave 0.841. The lean passage (document + table/section + text) gave 0.884 and ~16% lower latency. **This choice was made after looking at eval v2.**
- The reranker prefers fluent prose over pipe-formatted rows (seen on the corpus and on the test fixture). Recorded in KNOWN_LIMITATIONS.md.
- End-to-end benchmark (with Gemini answers and RAGAS): see `docs/BENCHMARK.md`.

## D-017 — Final stabilization: real PDFs, financial cache guards, operand semantics, fresh benchmark (2026-11-29)

**1. Real-world validation corpus.** Four public PDFs with provenance in `data/real_world/SOURCES.json`
(URL, publisher, SHA-256 of the original, excerpted pages): Berkshire Hathaway 2023 10-K statements,
Berkshire 2023 shareholder letter, TI LM317 datasheet (dev split) and Apple FY2023 10-K statements
(held-out split). The PDFs are not committed; `scripts/fetch_real_world_corpus.py` downloads, verifies and
excerpts them byte-deterministically. `data/eval_real_world.json`: 34 questions, ground truth read from the
raw text layer and re-checked by `tests/test_eval_real_world.py` (48 checks).

**2. Extraction bugs reproduced on real PDFs and fixed** (`parse_table`, word-coordinate body cells):
`$`/value/`)` fragment columns (signs were lost: `(67,899` read as +67,899), merged MIN/MAX cells,
label-first header rows ("PARAMETER | MIN | TYP | MAX" became "Column 1..7"), borderless tables collapsed
into one row of 42-line cells, dot leaders, units caption inside the header, unlabelled subtotal rows,
row-spanning labels (fill-down used to put "RMS output noise" on ripple-rejection rows), multi-page
continuation with a repeated title. The synthetic corpus extracts byte-identically (Markdown diff of all
synthetic PDFs, old vs new code). `INGESTION_VERSION` 2026-11-29.2.
Parser frozen before the held-out document was first parsed: `phase2_structured_rag.py` SHA-256
`97c52cfbb37e7db3c0a385dfebb18f6a6359b5063fac8df4579893148b8d396b`. On Apple, the net-sales table and the
statement of operations extract correctly; the balance sheet and cash-flow statement do **not**
(`find_tables()` folds most rows into one header cell). Documented, deliberately not fixed.

**3. Cache guards.** Measured BGE similarity: operating vs net income 0.952, revenue vs profit 0.964, gross vs
net profit 0.975 (all above the 0.94 threshold). Added exact-match metric / polarity / measure /
periodicity / currency guards with synonym concepts. Two real bugs found by the new tests: "EPS" was read
as a ticker, and a sentence-final year ("in 2023.") was invisible to the year regex (the cache would have
reused a 2023 answer for 2024). Both fixed.

**4. Numeric verification.** Signs checked both ways (claim and calculation); quotes widened to whole cells
so brackets survive; currency checked; numbers and calculation operands traced to the cited row (metric),
column (year) and document (company). "Net margin = 52,933 / 161,075" with 52,933 = operating income is now
rejected. A negative stated result (`= -4,900`) used to fail the arithmetic check; fixed.
`PIPELINE_VERSION` grounded-v3.

**5. Benchmark (all measured 2026-11-29, `docs/BENCHMARK.md`).**
- Synthetic v3, all 5 phases with Gemini answers. p3 hybrid: answer accuracy 0.86, MRR 0.73; p5: citation
  validity 1.00, unsupported-claim rate 0.03, coverage 0.82, correct abstention 1.00. The new checks
  rejected no correct claim (the only rejected claim failed NLI).
- Real-world, all 5 phases **retrieval-only**: the Gemini free tier's 500 requests/day limit was hit
  during the real-world answer run (32 of 34 calls returned 429; that partial file is archived as
  `results/archive_pre_stabilization/rw_p1_quota_exhausted.json`, not reported).
- **Reranker.** Synthetic: MRR +0.068, 95% CI [-0.012, +0.161], answer accuracy +0.005, at +6.6 s P50.
  Real-world: MRR **-0.118**, CI [-0.226, -0.032], 0 questions better, 5 worse, at +3.8 s P50. All five
  losses ask for a table value. Investigated: truncation is **not** the cause. In three losses the
  answering row was RRF rank 1 and its reranker pair is 49-97 tokens (well under the 512 limit); the
  cross-encoder demoted it in favour of other rows or a prose paragraph, the same preference for fluent
  text recorded in D-016. In the other two (held-out Apple balance sheet / cash flow) the answering text
  sits in a mis-detected table blob that is not among the 20 candidates as a row at all. **Conclusion:
  on these evals the cross-encoder does not justify its latency.** It stays in the pipeline (the brief
  requires it); this is the main open performance finding.
- Latency varies between runs on this laptop: p4 retrieval P50 was 3.5 s in the morning run and 6.6 s in
  this one, same code path and hardware.
- Cache layer (no LLM, FakeRedis fallback, labelled): cold P50 3,525 ms, warm P50 19 ms, warm hit rate 1.00.

**Not measured (pending, needs quota or a server):** real-world answer metrics, RAGAS on both sets, the
full-pipeline cold/warm cache run, and every real-Redis test. Commands are in `docs/COMPLIANCE.md`.
