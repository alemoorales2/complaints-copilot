# Complaints Copilot

A **RAG system for bank complaints**: it classifies the complaint, finds the regulation that applies and drafts an answer in which every quote is checked against the legal text. When it is not sure, it hands the case to a person.

| Ready to approve | Escalated to a person |
|---|---|
| ![Draft answer with the regulation it cites](docs/demo-lista.png) | ![Complaint escalated without a draft](docs/demo-escalar.png) |

<sub>Two real complaints from the public CFPB archive. The interface is in Spanish.</sub>

## Results

| Metric | What it measures |
|---|---|
| **82.8%** accuracy | Product classifier, 11 categories, evaluated once on 35,092 complaints from months never used before |
| **1.4%** calibration error | Confidence can be read as a probability, so it works as a threshold for escalation |
| **84%** top-10 retrieval | Finds a relevant article among 5,072 fragments of five federal regulations |
| **80%** useful citations | Drafts citing an article the case needs, over 92 complaints covered by regulation |
| **6.70 €** per 1,000 complaints | About 3 seconds per answer (median) |

Targets were fixed before running the final test, which used 160 unseen complaints. Retrieval and citation labels were assigned with an LLM. Confidence intervals and every experiment are in the [full evaluation](docs/evaluacion.md) (Spanish).

## How it works

```mermaid
flowchart LR
    A[Complaint] --> B[Classify<br/>product]
    B --> C[Retrieve<br/>BM25 + embeddings]
    C --> D[Draft<br/>gpt-5.4-mini]
    D --> E{Literal quote<br/>check}
    E --> F{Review}
    F --> G[Ready]
    F --> H[To review]
    E --> I[Escalated]
```

1. **Classify.** Calibrated average of TF-IDF and `gte-modernbert-base` embeddings, each with logistic regression.
2. **Retrieve.** Hybrid search that gives more weight to the regulations of the predicted product.
3. **Draft.** The model can only cite the ten articles it receives.
4. **Check.** Code with no AI discards any quote that does not match the regulation word for word. A second model call reviews whether the cited rules solve the complaint.
5. **Decide.** Ready, to review, or escalated.

## Design choices

- **Quotes are verified by code, not by another model.** Text that does not match the regulation never reaches the user.
- **Time-based evaluation.** Train on the past, test on later months, with a final confirmation on a separate year.
- **Deduplication.** 121,394 complaints become 106,108 after removing copied templates, one of them repeated 1,744 times.
- **Model chosen by measured cost and quality.** Three LLMs compared on the same complaints.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and an Azure OpenAI resource, with `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` in `.env`.

```bash
uv sync
uv run pytest
uv run --env-file .env uvicorn complaints_copilot.api:app
```

The demo opens at <http://localhost:8000>. The [step-by-step guide](docs/evaluacion.md#cómo-reproducirlo) explains how to build the data and models first.

| Endpoint | Purpose |
|---|---|
| `POST /api/complaints` | Status, product, draft, citations and reasons |
| `GET /api/health` | Readiness |
| `GET /docs` | API documentation |

## Stack

Python · scikit-learn · sentence-transformers · Polars · FastAPI · Azure OpenAI · pytest

---

Research prototype for local use. Drafts are reviewed by a person and are not legal advice. Code under the [MIT License](LICENSE).
