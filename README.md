# Atlas RAG

Search a private sample handbook, inspect supporting passages and compare answers across access levels.

**Python 3.12** · **scikit-learn** · **Local web app + JSON API**

## Quick start

```bash
git clone https://github.com/Jadon0509/Atlas-RAG.git
cd Atlas-RAG
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python server.py
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. Open [the dashboard](http://127.0.0.1:8101/). The app binds to loopback only. Use one trusted local operator. Do not expose the development server to a public network.

## Try it

Ask **How many days of annual leave do employees receive?** The answer cites HR-01. Ask **Who approves vendor renewals?** as staff and check that no manager passage is returned. To enable the manager view, set `ATLAS_MANAGER_KEY` in your local shell before starting the server and enter that value in the UI. Leave it unset to disable elevated access.

## Retrieval design

```mermaid
flowchart LR
A[Question] --> B[Filter permitted documents]
B --> C[Chunk and index]
C --> D[Rank passages]
D --> E[Extract or generate]
E --> F[Cited answer]
```

The seven fictional policies in `knowledge.json` have stable IDs, titles, scope and text. Add documents using the same schema with unique IDs. The index is rebuilt per request on permitted documents only. Unigrams and bigrams use TF-IDF weighting and cosine similarity. Return at most three passages above the 0.13 cutoff. Low similarity produces an abstention. This small lexical index can miss paraphrases.

### Optional local generation

Default mode quotes evidence without downloading a model. To generate answers, run a local Ollama instance with an installed model and set `ATLAS_MODEL` to its model name before starting the server. The adapter sends the question and permitted excerpts to the local generate endpoint. Missing citations, unknown IDs or service failures trigger extractive fallback. A valid citation ID cannot guarantee factual support. Review the excerpts. Use fictional material only. The shared manager key is a demo permission boundary, not an identity provider.

Run `python evaluate.py` for seven retrieval questions and one abstention. The supplied fixture returns 8/8 on these examples. This checks retrieval, not answer quality or generalization.

## API

```bash
curl http://127.0.0.1:8101/health
curl -X POST http://127.0.0.1:8101/api -H 'Content-Type: application/json' -d '{"question":"How many days of annual leave?"}'
```

The dashboard and API share the same Python functions. Export JSON downloads the current result. The included tests use local fixtures and require no external service.

[Harshit Singh Jadon](https://jadon0509.github.io/) · [LinkedIn](https://www.linkedin.com/in/harshit-singh-jadon-3132b3226)
