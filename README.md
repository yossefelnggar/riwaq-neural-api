# Riwaq Neural API

**Live site:** [riwaq-ar.pages.dev](https://riwaq-ar.pages.dev) · **API:** [riwaq-neural-api.vercel.app](https://riwaq-neural-api.vercel.app)

A small **Python neural retrieval service** that answers questions **only from Riwaq's own articles**.

* **No paid services.** No OpenAI key, no hosted vector DB, no GPU. Pure Python + numpy.
* **The neural part:** an Arabic-aware TF‑IDF index plus a 2‑layer MLP encoder (tanh hidden layer, 64‑d output) trained **on Riwaq's own passages** with a contrastive (InfoNCE, in‑batch negatives) objective, written from scratch in numpy with manual backprop + Adam.
* **Retrieval:** hybrid score = 0.6 × lexical cosine + 0.4 × dense cosine + title bonus, with a per‑article diversity cap.
* **Refusal gate:** a question is refused when the best match is too weak or the retrieved passages do not cover the question's content words (IDF‑weighted coverage). Refusals return the three nearest articles instead of an invented answer.
* **Every answer is grounded:** `/ask` returns the passages plus the article titles and URLs they came from.

The corpus is fetched from `https://riwaq-ar.pages.dev` at boot (RSS + section pages, paginated) and re‑indexed on demand via `POST /refresh`.

## Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | no | liveness + index stats |
| GET | `/stats` | `X-API-Key` | index stats |
| POST | `/ask` | `X-API-Key` | `{"question": "..."}` → verdict, passages, sources |
| POST | `/refresh` | `X-API-Key` | rebuild the index from the live site |

`/ask` response (abridged):

```json
{
  "answerable": true,
  "score": 0.65,
  "coverage": 0.63,
  "took_ms": 3,
  "context": "[1] اضرار مشروبات الطاقة: … — <passage>",
  "passages": [{"title": "...", "url": "https://riwaq-ar.pages.dev/post/...", "text": "..."}],
  "sources": [{"title": "...", "url": "...", "section": "طب وصحة", "snippet": "...", "score": 0.65}],
  "nearest": [{"title": "...", "url": "..."}]
}
```

## Security

* Every `/ask` and `/refresh` call needs the `X-API-Key` header (constant‑time compare). Missing/wrong key → `401`.
* CORS is locked to `https://riwaq-ar.pages.dev` and `https://riwaq-admin.pages.dev`. Any other `Origin` → `403`, before the handler runs.
* The key lives only in the host's environment (`RIWAQ_API_KEY`); it is never in this repository and never sent to a browser.

## Run locally

```bash
pip install -r requirements.txt
RIWAQ_API_KEY=dev-key uvicorn app:app --host 0.0.0.0 --port 8000
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -H 'x-api-key: dev-key' -d '{"question":"كام كافيين في مشروب الطاقة؟"}'
```

Built for رُواق (Riwaq).
