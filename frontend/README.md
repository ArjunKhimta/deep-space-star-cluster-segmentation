# Frontend

React 19 + Vite + Tailwind CSS interface for the star cluster detector. It talks to the FastAPI backend through `/api` (proxied by Vite in development and by nginx in Docker).

| Page | Route | What it does |
|---|---|---|
| Upload | `/` | Pick an image and a confidence threshold, then run detection |
| Results | `/results` | Annotated image, detections table, downloads (PNG and JSON) |
| Metrics | `/metrics` | Precision, recall, mAP50 and mAP50-95 from the last evaluation report |

```bash
npm ci
npm run dev      # http://localhost:5173, expects the backend on http://localhost:8000
npm run build    # production build in dist/
npm run lint
```

In Docker the app is built and served by nginx; see the root `docker-compose.yml`.
