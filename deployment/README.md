# Local deployment

Run FastAPI and the Vite development server from the repository root using the [setup instructions](../README.md#installation). Serve the reference model and metrics from `artifacts/`, or set alternate paths using the [backend environment example](../.env.example).

The [frontend build command](../frontend/README.md#tests-and-build) writes static files to `frontend/dist/`. The Vite development proxy applies only to the dev server. In a static deployment, configure a reverse proxy for `/api` or set `VITE_API_URL` before building and permit the site's origin in the API configuration. Webcam access normally requires HTTPS or a loopback origin.

## Deployment and cloud evaluation

Run `docker compose up --build -d` from the repository root. Open
http://localhost:18081 and check `/api/health` for `"model_ready": true`.

- Frontend — https://radiant-lebkuchen-d628ca.netlify.app/
- API health — https://handgesturecommands.onrender.com/health
- GitHub Actions run — https://github.com/jliu0411/handGestureCommands/actions/runs/48019598734
- Run artifact — `gesture-training-48019598734`

The public demo was verified with a live webcam gesture. The GitHub Actions
job trained a Random Forest on the HaGRID subset with seed 42 and evaluated
it on the held-out test split.

| Split | Images | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Validation | 83 | 96.39% | 0.9614 |
| Held-out test | 79 | 100.00% | 1.0000 |

The test score covers 79 images from the prepared HaGRID subset. The
artifact contains `random_forest.joblib`, `training.log`, metrics, and
confusion matrices.

## Production environment variables

| Platform | Variable | Value |
|---|---|---|
| Netlify | `VITE_API_URL` | `https://handgesturecommands.onrender.com` |
| Render | `GESTURE_CORS_ORIGINS` | `https://radiant-lebkuchen-d628ca.netlify.app` |

Set `VITE_API_URL` before building the frontend. After changing
`GESTURE_CORS_ORIGINS`, redeploy the Render service.

## Deployment costs

| Service | Cost |
|---|---|
| Render inference API | Confirm the instance plan and actual charge in Render billing. |
| Netlify frontend | Confirm any project usage charges in Netlify billing. |
| GitHub Actions training | $0 in runner charges. The run used a standard Ubuntu runner in a public repository. |