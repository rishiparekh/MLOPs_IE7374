# Lab 05 — Serving a Model as an API: Flask, Docker and Cloud Run (IT Helpdesk Triage)

A port of the Flask/GCP lab from the course repo
([`Labs/API_Labs/FLASK_GCP_LAB`](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FLASK_GCP_LAB)).
That lab trains a RandomForest on Iris, serves it from Flask, containerizes it and
deploys it to Cloud Run, then calls it from a Streamlit page. I kept the whole
pipeline and swapped the application: instead of Iris, this serves the **IT helpdesk
ticket router from [Lab 04](../Lab_04)**.

## Why reuse Lab 04 (the recommendation)

Lab 04 asked *how do you adapt a pretrained model, and what does each way cost?* It
compared zero-shot, few-shot, full fine-tuning, LoRA and QLoRA on one task, and ended
with a table. A table is not a deliverable. **This lab ships the winner**, which is the
natural next question and the one the upstream lab is really about.

The fit is good because of what LoRA produces. Upstream's artifact is a 164 KB
`model.pkl`; mine is a **3.8 MB adapter on a frozen 135M base**, and that difference is
the whole lesson the Iris lab cannot teach:

| | upstream (Iris) | here (Lab 04's router) |
|---|---|---|
| artifact | `model.pkl`, 164 KB | `lora_r8.pt`, 3.8 MB + a 270 MB frozen base |
| training | 0.13 s | 91 s |
| load at startup | instant | 1.4 s in the container |
| per request | 3.5 ms | 154 ms on 2 vCPU |
| container image | 2.74 GB | 2.13 GB (torch + the baked-in base model) |
| the real question | does it predict? | does it *start* fast enough, fit in memory, and stay warm? |

The upstream column is measured, not guessed. I trained
`RandomForestClassifier(n_estimators=100, random_state=42)` on Iris with upstream's split
and timed one `predict`, and I built upstream's image recipe (`FROM python:3.9` plus its
four requirements) to weigh it.

**That last row was the surprise, and it is backwards from what I expected.** Upstream's
image is *larger* than mine — 2.74 GB to serve a 164 KB model, against 2.13 GB to serve a
135M-parameter one. Two reasons, and neither has anything to do with the model: `FROM
python:3.9` is the full image, about 1 GB before a single dependency, where
`python:3.13-slim` is roughly a tenth of that; and upstream installs `streamlit` and
`pandas` into the serving image although only the local UI and the training script use
them. The lesson I took from measuring it is that image size is mostly a packaging
decision, not a model-size one — which is why this lab has a separate
`requirements-serve.txt` and a slim base.

Of the five Lab 04 methods, **LoRA is the right one to serve**:

- **not full fine-tuning** — identical accuracy (0.903 vs 0.900 in Lab 04), but you ship
  a 425 MB checkpoint instead of 3.8 MB.
- **not QLoRA**, even though it scored highest (0.937). Its 4-bit base genuinely does shrink
  the resident weights, so this one is a real trade-off rather than a free win — but it loses
  on both halves. *Compute:* `merge_lora` refuses a quantized base, so every request pays
  `QuantLinear`'s dequantize-back-to-fp32 plus the adapter matmuls, forever. *Memory:* Lab 04's
  `quantize_linears` quantizes a model that is already loaded in fp32, so the startup peak —
  which is what a Cloud Run memory limit actually has to cover — does not drop. You would have
  to ship weights that are already in 4 bits to collect that saving. And Lab 04 called the
  3-point accuracy edge within noise on a 100-ticket test set.
- **not prompting** — 44-45% accuracy is not worth deploying, and k=4 few-shot sends a
  ~510-token prompt per request.

LoRA also merges. `merge_lora()` folds `(alpha/r)·B·A` into the frozen weights at startup,
so after loading there are no adapter layers left and a request costs one plain forward
pass. The adapter stays a separate small file on disk — which is the point — and is merged
only in memory.

**What could not be reused:** Lab 04 gitignored its `artifacts/`, so no adapter file exists
in the repo. `src/train.py` here re-runs that exact configuration and commits the result,
the way upstream commits `model.pkl`.

## Objectives

The upstream lab has no objectives section, just a setup procedure and a video. Reading
the procedure, it teaches the path from a trained model to something other people can call:

1. **Train and serialize** a model to a file (`src/train.py` → `model/lora_r8.pt`)
2. **Serve it over REST** behind Flask (`src/main.py`)
3. **Containerize** it so it runs the same anywhere (`Dockerfile`)
4. **Deploy to serverless** on Cloud Run, which scales to zero
5. **Call it from a client** that knows nothing about the model (`streamlit_app.py`)

## The task

The same one as Lab 04: route a support ticket to one of five queues —
`account_access`, `network`, `hardware`, `software`, `email`.

```
POST /predict   {"text": "My Outlook inbox is not receiving new messages since this morning"}

{
  "category": "email",
  "confidence": 0.9999,
  "scores": {"account_access": 0.0, "network": 0.0, "hardware": 0.0,
             "software": 0.0001, "email": 0.9999}
}
```

`GET /health` answers without touching the model, and `GET /info` reports which adapter is
loaded and what it scored. Scores are a softmax over the five category names at the
next-token position — the same read-out Lab 04 scored every method with.

## Layout

| file | what it is |
|---|---|
| `src/train.py` | trains the LoRA adapter on Lab 04's tickets, writes `model/` |
| `src/predict.py` | loads base + adapter, merges, classifies one ticket |
| `src/main.py` | the Flask app: `/predict`, `/health`, `/info` |
| `src/model_utils.py` | trimmed copy of Lab 04's — model loading and the read-out |
| `src/tickets.py` | labels and the prompt, copied from Lab 04 verbatim |
| `src/lora.py` | copied unchanged from Lab 04 |
| `src/test_api.py` | pokes a running server (local or deployed) |
| `model/lora_r8.pt` | the 3.8 MB adapter, committed |
| `model/adapter_meta.json` | rank, alpha, targets, labels, accuracy |
| `tests/test_app.py` | the API contract, against a stubbed model (fast) |
| `tests/test_predict.py` | the real model end to end (marked `slow`) |
| `Dockerfile` | python:3.13-slim + CPU torch + the baked-in base model |
| `streamlit_app.py` | the client UI |
| `../.github/workflows/lab05_tests.yml` | CI: the fast tests on every push touching `Lab_05/` |

### On the copied files

`lora.py`, `tickets.py` and the used half of `model_utils.py` are copies, not imports. The
Docker build context is `Lab_05/`, so `../Lab_04` does not exist inside the image — an
import would work locally and fail in the container. `tickets.py` in particular is copied
**verbatim**: the adapter was trained on prompts from `zero_shot_prompt`, and serving a
slightly different prompt is the classic train/serve skew bug. It does not crash, the
accuracy just quietly drops. `predict.py` also refuses to start if the adapter's labels do
not match the code's, for the same reason.

## Running it

```bash
pip install -r requirements.txt
```

**1. Train the adapter** (~90 s on CPU; only needed if you want to reproduce it, the
adapter is committed):

```bash
python src/train.py
```

It reads `../Lab_04/data/tickets.csv` rather than keeping a second copy of the dataset
that could drift. Pass `--data` to point it elsewhere.

**2. Run the tests:**

```bash
python -m pytest tests -v              # 16 tests, ~25 s
python -m pytest tests -m "not slow"   # 12 fast ones, no model load
```

CI runs the second command, following Lab 02's per-lab workflow pattern. The `slow` tests
are left out there because they would pull the 270 MB base model from the Hugging Face hub
on every push, to re-check something Lab 04 already established. Note that even the fast
tests need torch installed — they stub the *model*, not the import — which is why the
workflow installs `requirements-serve.txt`.

**3. Run the API and call it:**

```bash
python src/main.py          # one terminal
python src/test_api.py      # another
```

**4. The UI:**

```bash
streamlit run streamlit_app.py
```

Put the API URL in the sidebar (it defaults to `http://127.0.0.1:8080`, and also reads
`API_URL`).

### In Docker

```bash
docker build -t ticket-triage:local .
docker run --rm -p 8080:8080 ticket-triage:local
python src/test_api.py
```

Note that gunicorn does not run on Windows, so the container is the only way to exercise
the production server locally. `python src/main.py` uses Flask's development server.

## Deploying to Cloud Run

Run these **from `Lab_05/`** — `gcloud builds submit` uploads the current directory as the
build context, and from the repo root it would find no Dockerfile.

These are the real commands, and **running them creates billable resources in your
project.** Costs are small at this scale — Cloud Run scales to zero and bills only for
request time — but they are not zero.

The service is deployed **private**, which is Cloud Run's default. Upstream passes
`--allow-unauthenticated`; this lab does not. See
[Why this one is not public](#why-this-one-is-not-public) below.

Set your project once and let the rest of the commands read it. This repo is public, so
the actual ID stays out of the file — fill in your own:

```bash
export PROJECT_ID=your-project-id       # PowerShell: $env:PROJECT_ID = "your-project-id"
export REGION=us-east1
```

I pointed these at a project of my own in `us-east1` and enabled the three APIs below on
it, but stopped there — see the first caveat. The `services enable` line is still listed
because it is what you need on a fresh project, and it is harmless to re-run.

```bash
gcloud auth login
gcloud config set project $PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
```

```bash
gcloud artifacts repositories create ml-labs --repository-format=docker --location=$REGION
```

```bash
gcloud builds submit --tag $REGION-docker.pkg.dev/$PROJECT_ID/ml-labs/ticket-triage
```

```bash
gcloud run deploy ticket-triage --image $REGION-docker.pkg.dev/$PROJECT_ID/ml-labs/ticket-triage --region $REGION --memory 2Gi --cpu 2 --timeout 120 --concurrency 4 --max-instances 3
```

The service is private, so a plain `requests.post` to the URL it prints gets a 403. Run a
local authenticated proxy instead, in its own terminal:

```bash
gcloud run services proxy ticket-triage --region $REGION --port 8080
```

That listens on `http://localhost:8080` and signs each request with your credentials, so
both clients work against the deployed service **unchanged** — `test_api.py` defaults to
that address, and so does the Streamlit sidebar:

```bash
python src/test_api.py
```

For a one-off check without the proxy, pass an identity token:

```bash
curl -H "Authorization: Bearer $(gcloud auth print-identity-token)" https://ticket-triage-XXXXXXXX.us-east1.run.app/info
```

### Why those flags

- `--memory 2Gi` — the default is 512 MiB and the container measures 812 MB resident, so
  the default OOMs on startup. This is the flag that bites when you move from a 164 KB
  `model.pkl` to a real model.
- `--cpu 2` — the model load and each forward pass are CPU-bound. Keep it equal to the
  image's `OMP_NUM_THREADS` (see the container results above); if you deploy with a
  different `--cpu`, pass a matching `--set-env-vars OMP_NUM_THREADS=N`.
- `--timeout 120` and gunicorn's matching `--timeout 120` — a cold instance loads the model
  before it can answer, and gunicorn's default 30 s would kill its own worker mid-startup.
- `--concurrency 4` — matches gunicorn's 4 threads. Letting one instance take 80 concurrent
  requests, the Cloud Run default, just queues them behind the CPU.
- `--region` — upstream omits it, which makes `gcloud` either prompt or pick for you.
- `--max-instances 3` — the default ceiling is 100. Each instance holds its own 540 MB
  copy of the model and bills for CPU while it runs, so the default is the difference
  between a small bill and a large one if anything ever hammers the endpoint.
- **no `--allow-unauthenticated`** — see below.

### Why this one is not public

`--allow-unauthenticated` grants the IAM role `roles/run.invoker` to `allUsers`: anyone
who knows the URL can invoke the service. Upstream passes it because its Streamlit client
sends a bare `requests.post` with no credentials, and a private service answers that with
a 403. It is a tutorial convenience, not an architectural requirement, and this lab skips
it for two reasons.

**The endpoint is expensive to call.** Upstream serves a 164 KB RandomForest that answers
in about 3.5 ms. Every request here runs a 135M-parameter forward pass on 2 vCPU, which
measured 154 ms — roughly 40x more work per call. A public
URL that costly is a different proposition from a public Iris classifier, and Cloud Run
will happily scale up to meet whatever traffic arrives.

**It avoids an org-policy question.** This project sits under an organization. The
constraint `constraints/iam.allowedPolicyMemberDomains` (domain restricted sharing), where
enforced, blocks exactly the `allUsers` binding that `--allow-unauthenticated` needs. Not
asking for that binding means never finding out the hard way, mid-deploy.

The cost is one extra terminal running `gcloud run services proxy`. Neither client needed
a single line changed, because both already default to `http://127.0.0.1:8080` — which is
an argument for having the URL be configuration rather than, as upstream has it, a
hard-coded constant in the source.

To publish it later, no redeploy is needed — it is an IAM change:

```bash
gcloud run services add-iam-policy-binding ticket-triage --region us-east1 --member allUsers --role roles/run.invoker
```

`gcloud run deploy --source .` does the build and deploy in one command and creates the
Artifact Registry repo itself. I wrote the steps out separately because the point of the
lab is seeing them.

**On `gcr.io`:** upstream pushes to `gcr.io/[PROJ_ID]/iris-app` and tells you to create a
repo named `gcr.io`. Container Registry was
[shut down on 18 March 2025](https://docs.cloud.google.com/container-registry/docs/deprecations/container-registry-deprecation)
and no longer accepts image writes. `gcr.io` URLs keep working only for projects whose
gcr.io-named repository now lives in Artifact Registry. For anything new, the
`REGION-docker.pkg.dev` path above is the one that works.

## Results

Measured locally (Windows, CPU-only torch, 16 threads). Cloud Run numbers will be slower
on 2 vCPU.

| | |
|---|---|
| test accuracy, 100 held-out tickets | **0.930** |
| adapter size | 3.76 MB |
| trainable weights during training | 921,600 of 135.4M (0.68%) |
| training time (20/category, 5 epochs) | 91 s |
| model load + merge at startup | 2.0 s |
| inference | ~91 ms per ticket |
| tests | 16 passed |

0.930 sits inside Lab 04's reported LoRA range (0.900 ± 0.026 over 3 seeds); this is its
seed 0. The five obvious tickets in `src/test_api.py` all route correctly at >0.99
confidence — unsurprising, since training drove the loss to 0.002, and a reason not to
read confidence as calibrated probability.

### In the container

Measured with `docker run --memory 2g --cpus 2 -e PORT=9090`, which is as close to the
Cloud Run deploy above as a laptop gets.

| | |
|---|---|
| image size | 2.13 GB |
| gunicorn boot + model load | 1.4 s |
| resident memory, idle → under load | 812 MB → 833 MB |
| inference | 154 ms per request on 2 vCPU |
| all five example tickets | routed correctly |

Three things this run actually proves, rather than assumes:

- **It works with no network at all.** `docker run --network none` still loads and predicts,
  so the baked-in model and `HF_HUB_OFFLINE=1` do what they are supposed to. Had the image
  been relying on a hub download, this is where it would have failed.
- **`$PORT` is honoured.** Passing `-e PORT=9090` moved gunicorn to 9090. That is the bug in
  upstream's `EXPOSE $PORT`, and Cloud Run chooses the port, so it matters.
- **512 MiB would not have been enough.** 812 MB resident is why the deploy needs
  `--memory 2Gi`; Cloud Run's default would OOM during startup.

One fix came out of measuring rather than reasoning: inside `--cpus 2`, torch reported
**8** threads, because it sizes its pool from the host's cores and ignores the container's
CPU quota. With gunicorn also running 4 threads, that is a lot of contention over two
cores. The Dockerfile now sets `OMP_NUM_THREADS=2`, and torch reports 2.

## What I changed from upstream

Reading upstream's code as a student, a few things stood out that I did differently:

- **`debug=True` in `app.run`.** Upstream ships it. Flask's debugger exposes an interactive
  Python console on unhandled errors, which is useful on a laptop but should not be reachable
  from a deployed URL — especially a public one. Off here.
- **The Flask development server was the production server.** Upstream has no WSGI server in
  its requirements, so the container serves from `app.run`, which Flask itself warns is not
  for production. This uses gunicorn.
- **`EXPOSE $PORT`** in upstream's Dockerfile does not expand — no `ENV` sets `PORT` at build
  time, so it lands in the image metadata as the literal string. Mine exposes 8080 and reads
  `$PORT` at run time, which is what Cloud Run actually sets.
- **`CMD ["sh", "-c", "python src/main.py --server.port $PORT"]`** — `--server.port` is a
  *Streamlit* flag, and `main.py` never parses `argv`, so it has no effect. The container
  still listens on the right port, because `main.py` reads `PORT` from the environment; the
  flag looks like it is doing the work and is not. Mine drops it.
- **The hard-coded URL.** Upstream's `streamlit_app.py` posts to the author's own deployed
  service, so a fresh clone talks to someone else's Cloud Run instance. Mine takes the URL
  from the sidebar or `API_URL`.
- **No input validation.** Upstream's `/predict` does `float(data['...'])` on the request body,
  so a missing key or a non-numeric value is a 500. Here bad input is a 400 with a message, and
  there are tests for it.
- **Unpinned, duplicated requirements** (`pandas` twice, no versions). Pinned here, and split
  into local vs serving so the image does not carry streamlit and pytest.
- **`FROM python:3.9`** is the full image, ~1 GB before anything is installed. `python:3.13-slim`
  plus the explicit CPU torch wheel is how a 135M-parameter model still ships in a smaller
  image than upstream's RandomForest — see the measurement at the top.
- **Registry.** `gcr.io` → Artifact Registry, as above.

## Caveats

- **I have not deployed this.** Every command in the Cloud Run section is written from the
  current GCP docs, and the container is verified locally down to the memory limit and the
  `$PORT` handling — but the deploy itself bills a real project, so it is left to whoever
  runs the lab. Nothing below the Docker step has been executed against GCP, which means
  the Cloud Run timings in this README are the container's, not the cloud's.
- **Cold starts are the honest weak point.** A ~2 GB image that scales to zero means the
  first request after an idle period pays for an image pull plus the model load. For
  something user-facing you would set `--min-instances 1`, which costs money continuously,
  and the trade-off between that and cold-start latency is the actual production decision.
- **One instance holds one model.** `--workers 1` is deliberate: four gunicorn workers would
  be four 540 MB copies. Scaling here means more instances, not more workers.
- **Accuracy is inherited, not re-established.** The 0.930 is on Lab 04's 100 hand-written
  test tickets with one seed. All of Lab 04's caveats about dataset size still apply; this
  lab's contribution is the serving path, not the model.
- **IAM is the only thing in front of this.** The service is private, so Cloud Run's IAM
  check is the authentication — the app itself has none, and no rate limiting either. That
  is enough to keep it off the open internet, but a real triage service would want per-caller
  identity and quotas, via an API gateway or a service account per client. The
  2000-character cap in `main.py` is a speed bump, not a defence.
- **The base model is baked into the image.** That makes cold starts predictable and the
  build reproducible, but it also means a 270 MB rebuild to change one line of `main.py`
  — the layer ordering in the Dockerfile keeps that to the final COPY, not the whole image.
