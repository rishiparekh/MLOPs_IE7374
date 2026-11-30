# Container for the ticket-triage API. Built by Cloud Build, run by Cloud Run.
FROM python:3.13-slim

WORKDIR /app

# Dependencies first, in their own layer: they change far less often than the
# code does, so editing src/ does not reinstall torch.
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Bake the base model into the image rather than downloading it on startup.
# Cloud Run scales to zero, so a container that fetched 270 MB from the Hugging
# Face hub would pay for that on every cold start -- and would break outright
# the day the hub is down or rate-limits us. This way the image is bigger but
# startup is a local file read.
ENV HF_HOME=/opt/huggingface
RUN python -c "\
from transformers import AutoModelForCausalLM, AutoTokenizer; \
name = 'HuggingFaceTB/SmolLM2-135M-Instruct'; \
AutoTokenizer.from_pretrained(name); \
AutoModelForCausalLM.from_pretrained(name)"

# The adapter (3.8 MB) and the serving code.
COPY model/ ./model/
COPY src/ ./src/

# HF_HUB_OFFLINE: never reach for the network at runtime, fail loudly instead
# of hanging if something is missing from the image.
# PYTHONPATH: so `main:app` and its `import predict` resolve.
# OMP_NUM_THREADS: torch does not read the container's CPU quota. Left alone it
# sizes its thread pool from the *host's* core count -- measured here, it asked
# for 8 threads inside a `--cpus 2` container, so the threads just fight each
# other over two cores. Keep this equal to Cloud Run's --cpu (override with
# `-e OMP_NUM_THREADS=` if you deploy with a different value).
ENV HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=2 \
    PORT=8080

EXPOSE 8080

# A shell is needed because $PORT is set by Cloud Run and has to be expanded at
# run time, not baked in -- but writing that as a bare shell-form CMD makes the
# shell PID 1, and it would swallow the SIGTERM Cloud Run sends on shutdown.
# JSON form plus an explicit `exec` gets both: the shell expands $PORT, then
# hands its process over to gunicorn, which receives the signal itself.
#
#  --workers 1   one copy of a 540 MB model per container, not four
#  --threads 4   handle a few requests at once; torch releases the GIL
#  --timeout 120 loading and merging takes ~2 s on a warm laptop but a cold
#                instance on 2 vCPU is slower; the default 30 s leaves no room
CMD ["sh", "-c", "exec gunicorn --bind :$PORT --workers 1 --threads 4 --timeout 120 main:app"]
