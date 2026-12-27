# FinBase — Oracle Cloud Always Free (Ampere A1 Ubuntu ARM64) Deployment Guide

This guide deploys the complete existing FinBase Customer Support Assistant (`FastAPI + React/Vite + LangChain + gemini-3.5-flash-lite + BAAI/bge-small-en-v1.5 + Local Qdrant + BM25 + SQLite`) on an **Oracle Cloud Infrastructure (OCI) Always Free Ampere A1** Ubuntu ARM64 VM at **₹0 monthly cost**.

---

## 1. Architecture & Persistence Overview

- **Reverse Proxy & Frontend (`frontend` container):** `nginx:1.27-alpine` serves the compiled React/Vite SPA on port `80`/`443` and proxies `/api/*` (with `proxy_buffering off;` for live SSE streaming) and `/health` internally to `http://backend:8000`.
- **Backend (`backend` container):** `python:3.12-slim` (ARM64) runs `scripts/run_indexing.py --if-missing` followed by `uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 --workers 1`. Port `8000` is exposed **only** on the internal Docker bridge network.
- **Persistent Host Volumes:**
  - `${FINBASE_DATA_DIR:-/opt/finbase/data}` mounted to `/var/data` stores `finbase_policies.db`, `storage/qdrant/`, and `storage/bm25_index.json` across container recreations and VM reboots.
  - Docker named volume `hf_cache` mounted to `/app/.cache/huggingface` persists `BAAI/bge-small-en-v1.5` weights across container rebuilds.
- **Safe Initialization:** `scripts/run_indexing.py --if-missing` seeds and embeds the 326 canonical clauses from tracked `data/processed/extracted_documents.json`, `data/structured/policy_records.json`, and `data/structured/data_quality_issues.json` on first boot, then skips in milliseconds on restarts.

---

## 2. Recommended OCI Always Free VM Configuration

- **Shape:** `VM.Standard.A1.Flex` (Ampere ARM64)
- **OCPUs / RAM:** `2 OCPUs`, `12 GB RAM` *(within the Always Free 4 OCPU / 24 GB monthly quota)*
- **Image:** `Canonical Ubuntu 24.04 Minimal aarch64` (or `Ubuntu 22.04 Minimal aarch64`)
- **Boot Volume:** `50 GB`–`100 GB` *(Always Free allows up to 200 GB total)*
- **VCN Security List Ingress Rules (Stateless/Stateful):**
  - Allow TCP port `22` (`SSH`, restrict source CIDR to your IP where possible)
  - Allow TCP port `80` (`HTTP`, `0.0.0.0/0` — required for initial access & Let's Encrypt ACME)
  - Allow TCP port `443` (`HTTPS`, `0.0.0.0/0`)
  - *Do **not** open port `8000` publicly.*

---

## 3. Step-by-Step Deployment Commands on Oracle VM

### Step 1 — Connect over SSH
```bash
ssh -i /path/to/oracle-ssh-key.key ubuntu@<ORACLE_PUBLIC_IP>
```

### Step 2 — Clone Repository & Run One-Time Host Setup
```bash
git clone https://github.com/abhishek-salunkergb/finbase-customer-support-assistant.git
cd finbase-customer-support-assistant
bash deploy/setup.sh
```
*(Log out and back in once if prompted so `docker` runs without `sudo`, or continue with `deploy/deploy.sh` which auto-detects `sudo docker`.)*

### Step 3 — Configure Production `.env`
```bash
cp deploy/.env.production.example .env
nano .env
```
Set at minimum:
- `GOOGLE_API_KEY=<your-gemini-api-key>`
- `CORS_ORIGINS="http://<ORACLE_PUBLIC_IP>"` *(update to `https://<your-domain>` when enabling HTTPS)*

### Step 4 — Build & Start Containers
```bash
bash deploy/deploy.sh
```
Verify from your browser or curl: `http://<ORACLE_PUBLIC_IP>/health` and `http://<ORACLE_PUBLIC_IP>/`.

### Step 5 — Enable Free HTTPS (Once Domain DNS Points to `<ORACLE_PUBLIC_IP>`)
```bash
bash deploy/enable_https.sh <your-domain.example> <your-email@example.com>
```

### Step 6 — Persistent Data Backup
```bash
bash deploy/backup.sh
```
Creates timestamped `.tar.gz` archives under `/opt/finbase/backups/` (retaining the 7 most recent backups).
