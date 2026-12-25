# Kaveri AI, backend

The API behind Kaveri AI: accounts, answers from files, agents, model training, plans and payments. Python 3.12, FastAPI, Supabase. It runs on Render. The website is a separate repository, [File_Tune](https://github.com/Sree6301/File_Tune).

## Run it on your computer

You need Python 3.12. No keys are needed; accounts and files stay in `data/`.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

Optional settings go into `.env`; copy `.env.example`. Run the tests with `.venv\Scripts\python -m pytest`.

## Put it online

Follow [DEPLOYMENT.md](DEPLOYMENT.md). It covers this API, the website, Supabase, Google sign-in and Razorpay.

## Where things are

| Path | What it holds |
| --- | --- |
| `app/` | Start-up, settings, security middleware |
| `kaveri_core/workspace_*.py` | Assistants, agents, questions, publishing |
| `kaveri_core/dataset_rows.py` | Reads training rows from any supported file |
| `kaveri_core/training*.py`, `kaggle_jobs.py` | Training runs on Kaggle, Colab or a computer |
| `kaveri_core/templates/` | The code inside the training notebooks |
| `kaveri_core/plans.py`, `billing*.py` | Plans, limits, Razorpay |
| `supabase/setup.sql` | The whole database, safe to run again |
