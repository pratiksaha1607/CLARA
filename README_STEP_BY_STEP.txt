# CLARA Chatbot — Online Deployment Package

This folder is ready to deploy on Render.

## What is included
- `api.py` — online chatbot API and web server
- `CLARA_v3_updated_lighter_logo.html` — your chatbot frontend, already connected to `/chat`
- `occupancy_data.json` — master occupancy data generated from your Excel
- `training_pairs_anonymized.csv` — successful question-to-occupancy examples extracted from chat logs, without user IDs
- `requirements.txt` — Python packages Render installs automatically
- `render.yaml` — optional Render configuration

## Important privacy note
Do **not** upload the original March chat Excel to a public GitHub repo because it contains user IDs/chat IDs. This package uses an anonymized training file instead.

## No-coding deployment steps

### 1. Create GitHub repository
1. Go to https://github.com
2. Click **New repository**
3. Repository name: `clara-chatbot`
4. Choose **Private** if this is internal company data
5. Click **Create repository**

### 2. Upload files
Upload all files from this folder to the GitHub repository, then click **Commit changes**.

### 3. Deploy on Render
1. Go to https://render.com
2. Sign up / log in
3. Click **New +** → **Web Service**
4. Connect your GitHub repo `clara-chatbot`
5. Use these settings:

Build Command:
```bash
pip install -r requirements.txt
```

Start Command:
```bash
uvicorn api:app --host 0.0.0.0 --port $PORT
```

6. Click **Create Web Service**
7. Wait until status becomes **Live**

### 4. Open your chatbot
Render will give you a link like:

```text
https://clara-chatbot.onrender.com
```

Open that link. Your chatbot should load directly.

## Health check
After deployment, open:

```text
https://YOUR-RENDER-LINK.onrender.com/health
```

You should see `status: ok`.

## Data summary
- Occupancy records: 314
- Anonymized training pairs: 299

## Notes
This package uses a lightweight TF-IDF matching engine, not DistilBERT, because it is much easier and more reliable to deploy on a free/basic Render server. It still uses your real master occupancy data and successful chat examples.
