# Deploying the app

## 0. Before going live (checklist)
- [ ] `python check_data.py CDKN2A LUSC` shows real data and the validation status you expect.
- [ ] The Validation page lists only PASS runs; cancer types without a PASS are not shown (this is automatic).
- [ ] `METHYLSCOPE_DEMO` and `METHYLSCOPE_SHOW_UNVALIDATED` are NOT set on the server (the public site must never show synthetic or unvalidated data).
- [ ] `python tests/validate.py` passes.
- [ ] Set your project name: environment variable `APP_NAME` (default "MethylScope").

## 1. Try it locally exactly as visitors will see it
    pip install -r requirements.txt
    streamlit run app.py

## 2. Data size
The app reads `data/tcga/` (annotation.parquet plus one folder per cancer type). Check the size (PowerShell):
    "{0:N1} GB" -f ((Get-ChildItem data\tcga -Recurse | Measure-Object Length -Sum).Sum / 1GB)
Plan the server disk and RAM accordingly (a few GB of RAM is enough for a handful of cancer types).

## 3. Option A - your own server / VPS (simplest for large data)
    docker build -t methylscope .
    docker run -d -p 8501:8501 -v /path/to/data/tcga:/app/data/tcga --restart unless-stopped methylscope
Put it behind HTTPS (for example Caddy or nginx with a Let's Encrypt certificate) and point your domain's DNS to the server.

## 4. Option B - Hugging Face Spaces (Docker SDK)
Create a Space with the Docker SDK, push this folder (large parquet files need Git LFS), and add this header to README.md:
    ---
    sdk: docker
    app_port: 8501
    ---
Check the current free-tier disk and memory limits before choosing this option.

## 5. Legal and privacy
- Keep the research-use-only notice (already shown on every page).
- TCGA open-access data: cite TCGA and the NCI GDC (the app's Methods page does); check the GDC data use policy.
- The app does not store gene lists, but web servers keep ordinary access logs. State this on your site if you publish a privacy notice.
- Uploads are limited to 2 MB (`.streamlit/config.toml`).
