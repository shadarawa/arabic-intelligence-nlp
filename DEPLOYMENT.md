# Deploying the Arabic Intelligence Web Dashboard

The application uses Flask with custom HTML, CSS and JavaScript. It can run locally
or be deployed to a Python web host such as Render.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

## Publish through GitHub and Render

1. Create a public GitHub repository named `arabic-intelligence-nlp`.
2. Upload the project contents (not only the ZIP file).
3. Sign in at https://render.com/ and create a new **Web Service**.
4. Connect the GitHub repository.
5. Use the following settings:
   - Runtime: Python
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app --bind 0.0.0.0:$PORT`
6. Deploy. Render will provide a public HTTPS URL after a successful build.

Gunicorn is included in `requirements.txt`. Set a strong `SECRET_KEY` environment variable in the host dashboard. The local development server is not intended for production.

## Important deployment note

The default project stores its trained model and reports in the project directory.
Some hosting platforms use ephemeral filesystems, so retrained models may be lost
when the service restarts or redeploys. For a persistent deployment, use a persistent
disk or external model storage and configure a production secret key through
environment variables.

Never upload confidential operational data or private API keys to GitHub.


## Import directly into Replit (ZIP workflow)

1. Open https://replit.com/import.
2. Select **ZIP** and upload the project archive.
3. Open the imported project. The `.replit` file sets `python app.py` as the run command.
4. Press **Run** and open the Webview preview.
5. To obtain a shareable public URL, choose **Publish** or **Deploy** in Replit. Availability and pricing depend on the current Replit plan.

The Flask app is configured to listen on `0.0.0.0` and the platform's `PORT`.
