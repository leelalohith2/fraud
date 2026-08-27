# AI Fraud Intelligence Command Center — Streamlit Ready

A professional Streamlit-based financial fraud monitoring and investigation dashboard with a local hybrid fraud engine and integrated **AI Investigation Copilot**.

## Demo login
- **Username:** `admin`
- **Password:** `12345678` (8 characters)

The primary demo login is `admin` / `12345678`. Additional registered accounts can be created from the login screen with passwords of at least 8 characters.

## Main repairs and upgrades
- Updated demo authentication to use an 8-character password: `admin` / `12345678`. The login screen also supports a demo operator identities.
- Rebuilt sidebar navigation with visible grouped navigation buttons for all 19 pages.
- Fixed page routing so navigation does not fall back to Command Center.
- Preserved and upgraded the AI Investigation Copilot.
- Added AI quick actions, investigation context, chat history, and data-grounded answers.
- Added Command Center AI Investigation Engine card and direct-open button.
- Improved responsive dashboard layout and reduced cramped KPI/header layouts.
- Preserved fraud scoring, analytics, model evaluation, simulator, investigation, network, cases, and reports.
- Added safer case creation/status updates and duplicate active-case prevention.
- Upgraded the AI Investigation Copilot into an online-first Copilot using the OpenAI Responses API when `OPENAI_API_KEY` is configured, with a transparent local data-grounded fallback.
- Used project-relative paths for Streamlit Cloud compatibility.

## Navigation
1. Command Center
2. Live Monitoring
3. Alert Center
4. Investigation
5. Fraud Network
6. Customer Risk Profile
7. Transaction Simulator
8. What-If Analysis
9. Explainable AI
10. Geospatial Detection
11. Analytics
12. Model Performance
13. Model Comparison
14. Forecasting
15. AI Investigation Copilot
16. Transaction Simulator / Operations
17. Case Management
18. Reports
19. Settings
20. About

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## GitHub / Streamlit Community Cloud
The repository root must contain:

```text
app.py
requirements.txt
README.md
backend/
.streamlit/
```

On Streamlit Community Cloud select:
- **Branch:** `main`
- **Main file path:** `app.py`

The demo login is `admin` / `12345678`. Online AI requires `OPENAI_API_KEY` in Streamlit Secrets; local fallback works without it.

## Validation performed
- `python -m py_compile app.py backend/engine/*.py` — passed.
- `python -m compileall .` — passed.
- Backend generation and hybrid fraud scoring — passed for 600 transactions.
- Analytics functions — passed.
- PDF and Excel report generation — passed.

The build environment used for this repair did not have network access and did not contain Streamlit itself, so a full Streamlit browser session could not be launched here. The source code and backend were statically compiled and the backend/report stack was smoke-tested successfully.


## Latest UI and Navigation Fixes

- Separate executive KPI cards for Command Center, Live Monitoring, and Alert Center.
- Model Performance and Model Comparison now use distinct layouts and purposes.
- AI Investigation Copilot retained and redesigned without sparkle/star iconography.
- Case Management uses stable form state and remains on the Case Management page after submission.
- Added Enter-to-next-field keyboard assistance where Streamlit/browser frame access permits it.
- Shared fraud dataset remains the source for dashboard metrics and analytics.
- Responsive cybersecurity UI and Streamlit Cloud-compatible project structure preserved.

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Demo login: `admin` / `12345678`

## Repair notes

This version preserves the existing fraud engine and pages while improving login layout stability, session-state handling, navigation presentation, forecast wording/handling, dashboard refresh behavior, and enterprise UI styling. The live dashboard reports only real indexed transactions plus explicitly simulated transactions; it does not inflate counters merely because time has elapsed.


## Online AI Investigation Copilot

The Copilot is online-AI-first and uses the current application's fraud metrics, highest-risk transactions,
customers, merchants, and selected investigation context as grounding data. If no API key is configured or
the online provider is temporarily unavailable, it transparently falls back to the local data-grounded assistant.

### Streamlit Cloud secret

Add the following to **Settings → Secrets**:

```toml
OPENAI_API_KEY = "YOUR_OPENAI_API_KEY"
OPENAI_MODEL = "gpt-4.1-mini"
```

Never commit the real API key to GitHub. The included `.streamlit/secrets.toml.example` contains placeholders only.

### Live Command Center

The Command Center automatically creates one explicitly simulated transaction approximately every 4 seconds
while the Command Center is open. KPI values are recalculated from those simulated records. The refresh loop
stops automatically when navigating to another page. This is demonstration/simulation activity, not a bank connection.


## Login and account creation
- Select **CREATE ACCOUNT** on the login screen to register a user with Full Name, Username, User ID, Email, Role, and an 8+ character password.
- After registration, the user can sign in using **either the Username or the User ID** plus the password.
- Demo account: `admin` or `ADM-001` with password `12345678`.
- User-created accounts are stored in the current Streamlit session; for production multi-user persistence, connect the account store to a database.


## Online AI Copilot setup

1. Create an OpenAI API key in your OpenAI account.
2. For Streamlit Community Cloud, open your app **Settings → Secrets**.
3. Add:

```toml
OPENAI_API_KEY = "YOUR_REAL_KEY"
OPENAI_MODEL = "gpt-4.1-mini"
```

4. Save the secret and restart/redeploy the app.
5. Open **AI Investigation Copilot**. The status should change to **ONLINE AI CONNECTED**.

The key is read from Streamlit Secrets/environment variables and is never stored in `app.py`. If no key is configured, the Copilot automatically uses the local data-grounded fallback.

## Account creation

The login page supports account creation. Enter your own full name, choose a username (your name can be used), choose a unique User ID, and create a password of at least 8 characters. After registration, sign in using either the username or User ID.

Demo: `admin` / `12345678` or `ADM-001` / `12345678`.


## Final UI visibility and performance repair
- Added a final responsive viewport patch so the application header starts below Streamlit's top toolbar instead of being clipped.
- Sidebar navigation now prevents horizontal clipping and keeps group labels/buttons fully visible.
- Header status/green operational LED is kept inside the visible header area at desktop and mobile widths.
- AI Copilot response handling shows an immediate loading state for online requests and keeps local fallback responses fast.
- Alert Center remains a list/filter page without an embedded selected-alert investigation panel; use Investigation for transaction context and AI Copilot for analysis.
