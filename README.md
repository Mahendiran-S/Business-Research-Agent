# Business Research Agent

An AI-powered business research agent built with Python and the official **Google Gemini SDK (`google-genai`)** using **Google Search grounding**. Given a company name, it retrieves live public web sources, verifies URLs, separates verified facts from strategic recommendations, flags unverified details, and generates a one-page executive brief in both **Markdown** and **PDF**.

## Features
- **Live Web Grounding:** Uses `google-genai` (`types.Tool(google_search=types.GoogleSearch())`) to retrieve current public information rather than relying solely on model memory.
- **Source Verification:** Resolves grounding redirect links to final destination URLs and checks HTTP reachability (`requests`), flagging unverified or missing details explicitly.
- **Fact vs. Analysis Separation:** Clearly separates verified company facts (overview, products/services, target customers, online presence) from analyst recommendations (three tailored growth opportunities).
- **Dual Output:** Saves a concise one-page brief as both `.md` and `.pdf` in `reports/`.
- **Safe Secrets Handling:** Loads `GEMINI_API_KEY` from `.env` (never hardcoded; `.env` is excluded via `.gitignore`).

## Project Structure
```text
Business-Research-Agent/
├── main.py               # CLI entry point
├── research_agent.py     # Gemini + Google Search grounding & URL verification
├── report_generator.py   # Markdown and PDF one-page brief generator
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variable template
├── .gitignore            # Excludes .env, .venv, and generated reports
├── README.md             # Setup and usage instructions
└── reports/              # Output directory for generated briefs
```

## Setup Instructions

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure your Gemini API key:**
   Copy `.env.example` to `.env` and replace the placeholder with your real key from [Google AI Studio](https://aistudio.google.com/apikey):
   ```powershell
   Copy-Item .env.example .env
   ```
   Then edit `.env`:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

## Usage

Run interactively:
```powershell
python main.py
```
Or pass a company name directly:
```powershell
python main.py "Zoho Corporation"
```

Generated briefs are saved to `reports/<company_name>_brief.md` and `reports/<company_name>_brief.pdf`.
