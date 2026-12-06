# Business Research Agent

An AI-powered business research agent built with Python and the official **Google Gemini SDK (`google-genai`)** using **Google Search grounding** (with a live DuckDuckGo web search fallback) and **four built-in safety guardrails**. Given a company name, it retrieves live public web sources, verifies URLs and factual claims against source excerpts, separates verified facts from strategic recommendations, and generates a one-page executive brief in both **Markdown** and **PDF**.

## Features
- **Live Web Grounding & Source Verification:** Uses `google-genai` (`types.Tool(google_search=types.GoogleSearch())`) or live DuckDuckGo web search, verifies HTTP reachability, deduplicates URLs, and audits claims against fetched page excerpts.
- **Fact vs. Analysis Separation:** Clearly separates verified company facts from analyst recommendations (three tailored growth opportunities) and flags unverified details.
- **Dual Output:** Saves a concise one-page brief as both `.md` and `.pdf` in `reports/`.
- **Four Safety Guardrails (`guardrails.py`):**
  1. **Step Limit (`MAX_AGENT_STEPS`):** Stops execution cleanly if the agent reaches the configured step cap.
  2. **Allowed-Tool List (`ALLOWED_TOOLS`):** Explicit allowlist of permitted tools; any unlisted tool call is blocked.
  3. **Cost Cap (`MAX_RUN_COST_USD`):** Tracks estimated token-based API usage per run and blocks further API calls when the budget is exceeded (clearly labeled as an estimate when exact provider billing data is unavailable).
  4. **Human Approval (`require_human_approval`):** Requires explicit `yes`/`y` confirmation before any external write, send, or publish action (never auto-approves).

## Project Structure
```text
Business-Research-Agent/
├── main.py               # CLI entry point & guardrail demo (--demo-guardrails)
├── guardrails.py         # Step limit, allowed-tool list, cost cap, human approval
├── research_agent.py     # Gemini + web search grounding, claim audit & guardrails
├── report_generator.py   # One-page Markdown and A4 PDF brief generator
├── tests/
│   └── test_guardrails.py # Automated unit & integration tests for all 4 guardrails
├── requirements.txt      # Python dependencies
├── .env.example          # Environment & guardrail configuration template
├── .gitignore            # Excludes .env, .venv, and generated reports
├── README.md             # Setup, configuration, and guardrail demonstrations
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

3. **Configure your `.env` file:**
   Copy `.env.example` to `.env` and add your Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey):
   ```powershell
   Copy-Item .env.example .env
   ```
   `.env` options:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite

   # Guardrails Configuration
   MAX_AGENT_STEPS=10
   MAX_RUN_COST_USD=0.10
   ALLOWED_TOOLS=google_search,duckduckgo_search,http_fetch,gemini_generate,save_report
   ```

## Usage

Run interactively:
```powershell
.\.venv\Scripts\python.exe main.py
```

Pass a company name directly:
```powershell
.\.venv\Scripts\python.exe main.py "Zoho Corporation"
```

Request an external publish/send step (requires explicit human approval):
```powershell
.\.venv\Scripts\python.exe main.py "Zoho Corporation" --publish
```

## Guardrail Demonstrations & Automated Tests

Run the built-in demonstration of all four guardrails (step limit stop, allowed vs. blocked tool, cost cap stop, and human approval vs. rejection):
```powershell
.\.venv\Scripts\python.exe main.py --demo-guardrails
```

Run the automated test suite:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Agent Evaluation (Quest 3)

Evaluate the live agent against the 10-question dataset (`eval_dataset.json`) and export metrics to `reports/evaluation_results.xlsx`:
```powershell
.\.venv\Scripts\python.exe evaluate_agent.py
```

The generated Excel workbook contains:
- **Evaluation Results:** Question ID, Test Question, Expected Answer, Actual Answer, Accuracy Score (`0.00`–`1.00`), Execution Time (`s`), Token Usage, Estimated or Actual Cost, Pass/Fail (`PASS >= 0.70`), and Source References.
- **Summary:** Overall accuracy, Pass/Fail count, total/average execution time, total tokens, total estimated cost, scoring rubric, and cost estimation disclaimer.
