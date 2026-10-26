# DrugSafe AI

Graph-neural drug–drug interaction (DDI) prediction with an evidence-verified medication query assistant.

## Setup Instructions

### Prerequisites
- Python 3.11 installed (compatible with Python 3.10 to 3.12).
- Operating System: Windows / Linux / macOS.

### Installation

1. Create and activate a virtual environment:
   ```bash
   py -3.11 -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. Upgrade pip and install dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### Running Tests

Run fast unit and integration tests (CI default):
```bash
pytest -m "not slow and not gate" --cov=src
```

Run all tests including slow real-data split leakage verification:
```bash
pytest
```

Run code formatting and linting:
```bash
ruff check .
```
