# Agent Project

A Python project configured with PostgreSQL and Django dependencies managed by `uv`.

## Prerequisites

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) package manager
- PostgreSQL 17 (Installed locally at `C:\Program Files\PostgreSQL\17`)

## Starting PostgreSQL on Windows

If the PostgreSQL service is not running:
1. Open PowerShell or Command Prompt as **Administrator**.
2. Run:
   ```powershell
   net start postgresql-x64-17
   ```
   *(Alternatively: Press `Win + R`, type `services.msc`, locate `postgresql-x64-17`, and click **Start**)*

## Environment Configuration

Connection details are loaded from `.env`:

```env
DB_NAME=postgres
DB_USER=postgres
DB_PASSWORD=your_postgres_password_here
DB_HOST=localhost
DB_PORT=5432
```

> **Note**: Update `DB_PASSWORD` with the password you set during PostgreSQL installation.

## Running the Project

To run the application and test the database connection:

```powershell
uv run python main.py
```

## Django PostgreSQL Configuration (Optional)

If using Django, configure your `DATABASES` setting in `settings.py`:

```python
import os
from dotenv import load_dotenv

load_dotenv()

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.getenv("DB_NAME", "postgres"),
        "USER": os.getenv("DB_USER", "postgres"),
        "PASSWORD": os.getenv("DB_PASSWORD", ""),
        "HOST": os.getenv("DB_HOST", "localhost"),
        "PORT": os.getenv("DB_PORT", "5432"),
    }
}
```
