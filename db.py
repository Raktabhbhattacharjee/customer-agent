import os
import sys
from dotenv import load_dotenv
import psycopg

# Load environment variables from .env
load_dotenv()

DB_NAME = os.getenv("DB_NAME", "postgres")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")


def get_connection():
    """Establishes and returns a connection to PostgreSQL."""
    return psycopg.connect(
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        host=DB_HOST,
        port=DB_PORT,
    )


def test_connection():
    """Tests the PostgreSQL connection and prints diagnostic information."""
    print(
        f"Attempting to connect to PostgreSQL at {DB_HOST}:{DB_PORT} as '{DB_USER}'..."
    )

    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT version();")
                version = cur.fetchone()[0]
                cur.execute("SELECT current_database();")
                db = cur.fetchone()[0]
                print("[SUCCESS] Connected to PostgreSQL successfully!")
                print(f" - Active Database: {db}")
                print(f" - Server Version : {version}")
                return True
    except psycopg.OperationalError as e:
        err_msg = str(e)
        print("\n[ERROR] Could not connect to PostgreSQL:")
        print(f"  {err_msg}\n")

        if (
            "Connection refused" in err_msg
            or "10061" in err_msg
            or "10013" in err_msg
            or "Is the server running" in err_msg
        ):
            print(
                "Troubleshooting: PostgreSQL service appears to be stopped or unreachable."
            )
            print(
                " -> Start the Windows Service: Open PowerShell as Administrator and run:"
            )
            print("    net start postgresql-x64-17")
            print(
                " -> Or press Win+R, type 'services.msc', find 'postgresql-x64-17', and click Start."
            )
        elif "password authentication failed" in err_msg:
            print("Troubleshooting: Password authentication failed.")
            print(
                " -> Update 'DB_PASSWORD' in your .env file with your PostgreSQL password."
            )
        elif "does not exist" in err_msg:
            print(f"Troubleshooting: Database '{DB_NAME}' does not exist.")
            print(" -> Check 'DB_NAME' in your .env file or create the database.")
        else:
            print("Troubleshooting: Please verify your connection settings in .env.")
        return False
    except Exception as e:
        print(f"[ERROR] Unexpected error: {e}")
        return False
