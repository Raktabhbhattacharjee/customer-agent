from db import test_connection


def main():
    print("=== Agent Project ===")
    print("Checking database connection...")
    test_connection()


if __name__ == "__main__":
    main()
