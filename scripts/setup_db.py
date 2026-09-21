"""
TRACE Database Setup Script

Creates the PostgreSQL database and enables required extensions.
Run this before running Alembic migrations.

Usage:
    python scripts/setup_db.py
"""

import asyncio
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import asyncpg


async def setup_database():
    """Create the TRACE database and enable extensions."""
    # Connection parameters for the default 'postgres' database
    admin_dsn = "postgresql://postgres:postgres@localhost:5432/postgres"

    print("=" * 50)
    print("  TRACE Database Setup")
    print("=" * 50)
    print()

    try:
        # Connect to default database to create trace_db
        conn = await asyncpg.connect(admin_dsn)

        # Check if database exists
        exists = await conn.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = 'trace_db'"
        )

        if not exists:
            await conn.execute("CREATE DATABASE trace_db")
            print("[OK] Created database 'trace_db'")
        else:
            print("[OK] Database 'trace_db' already exists")

        await conn.close()

        # Connect to trace_db to enable extensions
        trace_dsn = "postgresql://postgres:postgres@localhost:5432/trace_db"
        conn = await asyncpg.connect(trace_dsn)

        # Enable uuid-ossp for UUID generation
        await conn.execute('CREATE EXTENSION IF NOT EXISTS "uuid-ossp"')
        print('[OK] Enabled "uuid-ossp" extension')

        # Enable pg_trgm for text search
        await conn.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
        print("[OK] Enabled 'pg_trgm' extension")

        await conn.close()

        print()
        print("[DONE] Database setup complete!")
        print()
        print("Next steps:")
        print("  1. cd backend")
        print("  2. alembic upgrade head")
        print()

    except asyncpg.InvalidCatalogNameError:
        print("[ERROR] Could not connect to PostgreSQL.")
        print("        Make sure PostgreSQL is running on localhost:5432")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] {e}")
        print()
        print("Make sure PostgreSQL is running and accessible.")
        print("Default connection: postgres:postgres@localhost:5432")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(setup_database())
