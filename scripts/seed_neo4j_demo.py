"""Seed TRACE's existing demo graph into the configured Neo4j Aura database."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.demo_runtime import get_graph
from app.neo4j_service import neo4j_is_configured, seed_demo_graph


async def main() -> None:
    if not neo4j_is_configured():
        raise SystemExit("Set the real NEO4J_PASSWORD in backend/.env first.")
    if not await seed_demo_graph(get_graph()):
        raise SystemExit("Neo4j Aura graph seed failed.")
    print("TRACE demo graph seeded into Neo4j Aura.")


if __name__ == "__main__":
    asyncio.run(main())
