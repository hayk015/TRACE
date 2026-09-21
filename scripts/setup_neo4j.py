"""
TRACE Neo4j Schema Setup Script

Creates constraints, indexes, and initial schema in Neo4j.
Run this after Neo4j is started.

Usage:
    python scripts/setup_neo4j.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from neo4j import AsyncGraphDatabase
from app.config import settings


# Node labels and their unique constraints
NODE_CONSTRAINTS = {
    "Company": "id",
    "Document": "id",
    "Clause": "id",
    "Obligation": "id",
    "Policy": "id",
    "Regulation": "id",
    "Law": "id",
    "Party": "name",
    "PersonRole": "id",
    "Deadline": "id",
    "Risk": "id",
    "Finding": "id",
    "LegalSource": "id",
    "LegalRequirement": "id",
    "Action": "id",
}

# Indexes for frequently queried properties
NODE_INDEXES = [
    ("Document", "document_type"),
    ("Document", "status"),
    ("Obligation", "actor"),
    ("Obligation", "jurisdiction"),
    ("Finding", "finding_type"),
    ("Finding", "status"),
    ("Finding", "priority"),
    ("LegalSource", "jurisdiction"),
    ("LegalSource", "source_type"),
    ("Party", "jurisdiction"),
]


async def setup_neo4j():
    """Create Neo4j schema with constraints and indexes."""
    uri = settings.NEO4J_URI
    user = settings.NEO4J_USER
    password = settings.NEO4J_PASSWORD

    print("=" * 50)
    print("  TRACE Neo4j Schema Setup")
    print("=" * 50)
    print()

    try:
        driver = AsyncGraphDatabase.driver(uri, auth=(user, password))

        # Verify connectivity
        await driver.verify_connectivity()
        print("[OK] Connected to Neo4j")
        print()

        async with driver.session() as session:
            # Create uniqueness constraints
            print("Creating constraints...")
            for label, prop in NODE_CONSTRAINTS.items():
                constraint_name = f"unique_{label.lower()}_{prop}"
                query = (
                    f"CREATE CONSTRAINT {constraint_name} IF NOT EXISTS "
                    f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
                )
                await session.run(query)
                print(f"  [OK] Constraint: {label}.{prop} (unique)")

            print()

            # Create indexes
            print("Creating indexes...")
            for label, prop in NODE_INDEXES:
                index_name = f"idx_{label.lower()}_{prop}"
                query = (
                    f"CREATE INDEX {index_name} IF NOT EXISTS "
                    f"FOR (n:{label}) ON (n.{prop})"
                )
                await session.run(query)
                print(f"  [OK] Index: {label}.{prop}")

            print()

            # Create full-text search index on document content
            try:
                await session.run(
                    "CREATE FULLTEXT INDEX ft_document_content IF NOT EXISTS "
                    "FOR (n:Document|Clause|Obligation) ON EACH [n.title, n.content, n.description]"
                )
                print("[OK] Full-text index on Document/Clause/Obligation content")
            except Exception as e:
                print(f"[WARN] Full-text index: {e}")

        await driver.close()

        print()
        print("[DONE] Neo4j schema setup complete!")
        print()
        print("Relationship types used by TRACE:")
        relationships = [
            "CONTAINS", "REQUIRES", "APPLIES_TO", "SUBJECT_TO",
            "IMPLEMENTS", "CONFLICTS_WITH", "DEPENDS_ON", "EXCEPTS",
            "AMENDS", "SUPERSEDES", "MITIGATES", "TRIGGERS",
            "AFFECTS", "BELONGS_TO", "HAS_OBLIGATION", "HAS_FINDING",
        ]
        for rel in relationships:
            print(f"  - {rel}")
        print()

    except Exception as e:
        print(f"[ERROR] {e}")
        print()
        print("Make sure Neo4j is running:")
        print(f"  URI:      {settings.NEO4J_URI}")
        print(f"  User:     {settings.NEO4J_USER}")
        print("  Password: configured in backend/.env")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(setup_neo4j())
