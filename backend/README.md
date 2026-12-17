# TRACE backend

The backend implementation is in `app/core/` and is started through `app.main:app`. It uses PostgreSQL for durable document intelligence, Neo4j for graph persistence, and a local evidence retrieval engine. See the repository root README for Docker setup and operating instructions.
