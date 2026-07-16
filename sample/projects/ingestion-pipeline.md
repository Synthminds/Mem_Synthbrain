# Ingestion Pipeline

The pipeline pulls items from a source, classifies them against the ontology, plans idempotent writes, and executes them. A resumable cursor with a frontier watermark guarantees no duplicates on re-run.
