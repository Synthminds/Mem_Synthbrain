# Dry Run by Default

Every write path defaults to a plan that writes nothing; committing is an explicit, gated step. This makes a large ingestion safe to inspect before it touches the store.
