# Resumability

The cursor tracks imported ids plus a timestamp watermark that only advances past fully-resolved items. An aborted backfill resumes exactly where it stopped, re-pulling only the unresolved tail.
