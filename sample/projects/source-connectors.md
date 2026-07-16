# Source Connectors

A connector implements iter_items(since): backfill passes since=None, live passes the cursor watermark. The same runner drives every source — API pulls, staged files, chat-history exports.
