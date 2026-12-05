You are working on the MongoDB layer of the AgentCircuit risk section
(agentcircuit/shared/database.py, checkpointing.py, repository.py).
MongoDB is the authoritative store for money and decisions. Use only the features
below. Do not add others without being asked.

DEPLOYMENT
- A replica set, a sharded cluster or Atlas is required. Transactions do not work
  on a standalone server.
- At startup, run `hello`. If the deployment has neither setName nor
  msg=="isdbgrid", raise MONGODB_TRANSACTIONS_REQUIRED.
- Any PyMongoError at startup becomes DATABASE_UNAVAILABLE.
- Use RISK_MONGODB_URI and RISK_MONGODB_DATABASE. Treat the URI as a SecretStr. Never log
  or print it, and never commit it.
- Connect with tz_aware=True. Use a 15 s server selection timeout and a 10 s
  connect timeout, because Atlas cold starts are slow.

DATA MODEL
- One collection per domain record type, listed in repository.COLLECTIONS.
- Every document has the shape {simulation_run_id, record_id, data}.
- Every query is scoped by simulation_run_id. Never read across runs.
- Money is integer cents in `data`. Timestamps are timezone-aware UTC.

INDEXES (create_indexes, idempotent)
- Every collection: unique (simulation_run_id, record_id).
- payment_requests and transactions: unique (simulation_run_id, data.transaction_id)
  and unique (simulation_run_id, data.idempotency_key). These enforce
  idempotency in the database.
- transactions: (simulation_run_id, data.sender_id, data.timestamp desc) and the
  same for receiver_id.
- Secondary indexes: accounts.account_status, accounts.agent_id,
  risk_reports.investigation_id, investigations.risk_report_id, audit_events.timestamp.

TRANSACTIONS AND THE RUN FENCE
- Every mutation goes through repository.atomic(run, operation).
- Step 1: upsert simulation_runs {_id: run} with $setOnInsert {version: 0},
  outside the callback.
- Step 2: inside session.with_transaction, $inc the version on that document. This
  write conflict serializes concurrent callbacks for the run. with_transaction
  retries transient errors and unknown commit outcomes.
- Step 3: read the whole run with ReadConcern("snapshot"), run the pure operation
  on a deep copy, then write only changed records (replace_one with upsert) and
  delete removed ones.
- Commit with WriteConcern("majority") and max_commit_time_ms=5000.
- The callback must be pure, bounded and retry-safe. It must make no model, network
  or research calls. It may be retried.
- Screening, account-state checks, balance changes, the transfer insert, audit
  events and the decision commit in ONE transaction.
- Reads use snapshot(run): a snapshot-read transaction.
- Map PyMongoError to ServiceError: DATABASE_TRANSACTION_FAILED for writes and
  DATABASE_UNAVAILABLE for reads. Never swallow it, and never fall back to the
  in-memory repository on a live-database failure.

CHECKPOINTS (LangGraph)
- RISK_CHECKPOINT_BACKEND=memory is the default and only works in one process.
- RISK_CHECKPOINT_BACKEND=mongodb uses MongoDBSaver (the `persistence` extra) with
  collections langgraph_checkpoints and langgraph_checkpoint_writes.
- Set a TTL index through RISK_CHECKPOINT_TTL_SECONDS (default 604800, minimum 60).
  Checkpoints hold raw model context, so they expire.
- If the URI or the package is missing, raise MONGODB_NOT_CONFIGURED or
  CHECKPOINTER_UNAVAILABLE. Never switch to memory silently.
- Never copy checkpoint contents into audit events or trace views.

WORKER LEASES
- Held payments are durable investigation records. A worker claims a lease inside
  atomic(), then closes the transaction before calling the model.
- Finalizing re-enters atomic() and checks that the same worker still holds the
  lease. Otherwise raise STALE_INVESTIGATION_WORKER.

SECURITY AND OPERATIONS
- Restrict access to the checkpoint and investigation collections. They contain
  sensitive account data.
- Operators must configure access control, retention and encryption.
- Test experiments use isolated simulation run IDs. Do not write to shared runs.

NOT IMPLEMENTED. Do not claim or add these without being asked:
- Atlas Vector Search. Account similarity is exact cosine search over learned GNN
  embeddings, not a vector index.
- Text embeddings or RAG.
- Change streams. The UI polls get_events with an event cursor.
- An incremental, indexed repository. The current unit of work reads the whole run
  and is simple but scales quadratically.
- Any shared-budget or multi-run feature.

VERIFICATION
- Run live MongoDB tests only on request. Use `--extra persistence`, and note that
  they may write records.
- Report only results you actually observed. A mock test is not a live
  verification.



  VECTOR SEARCH (planned; not implemented today)
Purpose: advisory similar-account retrieval, replacing the in-process exact cosine
search in packages/agentcircuit-ml/similarity.py. Requires Atlas, or an Atlas
deployment that supports Search. A plain replica set cannot serve $vectorSearch.

- Store one embedding per account in its own collection (for example
  account_embeddings), using the same shape: {simulation_run_id, record_id, data}.
  Keep the vector in `data.embedding`.
  Also store model_sha256, snapshot hash, dimensions (32 for the saved GNN) and
  the timestamp of the observation.
- Create the index with create_search_index, type "vectorSearch":
  - one `vector` field: numDimensions matching the model, similarity "cosine"
  - one `filter` field: simulation_run_id (add account_status only if needed)
- Query with the $vectorSearch aggregation stage:
  - always pre-filter on simulation_run_id, so no result crosses runs
  - set numCandidates above limit, and bound limit (top_k)
  - exclude the query account from results
  - return cosine score, model/snapshot hashes and observed counts
- Run it OUTSIDE repository.atomic(). It is a read-only advisory lookup and must
  never sit inside the financial transaction or the run fence.
- The search index is eventually consistent. Compare the stored snapshot hash with
  the current one and report staleness. Do not present stale results as current.
- Keep exact cosine search as the explicit default and the test oracle. Select the
  backend by a setting. If Vector Search is unavailable, raise a structured error
  (for example VECTOR_SEARCH_UNAVAILABLE). Never fall back silently.
- Results stay GRAPH_ANALYSIS / UNVERIFIED evidence. They cannot satisfy the
  verified-detector requirement for rejection or restriction.
- Scope check: the investigator tool may only use accounts inside its authorized
  scope. Reject scope escapes, as find_similar_accounts does today.
- Never log the URI or put vectors in audit events or trace views.
- Text embeddings and RAG are a separate feature. Do not add an embedding-model
  call to this path unless asked.