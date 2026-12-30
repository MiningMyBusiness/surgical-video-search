-- Anonymous search telemetry schema for Cloudflare D1.
-- Intentionally excludes IP addresses, cookies, video filenames, and thumbnails.

CREATE TABLE IF NOT EXISTS search_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
  query_text TEXT NOT NULL,
  expanded_wordings_json TEXT,
  scope TEXT NOT NULL,
  procedures_json TEXT,
  top1_procedure TEXT,
  encoder_source TEXT NOT NULL,
  used_llm_expansion INTEGER NOT NULL DEFAULT 0,
  model_version TEXT,
  hit_count INTEGER NOT NULL DEFAULT 0,
  top1_confidence REAL,
  top1_score REAL,
  top_confidences_json TEXT,
  top_scores_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_search_events_created_at
  ON search_events (created_at);

CREATE INDEX IF NOT EXISTS idx_search_events_query
  ON search_events (query_text);

CREATE INDEX IF NOT EXISTS idx_search_events_top1_procedure
  ON search_events (top1_procedure);

CREATE TABLE IF NOT EXISTS clip_feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
  query_text TEXT NOT NULL,
  expanded_wordings_json TEXT,
  used_llm_expansion INTEGER NOT NULL DEFAULT 0,
  scope TEXT NOT NULL,
  case_id TEXT,
  procedure TEXT,
  hit_rank INTEGER NOT NULL,
  timestamp_sec INTEGER,
  confidence REAL NOT NULL,
  cosine_score REAL NOT NULL,
  vote INTEGER NOT NULL,
  model_version TEXT
);

CREATE INDEX IF NOT EXISTS idx_clip_feedback_created_at
  ON clip_feedback (created_at);

CREATE INDEX IF NOT EXISTS idx_clip_feedback_query
  ON clip_feedback (query_text);
