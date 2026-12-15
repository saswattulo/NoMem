/** A stored message's role. `system` is refused by the server. */
export type Role = "user" | "assistant" | "tool";

/** Search or context memory across one session, or every session of the user. */
export type Scope = "session" | "user";

export interface ClientOptions {
  /** Base URL of a running `nomem serve`, e.g. `http://localhost:8420`. */
  baseUrl: string;
  /** Bearer token: an admin `--api-key`, or a per-client key from `nomem keygen`. */
  apiKey?: string;
  /** Default `user_id` sent with every request that doesn't override it. */
  userId?: string;
  /** Default `session_id` sent with every request that doesn't override it. Server default: `"default"`. */
  sessionId?: string;
  /** Default `scope` for `/v1/context` and `/v1/search`. */
  scope?: Scope;
  /** Milliseconds before a request is aborted. Default 30000. */
  timeoutMs?: number;
  /** Override `fetch`, e.g. for a custom runtime or tests. Defaults to the global `fetch`. */
  fetch?: typeof fetch;
}

/** Per-call overrides for `user_id` / `session_id`, accepted by every method. */
export interface CallScope {
  userId?: string;
  sessionId?: string;
}

export interface InstructionFlag {
  [key: string]: unknown;
}

export interface StoredMessage {
  id: number;
  role: Role;
  content: string;
  timestamp: number;
  user_id: string;
  session_id: string;
  metadata?: Record<string, unknown>;
  caption?: string;
  conflicts?: Conflict[];
  flags?: string[];
  [key: string]: unknown;
}

export interface AddMessageOptions extends CallScope {
  role?: Role;
  timestamp?: number;
  metadata?: Record<string, unknown>;
  caption?: string;
}

export interface AddMessageInput {
  content: string;
  role?: Role;
  timestamp?: number;
  metadata?: Record<string, unknown>;
  caption?: string;
}

export interface AddMessagesResult {
  messages: StoredMessage[];
}

export interface ContextUsage {
  core: number;
  facts: number;
  retrieved: number;
  summary: number;
  recent: number;
  free: number;
  [key: string]: number;
}

export interface ContextResult {
  text: string;
  messages: Array<{ role: Role | "system"; content: string }>;
  tokens_used: number;
  max_tokens: number;
  usage: ContextUsage;
  explain?: unknown;
  log?: unknown;
}

export interface ContextOptions extends CallScope {
  query?: string;
  maxTokens?: number;
  explain?: boolean;
  scope?: Scope;
}

export interface SearchHit {
  id: number;
  role: Role;
  content: string;
  created_at: number;
  session_id: string;
  score: number;
  reasons?: string[];
  flags?: string[];
  [key: string]: unknown;
}

export interface SearchResult {
  hits: SearchHit[];
}

export interface SearchOptions extends CallScope {
  k?: number;
  scope?: Scope;
}

export interface Fact {
  key: string;
  value: string;
  [key: string]: unknown;
}

export interface FactsResult {
  facts: Fact[];
  pinned: Record<string, string>;
}

export interface FactsOptions extends CallScope {
  history?: boolean;
}

export interface PinFactOptions extends CallScope {}

export interface Conflict {
  older: number;
  newer: number;
  older_at: number;
  newer_at: number;
  kind: string;
  detail?: string;
  confidence?: number;
  [key: string]: unknown;
}

export interface ConflictsResult {
  conflicts: Conflict[];
}

export interface StatsResult {
  messages: number;
  user_id: string;
  [key: string]: unknown;
}

export interface EraseUserResult {
  deleted: Record<string, number>;
}

export interface ForgetMessageResult {
  deleted: number;
}

export interface HealthLock {
  waiting: number;
  max_wait_ms: number;
  held_ms: number;
  busy_errors: number;
  cached_sessions: number;
  [key: string]: unknown;
}

export interface HealthResult {
  status: "ok" | "degraded";
  version: string;
  lock: HealthLock;
  [key: string]: unknown;
}
