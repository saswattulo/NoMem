import { NoMemError } from "./errors.js";
import type {
  AddMessageInput,
  AddMessageOptions,
  AddMessagesResult,
  CallScope,
  ClientOptions,
  Conflict,
  ConflictsResult,
  ContextOptions,
  ContextResult,
  EraseUserResult,
  Fact,
  FactsOptions,
  FactsResult,
  ForgetMessageResult,
  HealthResult,
  PinFactOptions,
  Role,
  SearchHit,
  SearchOptions,
  SearchResult,
  StatsResult,
  StoredMessage,
} from "./types.js";

type Query = Record<string, string | number | boolean | undefined>;

function toQueryString(params: Query): string {
  const q = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined) q.set(key, String(value));
  }
  const s = q.toString();
  return s ? `?${s}` : "";
}

/** A thin HTTP client for a running `nomem serve` instance. No LLM, no retrieval logic: every call is one JSON request. */
export class NoMemClient {
  private readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly defaultUserId?: string;
  private readonly defaultSessionId?: string;
  private readonly defaultScope?: "session" | "user";
  private readonly timeoutMs: number;
  private readonly fetchImpl: typeof fetch;

  constructor(options: ClientOptions) {
    if (!options.baseUrl) throw new Error("NoMemClient requires baseUrl");
    this.baseUrl = options.baseUrl.replace(/\/+$/, "");
    this.apiKey = options.apiKey;
    this.defaultUserId = options.userId;
    this.defaultSessionId = options.sessionId;
    this.defaultScope = options.scope;
    this.timeoutMs = options.timeoutMs ?? 30_000;
    const impl = options.fetch ?? globalThis.fetch;
    if (!impl) {
      throw new Error(
        "No global fetch found; pass { fetch } to NoMemClient (e.g. from undici or node-fetch) on older runtimes",
      );
    }
    this.fetchImpl = impl;
  }

  private async request<T>(
    method: string,
    path: string,
    { query, body }: { query?: Query; body?: unknown } = {},
  ): Promise<T> {
    const url = `${this.baseUrl}${path}${query ? toQueryString(query) : ""}`;
    const headers: Record<string, string> = {};
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;
    let payload: string | undefined;
    if (body !== undefined) {
      headers["Content-Type"] = "application/json";
      payload = JSON.stringify(body);
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    let res: Response;
    try {
      res = await this.fetchImpl(url, { method, headers, body: payload, signal: controller.signal });
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        throw new NoMemError(0, "timeout", `request timed out after ${this.timeoutMs}ms`);
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }

    const text = await res.text();
    const data = text ? JSON.parse(text) : {};
    if (!res.ok) {
      throw new NoMemError(res.status, data.code ?? "internal", data.error ?? res.statusText, data.field);
    }
    return data as T;
  }

  private scopeQuery(scope?: CallScope): Query {
    return {
      user_id: scope?.userId ?? this.defaultUserId,
      session_id: scope?.sessionId ?? this.defaultSessionId,
    };
  }

  /** `GET /health`: server status and lock contention. No auth required. */
  health(): Promise<HealthResult> {
    return this.request<HealthResult>("GET", "/health");
  }

  /** `POST /v1/messages`: store one message. */
  addMessage(content: string, options: AddMessageOptions = {}): Promise<StoredMessage> {
    const { role, timestamp, metadata, caption, ...scope } = options;
    return this.request<StoredMessage>("POST", "/v1/messages", {
      query: this.scopeQuery(scope),
      body: { content, role, timestamp, metadata, caption },
    });
  }

  /** `POST /v1/messages` with `{"messages": [...]}`: store up to 1,000 messages at once. */
  addMessages(messages: AddMessageInput[], scope: CallScope = {}): Promise<AddMessagesResult> {
    return this.request<AddMessagesResult>("POST", "/v1/messages", {
      query: this.scopeQuery(scope),
      body: { messages },
    });
  }

  /** `DELETE /v1/messages/{id}`: delete one of the user's messages and scrub it from the file. */
  forgetMessage(id: number, scope: CallScope = {}): Promise<ForgetMessageResult> {
    return this.request<ForgetMessageResult>("DELETE", `/v1/messages/${id}`, {
      query: this.scopeQuery(scope),
    });
  }

  /** `POST /v1/context`: a token-budgeted, dated context for a query (or just recent turns and facts without one). */
  context(options: ContextOptions = {}): Promise<ContextResult> {
    const { query, maxTokens, explain, scope, ...rest } = options;
    return this.request<ContextResult>("POST", "/v1/context", {
      query: this.scopeQuery(rest),
      body: { query, max_tokens: maxTokens, explain, scope: scope ?? this.defaultScope },
    });
  }

  /** `POST /v1/search`: ranked hits with scores and the rankers that found each one. */
  search(query: string, options: SearchOptions = {}): Promise<SearchHit[]> {
    const { k, scope, ...rest } = options;
    return this.request<SearchResult>("POST", "/v1/search", {
      query: this.scopeQuery(rest),
      body: { query, k, scope: scope ?? this.defaultScope },
    }).then((r) => r.hits);
  }

  /** `GET /v1/facts`: extracted and pinned facts. Pass `history: true` to include superseded values. */
  facts(options: FactsOptions = {}): Promise<FactsResult> {
    const { history, ...scope } = options;
    return this.request<FactsResult>("GET", "/v1/facts", {
      query: { ...this.scopeQuery(scope), history },
    });
  }

  /** `POST /v1/facts`: pin a durable fact that search and conflict detection won't override. */
  pinFact(key: string, value: string, scope: PinFactOptions = {}): Promise<Fact> {
    return this.request<Fact>("POST", "/v1/facts", {
      query: this.scopeQuery(scope),
      body: { key, value },
    });
  }

  /** `GET /v1/conflicts`: memories a newer one has changed, with both dates. */
  conflicts(scope: CallScope = {}): Promise<Conflict[]> {
    return this.request<ConflictsResult>("GET", "/v1/conflicts", { query: this.scopeQuery(scope) }).then(
      (r) => r.conflicts,
    );
  }

  /** `GET /v1/stats`: message count for a user and session. */
  stats(scope: CallScope = {}): Promise<StatsResult> {
    return this.request<StatsResult>("GET", "/v1/stats", { query: this.scopeQuery(scope) });
  }

  /** `DELETE /v1/users/{user_id}`: erase everything stored for that user. Cannot be undone. */
  eraseUser(userId?: string): Promise<EraseUserResult> {
    const target = userId ?? this.defaultUserId;
    if (!target) throw new Error("eraseUser requires a userId (pass one, or set a default userId on the client)");
    return this.request<EraseUserResult>("DELETE", `/v1/users/${encodeURIComponent(target)}`);
  }
}

export type { Role };
