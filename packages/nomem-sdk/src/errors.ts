/**
 * An error response from the NoMem HTTP API: `{"error", "code"[, "field"]}`.
 * `code` is one of `invalid_input`, `unauthorized`, `forbidden`, `not_found`,
 * `too_large`, `busy` or `internal` (see docs/server.md).
 */
export class NoMemError extends Error {
  readonly status: number;
  readonly code: string;
  readonly field?: string;

  constructor(status: number, code: string, message: string, field?: string) {
    super(message);
    this.name = "NoMemError";
    this.status = status;
    this.code = code;
    this.field = field;
  }
}
