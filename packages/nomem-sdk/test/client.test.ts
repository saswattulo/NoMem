import { ChildProcess, spawn } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { NoMemClient, NoMemError } from "../src/index.js";

// Runs against a real `nomem serve` process, started here. Set NOMEM_CMD to
// override how it's launched (default: "nomem"), e.g. to point at a venv:
//   NOMEM_CMD=/path/to/venv/bin/nomem npm test

const NOMEM_CMD = process.env.NOMEM_CMD ?? "nomem";
const PORT = 8730;
const BASE_URL = `http://127.0.0.1:${PORT}`;

let server: ChildProcess;
let dbDir: string;

async function waitForHealth(client: NoMemClient, tries = 50): Promise<void> {
  for (let i = 0; i < tries; i++) {
    try {
      await client.health();
      return;
    } catch {
      await new Promise((r) => setTimeout(r, 100));
    }
  }
  throw new Error("nomem serve did not become healthy in time");
}

beforeAll(async () => {
  dbDir = mkdtempSync(join(tmpdir(), "nomem-sdk-test-"));
  server = spawn(NOMEM_CMD, ["serve", "--db", join(dbDir, "test.db"), "--port", String(PORT)], {
    stdio: "ignore",
  });
  await waitForHealth(new NoMemClient({ baseUrl: BASE_URL }));
}, 20_000);

afterAll(() => {
  server?.kill();
  rmSync(dbDir, { recursive: true, force: true });
});

describe("NoMemClient", () => {
  it("reports health with no auth", async () => {
    const client = new NoMemClient({ baseUrl: BASE_URL });
    const health = await client.health();
    expect(health.status).toBe("ok");
    expect(typeof health.version).toBe("string");
  });

  it("stores and retrieves a message, then builds context from it", async () => {
    const client = new NoMemClient({ baseUrl: BASE_URL, userId: "sdk-test-1" });
    const stored = await client.addMessage("I live in Pune.");
    expect(stored.id).toBeGreaterThan(0);
    expect(stored.content).toBe("I live in Pune.");

    const ctx = await client.context({ query: "where do I live?" });
    expect(ctx.text).toContain("Pune");
    expect(ctx.tokens_used).toBeGreaterThan(0);
  });

  it("stores a batch of messages", async () => {
    const client = new NoMemClient({ baseUrl: BASE_URL, userId: "sdk-test-batch" });
    const result = await client.addMessages([
      { content: "I like tea." },
      { content: "I work at Acme.", role: "user" },
    ]);
    expect(result.messages).toHaveLength(2);
  });

  it("searches stored messages and returns scored hits", async () => {
    const client = new NoMemClient({ baseUrl: BASE_URL, userId: "sdk-test-2" });
    await client.addMessage("My favourite colour is teal.");
    const hits = await client.search("favourite colour");
    expect(hits.length).toBeGreaterThan(0);
    expect(hits[0]).toHaveProperty("score");
  });

  it("pins and lists facts", async () => {
    const client = new NoMemClient({ baseUrl: BASE_URL, userId: "sdk-test-3" });
    await client.pinFact("timezone", "IST");
    const { pinned } = await client.facts();
    expect(pinned.timezone).toBe("IST");
  });

  it("lists conflicts after a contradicting message", async () => {
    const client = new NoMemClient({ baseUrl: BASE_URL, userId: "sdk-test-4" });
    await client.addMessage("I live in Pune.");
    await client.addMessage("I live in Berlin now.");
    const conflicts = await client.conflicts();
    expect(Array.isArray(conflicts)).toBe(true);
  });

  it("reports stats for a user and session", async () => {
    const client = new NoMemClient({ baseUrl: BASE_URL, userId: "sdk-test-5" });
    await client.addMessage("hello");
    const stats = await client.stats();
    expect(stats.messages).toBeGreaterThanOrEqual(1);
    expect(stats.user_id).toBe("sdk-test-5");
  });

  it("forgets a single message", async () => {
    const client = new NoMemClient({ baseUrl: BASE_URL, userId: "sdk-test-6" });
    const stored = await client.addMessage("delete me");
    const result = await client.forgetMessage(stored.id);
    expect(result.deleted).toBe(1);
  });

  it("erases every message for a user", async () => {
    const client = new NoMemClient({ baseUrl: BASE_URL, userId: "sdk-test-erase" });
    await client.addMessage("ephemeral");
    const result = await client.eraseUser();
    expect(result.deleted).toBeTruthy();
    const stats = await client.stats();
    expect(stats.messages).toBe(0);
  });

  it("throws a NoMemError with code and field on invalid input", async () => {
    const client = new NoMemClient({ baseUrl: BASE_URL, userId: "sdk-test-7" });
    const badRole = "system" as unknown as "user";
    await expect(client.addMessage("x", { role: badRole })).rejects.toMatchObject({
      name: "NoMemError",
      status: 400,
      code: "invalid_input",
    });
  });

  it("throws unauthorized when the server requires a key it wasn't given", async () => {
    const keyedPort = PORT + 1;
    const keyedServer = spawn(
      NOMEM_CMD,
      ["serve", "--db", join(dbDir, "keyed.db"), "--port", String(keyedPort), "--api-key", "secret123"],
      { stdio: "ignore" },
    );
    try {
      const unauthClient = new NoMemClient({ baseUrl: `http://127.0.0.1:${keyedPort}` });
      await waitForHealth(unauthClient);
      await expect(unauthClient.stats()).rejects.toBeInstanceOf(NoMemError);
      await expect(unauthClient.stats()).rejects.toMatchObject({ status: 401, code: "unauthorized" });

      const authClient = new NoMemClient({
        baseUrl: `http://127.0.0.1:${keyedPort}`,
        apiKey: "secret123",
        userId: "sdk-test-auth",
      });
      await authClient.addMessage("authorized");
      const stats = await authClient.stats();
      expect(stats.messages).toBe(1);
    } finally {
      keyedServer.kill();
    }
  }, 10_000);
});
