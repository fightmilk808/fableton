import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { exchangeToken } from "./token";

describe("exchangeToken", () => {
  let calls: string[];
  beforeEach(() => {
    calls = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      calls.push(input.toString());
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as typeof fetch;
    window.history.replaceState(null, "", "/?t=abc123&x=1");
  });
  afterEach(() => vi.restoreAllMocks());

  it("sends ?t= to the backend once and strips it from the address", async () => {
    await exchangeToken();
    expect(calls).toEqual(["/api/health?t=abc123"]);
    expect(window.location.search).toBe("?x=1");
  });

  it("does nothing without a token in the address", async () => {
    window.history.replaceState(null, "", "/");
    await exchangeToken();
    expect(calls).toEqual([]);
  });
});
