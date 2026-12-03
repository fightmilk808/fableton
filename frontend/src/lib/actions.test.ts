import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { nudgeTempo, reloadSlots } from "./actions";
import { useStore } from "../store";

describe("reloadSlots", () => {
  beforeEach(() => useStore.getState().reset());
  afterEach(() => vi.restoreAllMocks());
  it("ignores a non-array body instead of poisoning the store", async () => {
    globalThis.fetch = vi.fn(async () => new Response(JSON.stringify({ ok: true }), { status: 200, headers: { "Content-Type": "application/json" } })) as typeof fetch;
    await reloadSlots();
    expect(Array.isArray(useStore.getState().slots)).toBe(true);
  });
});

describe("nudgeTempo", () => {
  beforeEach(() => useStore.getState().reset());
  afterEach(() => vi.restoreAllMocks());

  function putBodies(): unknown[] {
    const bodies: unknown[] = [];
    globalThis.fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === "PUT") bodies.push(JSON.parse(init.body as string));
      return new Response(JSON.stringify({}), { status: 200, headers: { "Content-Type": "application/json" } });
    }) as typeof fetch;
    return bodies;
  }

  it("steps from the pending tempo so presses add up before the switch lands", async () => {
    const bodies = putBodies();
    useStore.setState((prev) => ({ live: { ...prev.live, tempo: 128, tempo_target: 130 } }));
    await nudgeTempo(1);
    expect(bodies).toEqual([{ bpm: 131 }]);
  });

  it("steps from the tempo when nothing is pending", async () => {
    const bodies = putBodies();
    useStore.setState((prev) => ({ live: { ...prev.live, tempo: 128 } }));
    await nudgeTempo(1);
    expect(bodies).toEqual([{ bpm: 129 }]);
  });
});
