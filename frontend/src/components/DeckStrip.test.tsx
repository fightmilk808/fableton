import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DeckStrip } from "./DeckStrip";
import { applyMessage, emptyLiveState, useStore } from "../store";

function mockFetch() {
  const calls: { url: string; method?: string; body?: unknown }[] = [];
  globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = input.toString();
    calls.push({ url, method: init?.method, body: init?.body ? JSON.parse(init.body as string) : undefined });
    return new Response(JSON.stringify(url === "/api/slots" ? [] : { ok: true }), { status: 200, headers: { "Content-Type": "application/json" } });
  }) as typeof fetch;
  return calls;
}

describe("DeckStrip", () => {
  beforeEach(() => {
    useStore.getState().reset();
    applyMessage({ type: "live", state: { ...emptyLiveState(), connected: true, template_ok: true, reason: null } });
  });
  afterEach(() => vi.restoreAllMocks());

  it("stem toggle mutes that stem, reflecting current state", async () => {
    const calls = mockFetch();
    render(<DeckStrip deck={1} />);
    fireEvent.click(screen.getByRole("button", { name: "Deck 2 Drums" }));
    await vi.waitFor(() => expect(calls.length).toBe(1));
    expect(calls[0]).toEqual({ url: "/api/decks/1/stems/1/mute", method: "PUT", body: { on: true } });
  });

  it("pitch plus and minus change the focused slot's pitch", async () => {
    const calls = mockFetch();
    useStore.getState().setSlots([{ deck: 0, scene: 0, track_id: 1, phrase_index: 0, pitch: 2, state: "ok", title: "Song", camelot: "8A" }]);
    render(<DeckStrip deck={0} />);
    expect(screen.getByText("+2")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Deck 1 pitch up" }));
    await vi.waitFor(() => expect(calls.length).toBe(1));
    expect(calls[0]).toEqual({ url: "/api/decks/0/pitch", method: "PUT", body: { semitones: 3, scene: 0 } });
  });

  it("mute and solo buttons hit the deck routes", async () => {
    const calls = mockFetch();
    render(<DeckStrip deck={7} />);
    fireEvent.click(screen.getByRole("button", { name: "Mute deck 8" }));
    fireEvent.click(screen.getByRole("button", { name: "Solo deck 8" }));
    await vi.waitFor(() => expect(calls.length).toBe(2));
    expect(calls.map((c) => c.url)).toEqual(["/api/decks/7/mute", "/api/decks/7/solo"]);
  });
});
