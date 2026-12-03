import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Grid } from "./Grid";
import { applyMessage, emptyLiveState, useStore } from "../store";

function mockFetch() {
  const calls: { url: string; method?: string; body?: unknown }[] = [];
  globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = input.toString();
    calls.push({ url, method: init?.method, body: init?.body ? JSON.parse(init.body as string) : undefined });
    const body = url === "/api/slots" ? [] : { ok: true, pending_stems: false, stems_loaded: 4 };
    return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
  }) as typeof fetch;
  return calls;
}

describe("Grid", () => {
  beforeEach(() => {
    useStore.getState().reset();
    applyMessage({ type: "live", state: { ...emptyLiveState(), connected: true, template_ok: true, reason: null } });
  });
  afterEach(() => vi.restoreAllMocks());

  it("tapping an empty cell with a picked track calls load", async () => {
    const calls = mockFetch();
    useStore.getState().pickTrack(42);
    render(<Grid />);
    fireEvent.click(screen.getByRole("button", { name: "Deck 3 scene 2: empty" }));
    await vi.waitFor(() => expect(useStore.getState().pickedTrackId).toBeNull());
    expect(calls[0]).toEqual({ url: "/api/decks/2/scenes/1/load", method: "POST", body: { track_id: 42, phrase_index: 0 } });
  });

  it("tapping an occupied cell calls fire, tapping a playing cell calls stop", async () => {
    const calls = mockFetch();
    useStore.getState().setSlots([{ deck: 0, scene: 0, track_id: 1, phrase_index: 0, pitch: 0, state: "ok", title: "Song", camelot: "8A" }]);
    render(<Grid />);
    fireEvent.click(screen.getByRole("button", { name: /Deck 1 scene 1: Song/ }));
    await vi.waitFor(() => expect(calls.length).toBe(1));
    expect(calls[0].url).toBe("/api/cells/0/0/fire");
    const live = emptyLiveState();
    live.connected = true;
    live.template_ok = true;
    live.decks[0].playing_scenes = [0];
    applyMessage({ type: "live", state: live });
    fireEvent.click(screen.getByRole("button", { name: /Deck 1 scene 1: Song/ }));
    await vi.waitFor(() => expect(calls.length).toBe(2));
    expect(calls[1].url).toBe("/api/cells/0/0/stop");
  });

  it("tapping an empty cell with nothing picked does nothing", () => {
    const calls = mockFetch();
    render(<Grid />);
    fireEvent.click(screen.getByRole("button", { name: "Deck 1 scene 1: empty" }));
    expect(calls.length).toBe(0);
  });

  it("scene buttons fire scenes", async () => {
    const calls = mockFetch();
    render(<Grid />);
    fireEvent.click(screen.getByRole("button", { name: "Launch scene 4" }));
    await vi.waitFor(() => expect(calls[0]?.url).toBe("/api/scenes/3/fire"));
  });
});

describe("Grid between meter frames", () => {
  beforeEach(() => {
    useStore.getState().reset();
    applyMessage({ type: "live", state: { ...emptyLiveState(), connected: true, template_ok: true, reason: null } });
  });
  afterEach(() => vi.restoreAllMocks());

  function sendMeters(frames: number) {
    for (let i = 0; i < frames; i++) applyMessage({ type: "meters", song_time: i, is_playing: true, tempo: 120, meters: [0.1 * i, 0, 0, 0] });
  }

  it("keeps the same buttons in the page when meters frames arrive", () => {
    useStore.getState().setSlots([{ deck: 0, scene: 0, track_id: 1, phrase_index: 0, pitch: 0, state: "ok", title: "Song", camelot: "8A" }]);
    render(<Grid />);
    const cellButton = screen.getByRole("button", { name: /Deck 1 scene 1: Song/ });
    const launchButton = screen.getByRole("button", { name: "Launch scene 1" });
    act(() => sendMeters(5));
    expect(screen.getByRole("button", { name: /Deck 1 scene 1: Song/ })).toBe(cellButton);
    expect(screen.getByRole("button", { name: "Launch scene 1" })).toBe(launchButton);
    expect(document.body.contains(cellButton)).toBe(true);
    expect(document.body.contains(launchButton)).toBe(true);
  });

  it("still delivers a click on a button held from before the meters frames", async () => {
    const calls = mockFetch();
    useStore.getState().setSlots([{ deck: 0, scene: 0, track_id: 1, phrase_index: 0, pitch: 0, state: "ok", title: "Song", camelot: "8A" }]);
    render(<Grid />);
    const cellButton = screen.getByRole("button", { name: /Deck 1 scene 1: Song/ });
    const launchButton = screen.getByRole("button", { name: "Launch scene 2" });
    act(() => sendMeters(5));
    fireEvent.click(launchButton);
    await vi.waitFor(() => expect(calls.length).toBe(1));
    expect(calls[0].url).toBe("/api/scenes/1/fire");
    fireEvent.click(cellButton);
    await vi.waitFor(() => expect(calls.length).toBe(2));
    expect(calls[1].url).toBe("/api/cells/0/0/fire");
  });
});

describe("Grid with a track picked", () => {
  beforeEach(() => {
    useStore.getState().reset();
    applyMessage({ type: "live", state: { ...emptyLiveState(), connected: true, template_ok: true, reason: null } });
  });
  afterEach(() => vi.restoreAllMocks());

  it("tapping an occupied cell fires it even when a track is picked", async () => {
    const calls = mockFetch();
    useStore.getState().setSlots([{ deck: 0, scene: 0, track_id: 1, phrase_index: 0, pitch: 0, state: "ok", title: "Song", camelot: "8A" }]);
    useStore.getState().pickTrack(42);
    render(<Grid />);
    fireEvent.click(screen.getByRole("button", { name: /Deck 1 scene 1: Song/ }));
    await vi.waitFor(() => expect(calls.length).toBe(1));
    expect(calls[0].url).toBe("/api/cells/0/0/fire");
    expect(useStore.getState().pickedTrackId).toBe(42);
  });
});
