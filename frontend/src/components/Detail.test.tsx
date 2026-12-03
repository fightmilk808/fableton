import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Detail } from "./Detail";
import { useStore } from "../store";
import type { Track } from "../types";

const base: Track = {
  id: 1, path: "/a.wav", title: "Alpha", artist: "Who", duration_s: 200, bpm: null, key_name: null, camelot: null,
  first_downbeat_s: null, phrase_s: [0], stems_state: "none", analysis_state: "ready", source: "folder", source_ref: null,
  error: "No steady beat found", missing: false, has_peaks: false, updated_at: "",
};

describe("Detail", () => {
  beforeEach(() => {
    useStore.getState().reset();
    globalThis.fetch = vi.fn(async () => new Response(JSON.stringify([]), { status: 200, headers: { "Content-Type": "application/json" } })) as typeof fetch;
  });
  afterEach(() => vi.restoreAllMocks());

  it("shows no-grid notice for null bpm", () => {
    useStore.getState().setTracks([base]);
    useStore.getState().pickTrack(1);
    render(<Detail />);
    expect(screen.getByText(/No grid/)).toBeInTheDocument();
    expect(screen.getByText(/No steady beat found/)).toBeInTheDocument();
  });

  it("says the track plays at its own speed on the audio engine", () => {
    useStore.getState().setTracks([base]);
    useStore.getState().pickTrack(1);
    useStore.setState((prev) => ({ live: { ...prev.live, backend: "engine" } }));
    render(<Detail />);
    expect(screen.getByText(/It loads whole and plays at its own speed\./)).toBeInTheDocument();
    expect(screen.queryByText(/Live guesses the tempo/)).not.toBeInTheDocument();
  });

  it("keeps the Live wording for the no-grid line", () => {
    useStore.getState().setTracks([base]);
    useStore.getState().pickTrack(1);
    render(<Detail />);
    expect(screen.getByText(/It loads whole and Live guesses the tempo\./)).toBeInTheDocument();
  });

  it("offers Separate when stems are missing and shows key and bpm when analyzed", () => {
    useStore.getState().setTracks([{ ...base, bpm: 128, camelot: "8A", key_name: "A minor", error: null }]);
    useStore.getState().pickTrack(1);
    render(<Detail />);
    expect(screen.getByRole("button", { name: "Separate stems" })).toBeInTheDocument();
    expect(screen.getByText("8A")).toBeInTheDocument();
    expect(screen.getByText(/128/)).toBeInTheDocument();
  });

  it("says what to do when nothing is picked", () => {
    render(<Detail />);
    expect(screen.getByText(/Pick a track/)).toBeInTheDocument();
  });
});

describe("Detail load button", () => {
  beforeEach(() => useStore.getState().reset());
  afterEach(() => vi.restoreAllMocks());

  it("offers to load the picked track onto the focused slot, replacing what is there", async () => {
    const calls: string[] = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push(`${init?.method ?? "GET"} ${input.toString()}`);
      return new Response(JSON.stringify(input.toString().includes("/load") ? { pending_stems: false } : []), { status: 200, headers: { "Content-Type": "application/json" } });
    }) as typeof fetch;
    useStore.getState().setTracks([{ ...base, bpm: 128, camelot: "8A" }]);
    useStore.getState().setSlots([{ deck: 2, scene: 1, track_id: 9, phrase_index: 0, pitch: 0, state: "ok", title: "Old", camelot: "3B" }]);
    useStore.getState().focusDeck(2);
    useStore.getState().selectScene(1);
    useStore.getState().pickTrack(1);
    render(<Detail />);
    fireEvent.click(screen.getByRole("button", { name: /Load onto deck 3, scene 2/ }));
    await vi.waitFor(() => expect(calls.some((c) => c === "POST /api/decks/2/scenes/1/load")).toBe(true));
  });
});
