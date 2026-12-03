import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Library } from "./Library";
import { useStore } from "../store";

function mockFetch(routes: Record<string, unknown>) {
  const calls: { url: string; init?: RequestInit }[] = [];
  globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input.toString();
    calls.push({ url, init });
    const key = Object.keys(routes).find((k) => url.startsWith(k));
    const body = key ? routes[key] : [];
    return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
  }) as typeof fetch;
  return calls;
}

describe("Library", () => {
  beforeEach(() => useStore.getState().reset());
  afterEach(() => vi.restoreAllMocks());

  it("link paste posts to /api/ingest/link", async () => {
    const calls = mockFetch({ "/api/tracks": [], "/api/folders": [], "/api/ingest/link": { job_id: 1 } });
    render(<Library />);
    const input = screen.getByPlaceholderText(/Paste a Spotify or YouTube link/);
    fireEvent.change(input, { target: { value: "https://open.spotify.com/track/abc" } });
    fireEvent.submit(input.closest("form")!);
    await waitFor(() => expect(calls.some((c) => c.url === "/api/ingest/link" && c.init?.method === "POST")).toBe(true));
    const call = calls.find((c) => c.url === "/api/ingest/link")!;
    expect(JSON.parse(call.init!.body as string)).toEqual({ url: "https://open.spotify.com/track/abc" });
  });

  it("filters rows by the camelot wheel", async () => {
    mockFetch({
      "/api/tracks": [
        { id: 1, title: "A", artist: null, camelot: "8A", bpm: 128, stems_state: "none", analysis_state: "ready", source: "folder", missing: false, phrase_s: [] },
        { id: 2, title: "B", artist: null, camelot: "3B", bpm: 124, stems_state: "none", analysis_state: "ready", source: "folder", missing: false, phrase_s: [] },
      ],
      "/api/folders": [],
    });
    render(<Library />);
    await screen.findByText("A");
    expect(screen.getByText("B")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "8A" }));
    await waitFor(() => expect(screen.queryByText("B")).not.toBeInTheDocument());
    expect(screen.getByText("A")).toBeInTheDocument();
  });

  it("picking a row stores the picked id", async () => {
    mockFetch({
      "/api/tracks": [{ id: 9, title: "Nine", artist: null, camelot: null, bpm: null, stems_state: "none", analysis_state: "none", source: "folder", missing: false, phrase_s: [] }],
      "/api/folders": [],
    });
    render(<Library />);
    fireEvent.click(await screen.findByRole("button", { name: /Nine/ }));
    expect(useStore.getState().pickedTrackId).toBe(9);
  });
});

describe("Library pull button", () => {
  beforeEach(() => useStore.getState().reset());
  afterEach(() => vi.restoreAllMocks());

  it("is hidden on the audio engine and shown on Live or when the server says nothing", () => {
    mockFetch({ "/api/tracks": [], "/api/folders": [] });
    useStore.setState((prev) => ({ live: { ...prev.live, backend: "engine" } }));
    const { unmount } = render(<Library />);
    expect(screen.queryByRole("button", { name: "Pull files from the open Live set" })).not.toBeInTheDocument();
    unmount();
    useStore.setState((prev) => ({ live: { ...prev.live, backend: "live" } }));
    const second = render(<Library />);
    expect(screen.getByRole("button", { name: "Pull files from the open Live set" })).toBeInTheDocument();
    second.unmount();
    useStore.setState((prev) => ({ live: { ...prev.live, backend: undefined } }));
    render(<Library />);
    expect(screen.getByRole("button", { name: "Pull files from the open Live set" })).toBeInTheDocument();
  });
});

