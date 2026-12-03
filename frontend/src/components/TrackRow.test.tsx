import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { TrackRow } from "./TrackRow";
import type { Track } from "../types";

const base: Track = {
  id: 1, path: "/a.wav", title: "Alpha", artist: "Who", duration_s: 200, bpm: 128, key_name: "A minor", camelot: "8A",
  first_downbeat_s: 1, phrase_s: [1], stems_state: "ready", analysis_state: "ready", source: "folder", source_ref: null,
  error: null, missing: false, has_peaks: true, updated_at: "",
};

describe("TrackRow", () => {
  it("shows title, artist, bpm, key and stem state", () => {
    render(<TrackRow track={base} picked={false} onPick={() => {}} />);
    expect(screen.getByText("Alpha")).toBeInTheDocument();
    expect(screen.getByText(/Who/)).toBeInTheDocument();
    expect(screen.getByText("128")).toBeInTheDocument();
    expect(screen.getByLabelText("Stems ready")).toBeInTheDocument();
  });
  it("shows missing badge when track.missing", () => {
    render(<TrackRow track={{ ...base, missing: true }} picked={false} onPick={() => {}} />);
    expect(screen.getByText("Missing")).toBeInTheDocument();
  });
  it("calls onPick with the id", () => {
    const onPick = vi.fn();
    render(<TrackRow track={base} picked={false} onPick={onPick} />);
    fireEvent.click(screen.getByRole("button", { name: /Alpha/ }));
    expect(onPick).toHaveBeenCalledWith(1);
  });
});
