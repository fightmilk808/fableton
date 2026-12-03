import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { loadPicked, notify, reloadSlots, slotAt } from "../lib/actions";
import { camelotColor, camelotInk } from "../lib/camelot";
import { useStore } from "../store";
import type { Track } from "../types";
import { Waveform } from "./Waveform";

type Match = Track & { relation: "same" | "down" | "up" | "relative"; folded_bpm: number };
const RELATION: Record<Match["relation"], string> = { same: "Same key", relative: "Relative", down: "One down", up: "One up" };

export function Detail() {
  const tracks = useStore((s) => s.tracks);
  const pickedId = useStore((s) => s.pickedTrackId);
  const slots = useStore((s) => s.slots);
  const backend = useStore((s) => s.live.backend);
  const focusedDeck = useStore((s) => s.focusedDeck);
  const selectedScene = useStore((s) => s.selectedScene);
  const pickTrack = useStore((s) => s.pickTrack);
  const slot = slotAt(slots, focusedDeck, selectedScene);
  const trackId = pickedId ?? slot?.track_id ?? null;
  const track = useMemo(() => tracks.find((t) => t.id === trackId) ?? null, [tracks, trackId]);
  const [peaks, setPeaks] = useState<Float32Array | null>(null);
  const [matches, setMatches] = useState<Match[]>([]);
  const [phrase, setPhrase] = useState(0);

  useEffect(() => {
    setPeaks(null);
    setMatches([]);
    setPhrase(slot && slot.track_id === trackId ? slot.phrase_index : 0);
    if (!track) return;
    let alive = true;
    if (track.has_peaks) {
      fetch(`/api/tracks/${track.id}/peaks`, { credentials: "same-origin" })
        .then((r) => (r.ok ? r.arrayBuffer() : null))
        .then((buf) => {
          if (alive && buf) setPeaks(new Float32Array(buf));
        })
        .catch(() => undefined);
    }
    api
      .get<Match[]>(`/api/tracks/${track.id}/matches`)
      .then((m) => {
        if (alive) setMatches(Array.isArray(m) ? m : []);
      })
      .catch(() => undefined);
    return () => {
      alive = false;
    };
  }, [track, trackId, slot]);

  if (!track) {
    return (
      <aside className="flex h-full flex-col bg-[#333] p-3 text-[12px] text-[#888]">
        <p className="text-[10px] tracking-wide uppercase">Detail</p>
        <p className="mt-2">Pick a track in the library, or tap a loaded cell.</p>
      </aside>
    );
  }

  const bar = track.bpm ? (60 / track.bpm) * 4 : 0;
  const phrases = track.phrase_s.length ? track.phrase_s : [0];
  const noGrid = track.analysis_state === "ready" && !track.bpm;
  const pickedIsThis = pickedId !== null && pickedId === track.id;
  const occupiedByOther = slot !== undefined && slot.track_id !== track.id;

  async function pickPhrase(i: number) {
    setPhrase(i);
    if (slot && slot.track_id === track!.id) {
      await api.post(`/api/decks/${focusedDeck}/scenes/${selectedScene}/load`, { track_id: track!.id, phrase_index: i }).catch((e) => notify(String(e)));
      await reloadSlots();
    } else if (pickedId !== null) {
      await loadPicked(focusedDeck, selectedScene, i);
    }
  }

  return (
    <aside className="flex h-full min-h-0 flex-col overflow-auto bg-[#333] text-[12px]">
      <p className="flex h-6 shrink-0 items-center border-b border-black bg-[#3d3d3d] px-2 text-[10px] tracking-wide text-[#aaa] uppercase">Detail</p>
      <div className="p-2">
        <p className="truncate text-[14px] font-medium">{track.title}</p>
        <p className="truncate text-[11px] text-[#aaa]">{track.artist ?? "Unknown"}</p>
        <div className="mt-2 flex items-center gap-2 font-mono text-[11px]">
          <span className="rounded px-1.5 py-0.5" style={{ backgroundColor: camelotColor(track.camelot), color: camelotInk(track.camelot) }}>
            {track.camelot ?? "—"}
          </span>
          <span>{track.key_name ?? ""}</span>
          <span className="ml-auto tabular-nums">{track.bpm ? `${track.bpm.toFixed(1)} bpm` : "— bpm"}</span>
        </div>
        {noGrid ? (
          <p className="mt-2 rounded bg-[#4a3a1a] px-2 py-1 text-[11px] text-[#e2a12b]" role="status">
            No grid: {track.error ?? "no steady beat"}. It loads whole and {backend === "engine" ? "plays at its own speed" : "Live guesses the tempo"}.
          </p>
        ) : null}
        {pickedIsThis ? (
          <button
            type="button"
            className="mt-2 h-8 w-full bg-[#e2a12b] text-[11px] font-medium text-[#1a1203]"
            aria-label={`Load onto deck ${focusedDeck + 1}, scene ${selectedScene + 1}${occupiedByOther ? ` replacing ${slot!.title}` : ""}`}
            onClick={() => void loadPicked(focusedDeck, selectedScene, phrase)}
          >
            Load onto deck {focusedDeck + 1}, scene {selectedScene + 1}
            {occupiedByOther ? ` (replaces ${slot!.title})` : ""}
          </button>
        ) : null}
        {track.stems_state === "failed" && track.error ? <p className="mt-2 text-[11px] text-[#e24b3b]">{track.error}</p> : null}
        <div className="mt-2">
          <Waveform peaks={peaks} duration={track.duration_s ?? 0} phrases={phrases} downbeat={track.first_downbeat_s} selected={phrase} phraseLength={bar * 8} onPick={(i) => void pickPhrase(i)} />
          <p className="mt-1 text-[10px] text-[#888]">
            Phrase {phrase + 1} of {phrases.length}
            {track.first_downbeat_s !== null ? ` · first downbeat ${track.first_downbeat_s.toFixed(2)} s` : ""}
          </p>
        </div>
        <div className="mt-2 flex gap-px">
          {track.analysis_state !== "running" && track.analysis_state !== "queued" ? (
            <button type="button" className="h-7 flex-1 bg-[#3a3a3a] text-[11px] text-[#ddd]" onClick={() => void api.post(`/api/tracks/${track.id}/analyze`).then(() => notify("Analyzing…")).catch((e) => notify(String(e)))}>
              {track.analysis_state === "ready" ? "Re-analyze" : "Analyze"}
            </button>
          ) : (
            <span className="h-7 flex-1 bg-[#2a2a2a] text-center text-[11px] leading-7 text-[#888]">Analyzing…</span>
          )}
          {track.stems_state !== "ready" && track.stems_state !== "running" && track.stems_state !== "queued" ? (
            <button type="button" aria-label="Separate stems" className="h-7 flex-1 bg-[#e2a12b] text-[11px] text-[#1a1203]" onClick={() => void api.post(`/api/tracks/${track.id}/separate`).then(() => notify("Separating…")).catch((e) => notify(String(e)))}>
              Separate stems
            </button>
          ) : track.stems_state === "ready" ? (
            <span className="h-7 flex-1 bg-[#2a2a2a] text-center text-[11px] leading-7 text-[#7ed321]">Stems ready</span>
          ) : (
            <span className="h-7 flex-1 bg-[#2a2a2a] text-center text-[11px] leading-7 text-[#e2a12b]">Separating…</span>
          )}
        </div>
      </div>
      <p className="bg-[#2a2a2a] px-2 py-1 text-[10px] tracking-wide text-[#888] uppercase">Harmonic matches</p>
      {matches.length === 0 ? <p className="px-2 py-2 text-[11px] text-[#888]">{track.camelot ? "Nothing close in key and tempo yet." : "Analyze first."}</p> : null}
      {matches.map((m) => (
        <button key={m.id} type="button" onClick={() => pickTrack(m.id)} className="flex w-full items-center gap-2 border-b border-black/60 px-2 py-1.5 text-left hover:bg-[#3c3c3c]">
          <span className="size-3 shrink-0 rounded-sm" style={{ backgroundColor: camelotColor(m.camelot) }} aria-hidden />
          <span className="min-w-0 flex-1">
            <span className="block truncate text-[12px]">{m.title}</span>
            <span className="block truncate text-[10px] text-[#888]">
              {RELATION[m.relation]} · {m.camelot} · {m.folded_bpm}
            </span>
          </span>
        </button>
      ))}
    </aside>
  );
}
