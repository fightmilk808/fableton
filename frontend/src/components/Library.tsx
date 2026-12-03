import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react";
import { api, ApiError } from "../api";
import { useStore } from "../store";
import type { Track } from "../types";
import { CamelotWheel } from "./CamelotWheel";
import { TrackRow } from "./TrackRow";

type SourceTab = "all" | "folder" | "link";
const TABS: { id: SourceTab; label: string }[] = [
  { id: "all", label: "All" },
  { id: "folder", label: "Folders" },
  { id: "link", label: "Downloads" },
];

export function Library() {
  const tracks = useStore((s) => s.tracks);
  const setTracks = useStore((s) => s.setTracks);
  const libraryStale = useStore((s) => s.libraryStale);
  const pickedTrackId = useStore((s) => s.pickedTrackId);
  const pickTrack = useStore((s) => s.pickTrack);
  const jobs = useStore((s) => s.jobs);
  const slots = useStore((s) => s.slots);
  const backend = useStore((s) => s.live.backend);
  const focusedDeck = useStore((s) => s.focusedDeck);
  const selectedScene = useStore((s) => s.selectedScene);
  const [query, setQuery] = useState("");
  const [tab, setTab] = useState<SourceTab>("all");
  const [keyFilter, setKeyFilter] = useState<string | null>(null);
  const [link, setLink] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const [folders, setFolders] = useState<{ id: number; path: string }[]>([]);
  const [folderInput, setFolderInput] = useState("");

  const reload = useCallback(async () => {
    try {
      setTracks(await api.get<Track[]>("/api/tracks"));
    } catch (e) {
      setNotice(e instanceof ApiError ? e.reason : "Could not load the library");
    }
  }, [setTracks]);

  useEffect(() => {
    void reload();
    api.get<{ id: number; path: string }[]>("/api/folders").then(setFolders).catch(() => undefined);
  }, [reload]);

  useEffect(() => {
    if (libraryStale) void reload();
  }, [libraryStale, reload]);

  const homeKey = useMemo(() => {
    const slot = slots.find((s) => s.deck === focusedDeck && s.scene === selectedScene);
    return slot?.camelot ?? null;
  }, [slots, focusedDeck, selectedScene]);

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    return tracks.filter((t) => {
      if (tab !== "all" && t.source !== tab) return false;
      if (keyFilter && t.camelot !== keyFilter) return false;
      if (q && !`${t.title} ${t.artist ?? ""}`.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [tracks, tab, keyFilter, query]);

  const jobFor = (trackId: number) => Object.values(jobs).find((j) => j.track_id === trackId && (j.state === "running" || j.state === "queued"));

  async function submitLink(e: FormEvent) {
    e.preventDefault();
    const url = link.trim();
    if (!url) return;
    try {
      await api.post("/api/ingest/link", { url });
      setNotice("Downloading… it will appear under Downloads.");
      setLink("");
    } catch (err) {
      setNotice(err instanceof ApiError ? err.reason : "Download failed to start");
    }
  }

  async function addFolder(e: FormEvent) {
    e.preventDefault();
    const path = folderInput.trim();
    if (!path) return;
    try {
      const res = await api.post<{ id: number; path: string; added: number }>("/api/folders", { path });
      setFolders((f) => (f.some((x) => x.id === res.id) ? f : [...f, { id: res.id, path: res.path }]));
      setNotice(`Added ${res.added} tracks from ${res.path}`);
      setFolderInput("");
      void reload();
    } catch (err) {
      setNotice(err instanceof ApiError ? err.reason : "Could not add that folder");
    }
  }

  async function removeFolder(id: number) {
    await api.del(`/api/folders/${id}`).catch(() => undefined);
    setFolders((f) => f.filter((x) => x.id !== id));
  }

  async function pullFromLive() {
    try {
      const res = await api.post<{ found: number; added: number }>("/api/ingest/live");
      setNotice(`Found ${res.found} files in Live, added ${res.added}.`);
      void reload();
    } catch (err) {
      setNotice(err instanceof ApiError ? err.reason : "Could not read the Live set");
    }
  }

  return (
    <aside className="flex h-full min-h-0 w-full flex-col bg-[#333] text-[12px]">
      <p className="flex h-6 shrink-0 items-center border-b border-black bg-[#3d3d3d] px-2 text-[10px] tracking-wide text-[#aaa] uppercase">Library</p>
      <input
        className="m-1 h-7 bg-[#1c1c1c] px-2 text-xs text-[#eee] placeholder:text-[#777]"
        placeholder="Search"
        aria-label="Search tracks"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
      />
      <div className="flex gap-px border-b border-black px-1 pb-1" role="tablist">
        {TABS.map((t) => (
          <button key={t.id} type="button" role="tab" aria-selected={tab === t.id} onClick={() => setTab(t.id)} className={`h-6 flex-1 text-[10px] ${tab === t.id ? "bg-[#e2a12b] text-[#1a1203]" : "bg-[#2a2a2a] text-[#aaa]"}`}>
            {t.label}
          </button>
        ))}
      </div>
      <form className="flex gap-px border-b border-black p-1" onSubmit={submitLink}>
        <input className="h-8 min-w-0 flex-1 bg-[#1c1c1c] px-2 text-xs text-[#eee] placeholder:text-[#777]" placeholder="Paste a Spotify or YouTube link" aria-label="Link to download" value={link} onChange={(e) => setLink(e.target.value)} />
        <button type="submit" className="h-8 bg-[#e2a12b] px-3 text-xs font-medium text-[#1a1203]">
          Get
        </button>
      </form>
      {notice ? (
        <p className="border-b border-black bg-[#3a3a3a] px-2 py-1 text-[11px]" role="status">
          {notice}
        </p>
      ) : null}
      <div className="min-h-0 flex-1 overflow-auto">
        {visible.map((t) => (
          <TrackRow key={t.id} track={t} picked={pickedTrackId === t.id} onPick={(id) => pickTrack(pickedTrackId === id ? null : id)} job={jobFor(t.id)} />
        ))}
        {visible.length === 0 ? <p className="px-2 py-3 text-xs text-[#888]">{tracks.length ? "Nothing matches." : "Add a folder or paste a link to start."}</p> : null}
        {pickedTrackId !== null ? <p className="px-2 py-2 text-[11px] text-[#e2a12b]">Tap a grid cell. The stems land on that deck.</p> : null}
        <p className="bg-[#2a2a2a] px-2 py-1 text-[10px] tracking-wide text-[#888] uppercase">Camelot</p>
        <CamelotWheel active={keyFilter} home={homeKey} onPick={setKeyFilter} />
        <p className="bg-[#2a2a2a] px-2 py-1 text-[10px] tracking-wide text-[#888] uppercase">Folders</p>
        {folders.map((f) => (
          <div key={f.id} className="flex items-center gap-1 border-b border-black/60 px-2 py-1 text-[11px]">
            <span className="min-w-0 flex-1 truncate" title={f.path}>
              {f.path}
            </span>
            <button type="button" onClick={() => void removeFolder(f.id)} className="text-[#888] hover:text-[#e24b3b]" aria-label={`Stop watching ${f.path}`}>
              ×
            </button>
          </div>
        ))}
        <form className="flex gap-px p-1" onSubmit={addFolder}>
          <input className="h-7 min-w-0 flex-1 bg-[#1c1c1c] px-2 text-[11px] text-[#eee] placeholder:text-[#777]" placeholder="/path/to/music" aria-label="Folder to watch" value={folderInput} onChange={(e) => setFolderInput(e.target.value)} />
          <button type="submit" className="h-7 bg-[#3a3a3a] px-2 text-[11px] text-[#ddd]">
            Add
          </button>
        </form>
        {backend !== "engine" ? (
          <button type="button" onClick={() => void pullFromLive()} className="m-1 h-7 w-[calc(100%-0.5rem)] bg-[#3a3a3a] text-[11px] text-[#ddd]">
            Pull files from the open Live set
          </button>
        ) : null}
      </div>
    </aside>
  );
}

