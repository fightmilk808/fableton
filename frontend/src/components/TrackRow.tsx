import { camelotColor } from "../lib/camelot";
import type { Job, Track } from "../types";

type Props = { track: Track; picked: boolean; onPick: (id: number) => void; job?: Job };

const STEM_LABEL: Record<Track["stems_state"], string> = {
  none: "No stems yet",
  queued: "Stems queued",
  running: "Separating",
  ready: "Stems ready",
  failed: "Separation failed",
};
const STEM_DOT: Record<Track["stems_state"], string> = {
  none: "bg-[#555]",
  queued: "bg-[#e2a12b]",
  running: "bg-[#e2a12b] animate-pulse",
  ready: "bg-[#7ed321]",
  failed: "bg-[#e24b3b]",
};

export function TrackRow({ track, picked, onPick, job }: Props) {
  return (
    <div className={`flex items-stretch border-b border-black/60 ${picked ? "bg-[#e2a12b] text-[#1a1203]" : "hover:bg-[#3c3c3c]"}`} style={picked ? undefined : { boxShadow: `inset 4px 0 0 ${camelotColor(track.camelot)}` }}>
      <button type="button" onClick={() => onPick(track.id)} className="flex min-w-0 flex-1 items-center gap-2 px-2 py-1.5 text-left" aria-label={`${track.title}${track.artist ? ` by ${track.artist}` : ""}`}>
        <span className="size-3 shrink-0 rounded-sm" style={{ backgroundColor: camelotColor(track.camelot) }} aria-hidden />
        <span className="min-w-0 flex-1">
          <span className="block truncate text-[13px]">{track.title}</span>
          <span className={`block truncate text-[10px] ${picked ? "text-[#5c4308]" : "text-[#888]"}`}>
            {track.artist ?? "Unknown"}
            {track.camelot ? ` · ${track.camelot}` : ""}
            {track.missing ? " · " : ""}
            {track.missing ? <span className="rounded bg-[#e24b3b] px-1 text-[9px] text-white">Missing</span> : null}
            {track.error && !track.missing ? ` · ${track.error}` : ""}
          </span>
        </span>
        <span className="font-mono text-[11px] tabular-nums">{track.bpm ? Math.round(track.bpm) : "—"}</span>
        <span className={`size-2 shrink-0 rounded-full ${STEM_DOT[track.stems_state]}`} role="img" aria-label={job?.state === "running" && job.kind === "separate" ? "Separating" : STEM_LABEL[track.stems_state]} />
      </button>
    </div>
  );
}
