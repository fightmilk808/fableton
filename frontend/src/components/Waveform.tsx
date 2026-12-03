import { useEffect, useRef } from "react";
import { phraseIndexAt } from "../lib/phrases";

type Props = {
  peaks: Float32Array | null;
  duration: number;
  phrases: number[];
  downbeat: number | null;
  selected: number;
  phraseLength: number;
  onPick: (phraseIndex: number) => void;
};

export function Waveform({ peaks, duration, phrases, downbeat, selected, phraseLength, onPick }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.fillStyle = "#1c1c1c";
    ctx.fillRect(0, 0, w, h);
    if (duration > 0) {
      const selStart = phrases[selected] ?? 0;
      ctx.fillStyle = "rgba(226,161,43,0.25)";
      ctx.fillRect((selStart / duration) * w, 0, (phraseLength / duration) * w, h);
    }
    if (peaks && peaks.length) {
      ctx.fillStyle = "#9a9a9a";
      const n = peaks.length;
      for (let x = 0; x < w; x++) {
        const i = Math.floor((x / w) * n);
        const v = peaks[i] ?? 0;
        const bar = Math.max(1, v * (h - 2));
        ctx.fillRect(x, (h - bar) / 2, 1, bar);
      }
    }
    if (duration > 0) {
      ctx.strokeStyle = "#e2a12b";
      for (const p of phrases) {
        const x = Math.round((p / duration) * w) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
      if (downbeat !== null) {
        ctx.strokeStyle = "#7ed321";
        const x = Math.round((downbeat / duration) * w) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
    }
  }, [peaks, duration, phrases, downbeat, selected, phraseLength]);

  return (
    <canvas
      ref={ref}
      className="h-20 w-full cursor-pointer"
      role="img"
      aria-label="Waveform; tap to choose the loop phrase"
      onClick={(e) => {
        if (duration <= 0) return;
        const rect = e.currentTarget.getBoundingClientRect();
        const t = ((e.clientX - rect.left) / rect.width) * duration;
        onPick(phraseIndexAt(phrases, t));
      }}
    />
  );
}
