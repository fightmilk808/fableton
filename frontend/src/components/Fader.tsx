import { useRef, type PointerEvent } from "react";

type Props = { value: number; onChange: (v: number) => void; label: string; height?: number; meter?: number };

/** A vertical fader driven by pointer events, so several fingers can move several faders. */
export function Fader({ value, onChange, label, height = 120, meter = 0 }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const active = useRef<number | null>(null);

  function valueFrom(e: PointerEvent<HTMLDivElement>): number {
    const rect = ref.current!.getBoundingClientRect();
    const v = Math.min(1, Math.max(0, 1 - (e.clientY - rect.top) / rect.height));
    return Math.round(v * 1000) / 1000;
  }

  return (
    <div
      ref={ref}
      role="slider"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={1}
      aria-valuenow={Math.round(value * 100) / 100}
      tabIndex={0}
      className="relative w-7 touch-none select-none rounded-sm bg-[#1c1c1c]"
      style={{ height }}
      onPointerDown={(e) => {
        if (active.current !== null) return;
        active.current = e.pointerId;
        e.currentTarget.setPointerCapture(e.pointerId);
        onChange(valueFrom(e));
      }}
      onPointerMove={(e) => {
        if (active.current !== e.pointerId) return;
        onChange(valueFrom(e));
      }}
      onPointerUp={(e) => {
        if (active.current === e.pointerId) active.current = null;
      }}
      onPointerCancel={(e) => {
        if (active.current === e.pointerId) active.current = null;
      }}
      onKeyDown={(e) => {
        if (e.key === "ArrowUp") onChange(Math.min(1, value + 0.05));
        if (e.key === "ArrowDown") onChange(Math.max(0, value - 0.05));
      }}
    >
      <div className="absolute right-0.5 bottom-0 w-1 rounded-sm bg-[#7ed321]/70" style={{ height: `${Math.min(1, meter) * 100}%` }} aria-hidden />
      <div className="absolute left-0 w-full bg-[#e2a12b]/30" style={{ bottom: 0, height: `${value * 100}%` }} aria-hidden />
      <div className="absolute left-0 h-1.5 w-full -translate-y-1/2 bg-[#e2a12b]" style={{ top: `${(1 - value) * 100}%` }} aria-hidden />
    </div>
  );
}
