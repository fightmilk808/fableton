import { useEffect, useState } from "react";

export function useViewportWidth(override?: number): number {
  const [width, setWidth] = useState(() => override ?? (typeof window === "undefined" ? 1280 : window.innerWidth));
  useEffect(() => {
    if (override !== undefined) return;
    const onResize = () => setWidth(window.innerWidth);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [override]);
  return override ?? width;
}
