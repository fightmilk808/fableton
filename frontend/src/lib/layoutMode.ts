export type LayoutMode = "desktop" | "performance";
export const DESKTOP_MIN_WIDTH = 1024;

/** Below 1024 px the app shows the performance layout only (iPad, phone). */
export function layoutMode(width: number): LayoutMode {
  return width >= DESKTOP_MIN_WIDTH ? "desktop" : "performance";
}
