/** Index of the phrase band that contains time t; 0 before the first phrase. */
export function phraseIndexAt(phrases: number[], t: number): number {
  let idx = 0;
  for (let i = 0; i < phrases.length; i++) {
    if (phrases[i] <= t) idx = i;
    else break;
  }
  return idx;
}
