/** Citations are written half a dozen ways ("245D.04 subd. 1", "245D.04, subd. 1",
 *  "245D.04 Subd. 1."). Normalise to a comparable key before matching. */
export function normCite(s: string): string {
  const m = s.match(/(245D\.\d+[a-z]?)\s*,?\s*(?:subd(?:ivision)?\.?\s*([\w]+))?/i);
  if (!m) return s.trim().toLowerCase();
  return m[2] ? `${m[1].toLowerCase()}.${m[2].toLowerCase()}` : m[1].toLowerCase();
}
export const citeMatches = (a: string, b: string) => normCite(a) === normCite(b);
