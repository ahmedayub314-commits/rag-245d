/**
 * Two chunking strategies, so the evaluation has something to compare.
 *
 * `fixed` is what you get by default from most tutorials: slide a window over
 * the concatenated text and forget the document's structure. `structural` uses
 * the unit boundary the law itself defines, and only splits a subdivision when
 * it is too long for the embedding model's context, at paragraph boundaries.
 *
 * Both tag every chunk with the citation it came from, so retrieval can be
 * scored identically against either one.
 */
import type { Unit } from "./ingest.js";

export interface Chunk {
  id: number;
  cite: string;
  section: string;
  sectionTitle: string;
  subdTitle: string;
  url: string;
  text: string;
  /** What actually gets embedded: the citation and headnote give the vector
   *  some of the context a bare fragment of statute body does not carry. */
  embedText: string;
}

/** MiniLM truncates at 256 word pieces. Past roughly 1,100 characters the tail
 *  of a chunk stops affecting its vector at all, which is the real ceiling here,
 *  not any database limit. */
const MAX = 1100;
const OVERLAP = 200;

function header(u: Unit) {
  return `${u.cite} ${u.sectionTitle} ${u.subdTitle}`.replace(/\s+/g, " ").trim();
}

export function fixed(units: Unit[]): Chunk[] {
  const all = units.map((u) => u.text).join("\n");
  const out: Chunk[] = [];
  let i = 0;
  // Walk the unit list alongside the offset so a fixed chunk can still be
  // attributed to whichever subdivision its start position landed in. That
  // attribution is generous to the naive strategy on purpose: the comparison
  // should be about chunk boundaries, not about bookkeeping.
  const bounds: { end: number; u: Unit }[] = [];
  let acc = 0;
  for (const u of units) { acc += u.text.length + 1; bounds.push({ end: acc, u }); }

  let id = 0;
  while (i < all.length) {
    const text = all.slice(i, i + MAX);
    const owner = bounds.find((b) => b.end > i)?.u ?? units[units.length - 1];
    out.push({
      id: id++, cite: owner.cite, section: owner.section, sectionTitle: owner.sectionTitle,
      subdTitle: owner.subdTitle, url: owner.url, text, embedText: text,
    });
    i += MAX - OVERLAP;
  }
  return out;
}

export function structural(units: Unit[]): Chunk[] {
  const out: Chunk[] = [];
  let id = 0;
  for (const u of units) {
    const head = header(u);
    if (u.text.length <= MAX) {
      out.push({ id: id++, cite: u.cite, section: u.section, sectionTitle: u.sectionTitle,
        subdTitle: u.subdTitle, url: u.url, text: u.text, embedText: `${head}. ${u.text}` });
      continue;
    }
    // Oversized subdivision: split on the numbered clause markers the statute
    // already uses, falling back to sentences, so a split never lands mid-clause.
    const parts = u.text.split(/(?=\(\d+\)\s)|(?<=\.)\s+(?=[A-Z])/);
    let buf = "";
    const flush = () => {
      if (!buf.trim()) return;
      out.push({ id: id++, cite: u.cite, section: u.section, sectionTitle: u.sectionTitle,
        subdTitle: u.subdTitle, url: u.url, text: buf.trim(),
        embedText: `${head}. ${buf.trim()}` });
      buf = "";
    };
    for (const p of parts) {
      if ((buf + p).length > MAX) flush();
      buf += p;
    }
    flush();
  }
  return out;
}
