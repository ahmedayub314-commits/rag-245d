/**
 * Deciding when to refuse to answer.
 *
 * The obvious signal is the top result's similarity score, and on this corpus
 * it does not work: eval.ts measures a mean top-1 cosine of 0.518 on questions
 * the statute answers against 0.487 on questions it does not. The
 * distributions overlap almost completely, because an off-topic question about
 * billing codes still looks a lot like regulatory prose to a sentence encoder.
 *
 * Two cheaper-than-an-LLM signals that use the shape of the result list rather
 * than one number from it:
 *
 *   margin  - how far the best hit stands above the middle of the pack. A real
 *             answer lives in one subdivision and sticks out. When nothing
 *             answers the question, every chunk is equally mediocre and the
 *             list is flat.
 *   concentration - how much the top results agree on a single section. Real
 *             questions pull several chunks from the same part of the law;
 *             unanswerable ones scatter across unrelated sections.
 */
import type { Hit } from "./store.js";

export interface Signals { top: number; margin: number; concentration: number }

export function signals(hits: Hit[]): Signals {
  if (hits.length === 0) return { top: 0, margin: 0, concentration: 0 };
  const scores = hits.map((h) => h.score);
  const tail = scores.slice(4);                       // ranks 5..10
  const mid = tail.length ? tail.reduce((a, b) => a + b, 0) / tail.length : 0;
  const topSection = hits[0].chunk.section;
  const agree = hits.filter((h) => h.chunk.section === topSection).length;
  return {
    top: scores[0],
    margin: scores[0] - mid,
    concentration: agree / hits.length,
  };
}

/** Area under the ROC curve for one signal: the probability that a random
 *  answerable question scores above a random unanswerable one. 0.5 is a coin
 *  flip, 1.0 is perfect separation. Computed exactly by counting pairs, which
 *  is tractable at this size and avoids a binning choice. */
export function auc(pos: number[], neg: number[]): number {
  let wins = 0;
  for (const p of pos) for (const n of neg) wins += p > n ? 1 : p === n ? 0.5 : 0;
  return wins / (pos.length * neg.length);
}

/** The operating point: the threshold that refuses the most out-of-corpus
 *  questions while wrongly refusing at most `budget` answerable ones. */
export function operatingPoint(pos: number[], neg: number[], budget = 1) {
  const cand = [...new Set([...pos, ...neg])].sort((a, b) => a - b);
  let best = { t: 0, refused: 0, missed: 0 };
  for (const t of cand) {
    const refused = neg.filter((s) => s < t).length;
    const missed = pos.filter((s) => s < t).length;
    if (missed <= budget && refused > best.refused) best = { t, refused, missed };
  }
  return best;
}
