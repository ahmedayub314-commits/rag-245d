/**
 * Retrieval evaluation.
 *
 * Two questions this answers, neither of which a demo usually asks:
 *
 *   1. Does the chunking strategy matter, and by how much? Every combination of
 *      {fixed, structural} x {vector, bm25, hybrid} is scored on the same gold
 *      set, so the comparison is like for like.
 *   2. Does the system know when the answer is not in the corpus? Twelve of the
 *      questions are real things providers ask that chapter 245D does not
 *      answer. A retriever always returns its best guess, so the only defence
 *      is a score threshold, and the only way to set one honestly is to look at
 *      where the two score distributions actually sit.
 *
 * Scored with recall@k against the citation, not against the chunk id, because
 * several chunks can come from the same subdivision and a hit on any of them is
 * a hit on the right law.
 */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { buildIndex, type Strategy } from "./build-index.js";
import { embedOne, embed } from "./embed.js";
import type { Mode } from "./store.js";
import { signals, auc, operatingPoint, type Signals } from "./abstain.js";

interface Gold { q: string; gold: string[] }
const spec = JSON.parse(readFileSync(resolve("eval/questions.json"), "utf8")) as
  { answerable: Gold[]; unanswerable: string[] };

const KS = [1, 3, 5, 10];
const MODES: Mode[] = ["vector", "bm25", "hybrid"];
const STRATS: Strategy[] = ["fixed", "structural"];

interface Row { strategy: Strategy; mode: Mode; recall: Record<number, number>; mrr: number; }

function pct(x: number) { return (x * 100).toFixed(1).padStart(5) + "%"; }

const rows: Row[] = [];
const scoreSplit: Record<string, { ans: Signals[]; un: Signals[] }> = {};

for (const strategy of STRATS) {
  process.stderr.write(`indexing ${strategy}... `);
  const { index, chunks } = await buildIndex(strategy);
  process.stderr.write(`${chunks.length} chunks\n`);

  const qVecs = await embed(spec.answerable.map((a) => a.q));
  const uVecs = await embed(spec.unanswerable);

  for (const mode of MODES) {
    const recall: Record<number, number> = {};
    for (const k of KS) recall[k] = 0;
    let mrr = 0;
    const ansSig: Signals[] = [];

    spec.answerable.forEach((item, i) => {
      const hits = index.search(mode, qVecs[i], item.q, 10);
      const cites = hits.map((h) => h.chunk.cite);
      const first = cites.findIndex((c) => item.gold.includes(c));
      for (const k of KS) if (first >= 0 && first < k) recall[k]++;
      if (first >= 0) mrr += 1 / (first + 1);
      ansSig.push(signals(hits));
    });

    for (const k of KS) recall[k] /= spec.answerable.length;
    mrr /= spec.answerable.length;
    rows.push({ strategy, mode, recall, mrr });

    const unSig = spec.unanswerable.map((q, i) => signals(index.search(mode, uVecs[i], q, 10)));
    scoreSplit[`${strategy}/${mode}`] = { ans: ansSig, un: unSig };
  }
}

console.log("\nRETRIEVAL ACCURACY  (" + spec.answerable.length + " questions, scored on the citation)\n");
console.log("strategy    mode     " + KS.map((k) => `  R@${k}`.padStart(7)).join("") + "    MRR@10");
console.log("-".repeat(66));
for (const r of rows) {
  console.log(
    r.strategy.padEnd(12) + r.mode.padEnd(9) +
    KS.map((k) => pct(r.recall[k])).join(" ") + "   " + r.mrr.toFixed(3)
  );
}

const best = rows.reduce((a, b) => (b.recall[5] > a.recall[5] ? b : a));
console.log(`\nbest at R@5: ${best.strategy} + ${best.mode} (${pct(best.recall[5]).trim()})`);
const naive = rows.find((r) => r.strategy === "fixed" && r.mode === "vector")!;
console.log(`naive baseline (fixed + vector): ${pct(naive.recall[5]).trim()} at R@5, ` +
  `so the difference is ${((best.recall[5] - naive.recall[5]) * 100).toFixed(1)} points`);

console.log("\n\nKNOWING WHEN TO SAY NOTHING  (" + spec.unanswerable.length +
  " questions chapter 245D does not answer)\n");
console.log("AUC is the chance a random answerable question outranks a random unanswerable one.");
console.log("0.50 is a coin flip. Higher is a signal worth thresholding on.\n");
console.log("strategy/mode          top-1 AUC   margin AUC   concentration AUC");
console.log("-".repeat(70));
const pick = (a: Signals[], f: (s: Signals) => number) => a.map(f);
for (const [key, { ans, un }] of Object.entries(scoreSplit)) {
  const a1 = auc(pick(ans, (s) => s.top), pick(un, (s) => s.top));
  const a2 = auc(pick(ans, (s) => s.margin), pick(un, (s) => s.margin));
  const a3 = auc(pick(ans, (s) => s.concentration), pick(un, (s) => s.concentration));
  console.log(key.padEnd(23) + a1.toFixed(3).padStart(9) + a2.toFixed(3).padStart(13) + a3.toFixed(3).padStart(19));
}

const sv = scoreSplit["structural/vector"];
console.log("\nOperating points for structural + vector, allowing one wrongly refused question:\n");
for (const [name, f] of [["top-1 score", (s: Signals) => s.top],
                         ["margin", (s: Signals) => s.margin],
                         ["concentration", (s: Signals) => s.concentration]] as const) {
  const op = operatingPoint(pick(sv.ans, f), pick(sv.un, f), 1);
  console.log(`  ${name.padEnd(15)} threshold ${op.t.toFixed(3).padStart(6)}   ` +
    `refuses ${op.refused}/${sv.un.length} out-of-corpus   wrongly refuses ${op.missed}/${sv.ans.length}`);
}
console.log("\nA retriever always returns its best match. Without a floor on that the system");
console.log("cites a statute for a question the statute does not answer, which in a regulated");
console.log("domain is the worst failure mode available.\n");
