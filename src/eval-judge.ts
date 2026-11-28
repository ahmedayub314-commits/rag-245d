/**
 * Does the grounding judge fix abstention?
 *
 * Same 62 questions as eval.ts, best retriever (structural + vector, top 5).
 * Measures the judge as a binary classifier over "is this answerable from the
 * corpus", and separately whether it cites the right subdivision when it says
 * yes, because a confident judge that cites the wrong law is its own problem.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { buildIndex } from "./build-index.js";
import { embed } from "./embed.js";
import { judge } from "./judge.js";
import { citeMatches } from "./cite.js";

const spec = JSON.parse(readFileSync(resolve("eval/questions.json"), "utf8")) as
  { answerable: { q: string; gold: string[] }[]; unanswerable: string[] };

const K = 5;
process.stderr.write("indexing structural... ");
const { index, chunks } = await buildIndex("structural");
process.stderr.write(`${chunks.length} chunks\n`);

const aV = await embed(spec.answerable.map((a) => a.q));
const uV = await embed(spec.unanswerable);

const limit = 4;
async function mapLimit<T, R>(items: T[], f: (x: T, i: number) => Promise<R>): Promise<R[]> {
  const out: R[] = new Array(items.length);
  let i = 0;
  await Promise.all(Array.from({ length: limit }, async () => {
    while (i < items.length) { const j = i++; out[j] = await f(items[j], j); }
  }));
  return out;
}

process.stderr.write("judging 62 questions...\n");
const ansRes = await mapLimit(spec.answerable, async (item, i) => {
  const hits = index.search("vector", aV[i], item.q, K);
  const v = await judge(item.q, hits);
  const retrieved = hits.some((h) => item.gold.includes(h.chunk.cite));
  const citedRight = v.cites.some((c) => item.gold.some((g) => citeMatches(c, g)));
  return { q: item.q, gold: item.gold, said: v.answerable, cites: v.cites, retrieved, citedRight, why: v.why };
});
const unRes = await mapLimit(spec.unanswerable, async (q, i) => {
  const hits = index.search("vector", uV[i], q, K);
  const v = await judge(q, hits);
  return { q, said: v.answerable, cites: v.cites, why: v.why };
});

const retrievedOk = ansRes.filter((r) => r.retrieved).length;
const tp = ansRes.filter((r) => r.said).length;            // correctly accepted
const fn = ansRes.length - tp;                             // wrongly refused
const tn = unRes.filter((r) => !r.said).length;            // correctly refused
const fp = unRes.length - tn;                              // hallucination risk

console.log("\nGROUNDING JUDGE  (structural + vector, top " + K + ", model " +
  (process.env.RAG_JUDGE_MODEL ?? "claude-haiku-5-5") + ")\n");
console.log(`retrieval put a correct subdivision in the top ${K} for ${retrievedOk}/${ansRes.length} answerable questions`);
console.log("");
console.log("                          judge says answerable   judge says it does not know");
console.log(`answerable (${String(ansRes.length).padStart(2)})  ${String(tp).padStart(21)}   ${String(fn).padStart(27)}`);
console.log(`unanswerable (${String(unRes.length).padStart(2)}) ${String(fp).padStart(21)}   ${String(tn).padStart(27)}`);
console.log("");
console.log(`correctly refused out-of-corpus questions : ${tn}/${unRes.length}  (${(tn / unRes.length * 100).toFixed(0)}%)`);
console.log(`wrongly refused answerable questions      : ${fn}/${ansRes.length}  (${(fn / ansRes.length * 100).toFixed(0)}%)`);
console.log(`cited a correct subdivision when accepting: ${ansRes.filter((r) => r.said && r.citedRight).length}/${tp}`);
console.log("\nCompare the best threshold on a similarity score alone: 1 of 12 refused.\n");

if (fp) {
  console.log("Out-of-corpus questions the judge still answered:");
  for (const r of unRes.filter((x) => x.said)) console.log(`  - ${r.q}\n      cited ${r.cites.join(", ") || "nothing"} :: ${r.why}`);
  console.log("");
}
if (fn) {
  console.log("Answerable questions the judge refused:");
  for (const r of ansRes.filter((x) => !x.said)) console.log(`  - ${r.q}\n      gold ${r.gold.join(", ")} | retrieved it: ${r.retrieved} :: ${r.why}`);
  console.log("");
}
writeFileSync(resolve("eval/results-judge.json"), JSON.stringify({ ansRes, unRes }, null, 1));
