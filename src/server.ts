/**
 * Small HTTP front end. Keeps both chunking strategies and all three retrieval
 * modes live at once so the difference the evaluation measures can be seen
 * rather than taken on trust: ask the same question as `fixed + bm25` and as
 * `structural + vector` and watch the citations change.
 */
import http from "node:http";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { buildIndex, type Strategy } from "./build-index.js";
import { embedOne } from "./embed.js";
import { judge } from "./judge.js";
import type { Index, Mode } from "./store.js";
import { citeMatches } from "./cite.js";

const PORT = Number(process.env.PORT ?? 4500);
const indexes: Partial<Record<Strategy, Index>> = {};

process.stderr.write("building indexes...\n");
for (const s of ["structural", "fixed"] as Strategy[]) {
  const { index, chunks } = await buildIndex(s);
  indexes[s] = index;
  process.stderr.write(`  ${s}: ${chunks.length} chunks\n`);
}
const canJudge = !!process.env.CLAUDE_CODE_OAUTH_TOKEN || !!process.env.ANTHROPIC_API_KEY;

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url ?? "/", `http://localhost:${PORT}`);
  if (url.pathname === "/") {
    res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
    res.end(readFileSync(resolve("public/index.html")));
    return;
  }
  if (url.pathname === "/api/ask") {
    const q = url.searchParams.get("q")?.trim() ?? "";
    const mode = (url.searchParams.get("mode") ?? "vector") as Mode;
    const strategy = (url.searchParams.get("strategy") ?? "structural") as Strategy;
    const wantJudge = url.searchParams.get("judge") !== "0" && canJudge;
    if (!q) { res.writeHead(400).end('{"error":"empty query"}'); return; }

    const index = indexes[strategy]!;
    const hits = index.search(mode, await embedOne(q), q, 5);
    let verdict = null;
    if (wantJudge) {
      try { verdict = await judge(q, hits); }
      catch (e) { verdict = { answerable: false, cites: [], why: `judge unavailable: ${(e as Error).message}` }; }
    }
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({
      query: q, mode, strategy, canJudge, verdict,
      hits: hits.map((h) => ({
        cite: h.chunk.cite, sectionTitle: h.chunk.sectionTitle, subdTitle: h.chunk.subdTitle,
        url: h.chunk.url, score: h.score, text: h.chunk.text,
        // Compare the whole citation, subdivision included. Matching on the
        // section alone marked every subdivision of 245D.26 as "used" when the
        // judge had cited exactly one of them.
        cited: verdict?.cites?.some((c) => citeMatches(c, h.chunk.cite)) ?? false,
      })),
    }));
    return;
  }
  res.writeHead(404).end("not found");
});
server.listen(PORT, () => console.log(`rag-245d on http://localhost:${PORT}  (judge ${canJudge ? "on" : "off, no token"})`));
