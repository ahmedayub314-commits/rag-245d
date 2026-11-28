/**
 * The index: a sqlite-vec virtual table for dense retrieval, plus a hand-rolled
 * BM25 over the same chunks for lexical retrieval, plus reciprocal rank fusion
 * to combine them.
 *
 * BM25 is here because statute text is full of exact terms a 384-dimension
 * vector blurs together. "Subd. 10a" and "psychotropic" are things a user types
 * verbatim, and a lexical index finds them when a semantic one shrugs. The
 * eval measures whether that is actually true on this corpus rather than
 * assuming it.
 */
import Database from "better-sqlite3";
import * as sqliteVec from "sqlite-vec";
import type { Chunk } from "./chunk.js";
import { DIM } from "./embed.js";

export type Mode = "vector" | "bm25" | "hybrid";

export interface Hit { chunk: Chunk; score: number; rank: number }

const TOKEN = /[a-z0-9]+(?:\.[a-z0-9]+)*/g;
const tokenize = (s: string) => s.toLowerCase().match(TOKEN) ?? [];

export class Index {
  db: Database.Database;
  chunks: Chunk[] = [];
  private df = new Map<string, number>();
  private tf: Map<string, number>[] = [];
  private len: number[] = [];
  private avg = 0;

  constructor(path = ":memory:") {
    this.db = new Database(path);
    sqliteVec.load(this.db);
    // vec0 defaults to L2. The vectors are already L2-normalised, so asking for
    // cosine makes `distance` a true cosine distance and `1 - distance` a real
    // similarity in [0,2] -> usable as an abstention threshold. With the default
    // metric that subtraction produces a number near zero that means nothing.
    this.db.exec(
      `CREATE VIRTUAL TABLE IF NOT EXISTS vecs USING vec0(embedding float[${DIM}] distance_metric=cosine)`
    );
  }

  add(chunks: Chunk[], vectors: Float32Array[]) {
    const ins = this.db.prepare("INSERT INTO vecs(rowid, embedding) VALUES (?, ?)");
    const tx = this.db.transaction(() => {
      // sqlite-vec binds a vec0 rowid as an integer only; better-sqlite3 sends a
      // plain JS number as REAL, so it has to go over as a BigInt.
      chunks.forEach((c, i) => ins.run(BigInt(c.id + 1), Buffer.from(vectors[i].buffer)));
    });
    tx();
    this.chunks = chunks;

    for (const c of chunks) {
      const counts = new Map<string, number>();
      const toks = tokenize(c.text + " " + c.cite + " " + c.subdTitle);
      for (const t of toks) counts.set(t, (counts.get(t) ?? 0) + 1);
      for (const t of counts.keys()) this.df.set(t, (this.df.get(t) ?? 0) + 1);
      this.tf.push(counts);
      this.len.push(toks.length);
    }
    this.avg = this.len.reduce((a, b) => a + b, 0) / Math.max(1, this.len.length);
  }

  /** Okapi BM25, k1=1.5 b=0.75. */
  bm25(query: string, k: number): Hit[] {
    const N = this.chunks.length, k1 = 1.5, b = 0.75;
    const scores = new Float64Array(N);
    for (const term of new Set(tokenize(query))) {
      const n = this.df.get(term);
      if (!n) continue;
      const idf = Math.log(1 + (N - n + 0.5) / (n + 0.5));
      for (let i = 0; i < N; i++) {
        const f = this.tf[i].get(term);
        if (!f) continue;
        scores[i] += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * this.len[i] / this.avg));
      }
    }
    return [...scores].map((s, i) => ({ i, s })).filter((x) => x.s > 0)
      .sort((a, b2) => b2.s - a.s).slice(0, k)
      .map((x, r) => ({ chunk: this.chunks[x.i], score: x.s, rank: r + 1 }));
  }

  vector(q: Float32Array, k: number): Hit[] {
    const rows = this.db.prepare(
      `SELECT rowid, distance FROM vecs WHERE embedding MATCH ? AND k = ? ORDER BY distance`
    ).all(Buffer.from(q.buffer), BigInt(k)) as { rowid: number; distance: number }[];
    return rows.map((r, i) => ({ chunk: this.chunks[r.rowid - 1], score: 1 - r.distance, rank: i + 1 }));
  }

  /** Reciprocal rank fusion. Rank-based, so it needs no score calibration
   *  between a cosine similarity and a BM25 score, which are not comparable. */
  hybrid(q: Float32Array, query: string, k: number, rrfK = 60): Hit[] {
    const fused = new Map<number, number>();
    for (const list of [this.vector(q, k * 3), this.bm25(query, k * 3)]) {
      for (const h of list) {
        fused.set(h.chunk.id, (fused.get(h.chunk.id) ?? 0) + 1 / (rrfK + h.rank));
      }
    }
    return [...fused.entries()].sort((a, b) => b[1] - a[1]).slice(0, k)
      .map(([id, s], i) => ({ chunk: this.chunks.find((c) => c.id === id)!, score: s, rank: i + 1 }));
  }

  search(mode: Mode, q: Float32Array, query: string, k = 5): Hit[] {
    if (mode === "vector") return this.vector(q, k);
    if (mode === "bm25") return this.bm25(query, k);
    return this.hybrid(q, query, k);
  }
}
