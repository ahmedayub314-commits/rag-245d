/** Build an in-memory Index for one chunking strategy. Shared by eval and the app. */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { Unit } from "./ingest.js";
import { fixed, structural, type Chunk } from "./chunk.js";
import { embed } from "./embed.js";
import { Index } from "./store.js";

export type Strategy = "fixed" | "structural";

export function units(): Unit[] {
  return JSON.parse(readFileSync(resolve("data/units.json"), "utf8"));
}

export function chunksFor(s: Strategy): Chunk[] {
  const u = units();
  return s === "fixed" ? fixed(u) : structural(u);
}

export async function buildIndex(s: Strategy): Promise<{ index: Index; chunks: Chunk[] }> {
  const chunks = chunksFor(s);
  const vectors = await embed(chunks.map((c) => c.embedText));
  const index = new Index();
  index.add(chunks, vectors);
  return { index, chunks };
}
