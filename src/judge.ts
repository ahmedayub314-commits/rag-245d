/**
 * Grounding judge.
 *
 * The cheap signals in abstain.ts top out around 0.74 AUC on this corpus, which
 * is informative and not deployable. So the retrieved passages go to the model
 * with one narrow question: do these passages actually contain the answer? That
 * is a much easier call than answering, because the model only has to read what
 * is in front of it, and it is the step that lets the system say "chapter 245D
 * does not cover this" instead of citing the nearest-looking statute.
 *
 * Runs on the Claude Agent SDK against a subscription token rather than the
 * metered API, with no tools and no filesystem, so it is a plain structured
 * call. The subprocess is handed an environment with ANTHROPIC_API_KEY stripped:
 * if one is present it wins over the plan token and the run gets billed.
 */
import { query } from "@anthropic-ai/claude-agent-sdk";
import os from "node:os";
import path from "node:path";
import fs from "node:fs";
import type { Hit } from "./store.js";

const MODEL = process.env.RAG_JUDGE_MODEL ?? "claude-haiku-5-5";

export interface Verdict { answerable: boolean; cites: string[]; why: string }

const SYSTEM = `You decide whether a set of passages from Minnesota Statutes chapter 245D contains the answer to a question. You do not answer the question itself.

Reply with JSON and nothing else:
{"answerable": true|false, "cites": ["245D.04 subd. 1"], "why": "one sentence"}

Rules:
- "answerable" is true only if the passages themselves state the answer. A passage merely on a related topic is not enough.
- "cites" lists only the passages that carry the answer, and is empty when answerable is false.
- Many real questions about running a 245D program are answered elsewhere: other statute chapters, administrative rules, MHCP provider policy, or federal law. For those, answerable is false. That is the correct result, not a failure.`;

function childEnv(): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (v !== undefined && k !== "ANTHROPIC_API_KEY" && k !== "ANTHROPIC_BASE_URL") out[k] = v;
  }
  const tok = process.env.CLAUDE_CODE_OAUTH_TOKEN;
  if (tok) out.CLAUDE_CODE_OAUTH_TOKEN = tok;
  return out;
}

export async function judge(question: string, hits: Hit[]): Promise<Verdict> {
  const passages = hits
    .map((h, i) => `[${i + 1}] ${h.chunk.cite} — ${h.chunk.sectionTitle} ${h.chunk.subdTitle}\n${h.chunk.text}`)
    .join("\n\n");
  const cwd = path.join(os.tmpdir(), "rag-245d-judge");
  fs.mkdirSync(cwd, { recursive: true });

  const q = query({
    prompt: `QUESTION\n${question}\n\nPASSAGES\n${passages}`,
    options: {
      cwd, env: childEnv(), model: MODEL, systemPrompt: SYSTEM,
      tools: [], allowedTools: [], settingSources: [],
      permissionMode: "bypassPermissions", maxTurns: 1,
    },
  });

  let text = "";
  for await (const msg of q) {
    if (msg.type === "assistant") {
      for (const b of msg.message.content) if (b.type === "text") text += b.text;
    }
  }
  const m = text.match(/\{[\s\S]*\}/);
  if (!m) return { answerable: false, cites: [], why: "judge returned no JSON" };
  try {
    const v = JSON.parse(m[0]);
    return { answerable: !!v.answerable, cites: Array.isArray(v.cites) ? v.cites.map(String) : [], why: String(v.why ?? "") };
  } catch {
    return { answerable: false, cites: [], why: "judge returned malformed JSON" };
  }
}
