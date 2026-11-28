/**
 * Parse Minnesota Statutes chapter 245D into structured units.
 *
 * The Revisor publishes clean markup: a `div.section` per statute section, a
 * `div.subd` per subdivision inside it, and the subdivision's own headnote in a
 * span. That structure is the whole reason this corpus is worth using for a
 * retrieval experiment: a subdivision is the unit a human would cite, so it
 * gives an unambiguous ground truth to score retrieval against. A chunker that
 * ignores it is measurably worse, which is the point of eval.ts.
 */
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { resolve } from "node:path";

const SRC = "https://www.revisor.mn.gov/statutes/cite/245D/full";
const RAW = resolve("corpus-raw.html");
const OUT = resolve("data/units.json");

export interface Unit {
  /** "245D.04" */
  section: string;
  /** "SERVICE RECIPIENT RIGHTS." */
  sectionTitle: string;
  /** "1", "2", "10a"; empty when a section has no subdivisions. */
  subd: string;
  /** The subdivision's own headnote. */
  subdTitle: string;
  /** The citation a person would actually write, and the eval's gold label. */
  cite: string;
  text: string;
  url: string;
}

/** Two kinds of text follow the law itself and must not be indexed.
 *  `History:` is the amendment trail, which is citation metadata rather than a
 *  rule, and it drags unrelated years and chapter numbers into the embedding.
 *  The Revisor's site chrome ("Official Publication of the State of Minnesota
 *  ... Visiting the Capitol ...") sits after the final section and would
 *  otherwise be absorbed into whichever unit comes last; it surfaced in a
 *  screenshot of 245D.33 before this was added. */
const TRAILER = /\s*(History:|Official Publication of the State of Minnesota)[\s\S]*$/;

const strip = (h: string) =>
  h.replace(/<[^>]+>/g, " ")
   .replace(/&nbsp;/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"')
   .replace(/&#x27;|&apos;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">")
   .replace(/\s+/g, " ").replace(TRAILER, "").trim();

async function html(): Promise<string> {
  if (existsSync(RAW)) return readFileSync(RAW, "utf8");
  const r = await fetch(SRC, { headers: { "user-agent": "Mozilla/5.0" } });
  if (!r.ok) throw new Error(`revisor.mn.gov returned ${r.status}`);
  const t = await r.text();
  writeFileSync(RAW, t);
  return t;
}

export function parse(doc: string): Unit[] {
  const units: Unit[] = [];
  // Sections are siblings, not nested, so splitting on the opening tag is safe
  // and avoids needing a balanced-tag parser for one well-formed page.
  const sections = doc.split(/<div class="section" id="stat\./).slice(1);

  for (const raw of sections) {
    const idEnd = raw.indexOf('"');
    const section = raw.slice(0, idEnd);
    const titleM = raw.match(/<h1 class="shn">([\s\S]*?)<\/h1>/);
    if (!titleM) continue;
    const heading = strip(titleM[1]);
    const sectionTitle = heading.replace(new RegExp(`^${section}\\s*`), "");
    const url = `https://www.revisor.mn.gov/statutes/cite/${section}`;

    const subds = raw.split(/<div class="subd" id="stat\./).slice(1);

    if (subds.length === 0) {
      // A section with no subdivisions (245D.01 CITATION is one). Keep the whole
      // body as a single unit rather than dropping it.
      const body = strip(raw.slice(titleM.index! + titleM[0].length));
      if (body.length > 40) {
        units.push({ section, sectionTitle, subd: "", subdTitle: "", cite: section, text: body, url });
      }
      continue;
    }

    for (const sraw of subds) {
      const sid = sraw.slice(0, sraw.indexOf('"'));            // 245D.04.1
      const subd = sid.split(".").slice(2).join(".");           // 1
      const hM = sraw.match(/<h2 class="subd_no">([\s\S]*?)<\/h2>/);
      const subdTitle = hM ? strip(hM[1]).replace(/^Subdivision \d+\.|^Subd\. [\w]+\./, "").trim() : "";
      const bodyStart = hM ? hM.index! + hM[0].length : 0;
      const text = strip(sraw.slice(bodyStart));
      if (text.length < 40) continue;
      units.push({
        section, sectionTitle, subd, subdTitle,
        cite: `${section} subd. ${subd}`,
        text, url: `${url}#stat.${sid}`,
      });
    }
  }
  return units;
}

// tsx rewrites argv[1], so compare resolved paths rather than the raw string.
if (process.argv[1] && resolve(process.argv[1]).endsWith("ingest.ts")) {
  const units = parse(await html());
  writeFileSync(OUT, JSON.stringify(units, null, 1));
  const chars = units.reduce((n, u) => n + u.text.length, 0);
  const sections = new Set(units.map((u) => u.section)).size;
  console.log(`${units.length} units across ${sections} sections, ${chars.toLocaleString()} characters`);
  console.log(`longest unit ${Math.max(...units.map((u) => u.text.length)).toLocaleString()} chars`);
  console.log(`-> ${OUT}`);
}
