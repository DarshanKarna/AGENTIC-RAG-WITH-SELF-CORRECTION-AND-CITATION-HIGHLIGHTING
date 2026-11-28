/**
 * Builds lib/corpus.json for the web demo: every unique context passage
 * from the project's datasets, with its source metadata.
 *
 *   node scripts/build-corpus.mjs
 *
 * The full system indexes these passages in ChromaDB with bge-m3; the web
 * demo searches the same passages with BM25 inside a Vercel function.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const data = path.join(here, "..", "..", "data");
const SOURCES = ["train_update.jsonl", "finaldata.jsonl", "external_nepal_5_law_qa.jsonl"];
const MAX_CHARS = 1800;

const seen = new Set();
const chunks = [];
for (const file of SOURCES) {
  const lines = fs.readFileSync(path.join(data, file), "utf8").split("\n");
  for (const line of lines) {
    if (!line.trim()) continue;
    let row;
    try { row = JSON.parse(line); } catch { continue; }
    const text = String(row.input || "").replace(/\s+/g, " ").trim().slice(0, MAX_CHARS);
    if (text.length < 80) continue;
    const key = text.slice(0, 400);
    if (seen.has(key)) continue;
    seen.add(key);
    const act = String(row.source_act || "unknown").slice(0, 90);
    const section = String(row.section ?? "").replace(/^Section\s*/i, "");
    chunks.push({
      id: `${act}_s${section || 0}_c${row.chunk_index ?? chunks.length}`,
      act,
      section,
      type: row.doc_type || "",
      text,
    });
  }
}

fs.writeFileSync(path.join(here, "..", "lib", "corpus.json"), JSON.stringify(chunks));
const mb = (fs.statSync(path.join(here, "..", "lib", "corpus.json")).size / 1e6).toFixed(1);
console.log(`corpus: ${chunks.length} passages, ${mb} MB`);
