/**
 * Web-demo port of backend/self_correcting_rag.py for Vercel functions.
 *
 * The graph is the same: translate -> retrieve -> grade -> (reformulate ->
 * retrieve, once) -> generate -> NLI critic -> (rewrite, up to twice).
 * What changes is what runs each step, because the full models cannot run
 * on serverless hardware:
 *
 *   full system (local GPU)          web demo
 *   -------------------------------  -----------------------------------
 *   Qwen-Legal 8B via Ollama          Gemini 2.5 Flash (+ 3.5 Flash-Lite
 *                                     for translating, grading, scoring)
 *   bge-m3 + ChromaDB                 BM25 over the same passages
 *   mDeBERTa NLI cross-encoder        Gemini scoring entailment per sentence
 *
 * Thresholds and retry limits match the original.
 */
import fs from "node:fs";
import path from "node:path";

export const GEN_MODEL = "gemini-2.5-flash";
export const FAST_MODEL = "gemini-3.5-flash-lite";
const NLI_PASS = 0.8; // same threshold as the mDeBERTa critic
const TOP_K = 6;

/* ─────────────────────────── corpus + BM25 ─────────────────────────── */

const STOP = new Set(
  "the a an of to in on for and or is are was were be by with as at from that this which what who whom how when where why does do did under any its it into than then there their them such shall may can will would should".split(" ")
);

export function tokenize(text) {
  return (String(text).toLowerCase().match(/[\p{L}\p{M}\p{N}]+/gu) || []).filter(
    (t) => t.length > 1 && !STOP.has(t)
  );
}

let index = null;

function loadIndex() {
  if (index) return index;
  const file = path.join(process.cwd(), "lib", "corpus.json");
  const docs = JSON.parse(fs.readFileSync(file, "utf8"));
  const tf = [];
  const df = new Map();
  let total = 0;
  for (const d of docs) {
    const counts = new Map();
    const toks = tokenize(d.text);
    for (const t of toks) counts.set(t, (counts.get(t) || 0) + 1);
    for (const t of counts.keys()) df.set(t, (df.get(t) || 0) + 1);
    tf.push({ counts, len: toks.length });
    total += toks.length;
  }
  index = { docs, tf, df, avg: total / docs.length };
  return index;
}

function bm25(query, k = TOP_K) {
  const { docs, tf, df, avg } = loadIndex();
  const N = docs.length;
  const terms = [...new Set(tokenize(query))];
  if (!terms.length) return [];
  const k1 = 1.5;
  const b = 0.75;
  const scored = [];
  for (let i = 0; i < N; i++) {
    const { counts, len } = tf[i];
    let s = 0;
    for (const t of terms) {
      const f = counts.get(t);
      if (!f) continue;
      const n = df.get(t);
      const idf = Math.log(1 + (N - n + 0.5) / (n + 0.5));
      s += idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + (b * len) / avg)));
    }
    if (s > 0) scored.push([s, i]);
  }
  scored.sort((x, y) => y[0] - x[0]);
  return scored.slice(0, k).map(([, i]) => docs[i]);
}

/* ─────────────────────────────── Gemini ────────────────────────────── */

export class RateLimited extends Error {}

async function gemini(model, { system, user, json, schema, temperature = 0 }) {
  const key = process.env.GEMINI_API_KEY;
  if (!key) throw new Error("GEMINI_API_KEY is not set");
  const generationConfig = { temperature };
  if (json) {
    generationConfig.responseMimeType = "application/json";
    if (schema) generationConfig.responseSchema = schema;
  }
  if (model === GEN_MODEL) generationConfig.thinkingConfig = { thinkingBudget: 0 };
  const body = JSON.stringify({
    systemInstruction: system ? { parts: [{ text: system }] } : undefined,
    contents: [{ role: "user", parts: [{ text: user }] }],
    generationConfig,
  });
  let res;
  // free-tier per-minute limits: wait briefly and retry before giving up
  for (const wait of [0, 4000, 9000]) {
    if (wait) await new Promise((r) => setTimeout(r, wait));
    res = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`, {
      method: "POST",
      headers: { "x-goog-api-key": key, "Content-Type": "application/json" },
      body,
    });
    if (res.status !== 429) break;
  }
  if (res.status === 429) throw new RateLimited("Gemini rate limit reached");
  if (!res.ok) throw new Error(`Gemini ${res.status}: ${(await res.text()).slice(0, 300)}`);
  const data = await res.json();
  const text = data.candidates?.[0]?.content?.parts?.map((p) => p.text || "").join("") ?? "";
  return text.trim();
}

/* ─────────────────────────────── helpers ───────────────────────────── */

const isNepali = (text) => /[ऀ-ॿ]/.test(text);
const unquote = (s) => s.trim().replace(/^['"]+|['"]+$/g, "").trim();

const translatorPrompt = (target) =>
  `You are a strict bilingual translator. Your ONLY task is to translate the text exactly into ${target}.
RULES:
1. STRICTLY DO NOT ANSWER the question.
2. DO NOT provide explanations.
3. Output ONLY the translation.

Example 1:
Text: 'What is the penalty for murder?'
Translation: 'हत्याको सजाय के हो?'

Example 2:
Text: 'संविधानको धारा ५ मा के छ?'
Translation: 'What is in Article 5 of the constitution?'`;

async function translate(text, target) {
  return unquote(await gemini(FAST_MODEL, { system: translatorPrompt(target), user: `Text: '${text}'\nTranslation:` }));
}

function splitSentences(answer) {
  const out = [];
  for (const seg of answer.split(/(?<=[।॥])\s*/)) {
    for (const s of seg.split(/(?<=[.!?])\s+(?=\S)/)) {
      const t = s.trim();
      if (t) out.push(t);
    }
  }
  return out;
}

const context = (docs) => docs.map((d) => d.text).join("\n\n");

/* ──────────────────────────────── nodes ────────────────────────────── */

function retrieve(question, translated) {
  const seen = new Set();
  const out = [];
  for (const d of [...bm25(question), ...(translated ? bm25(translated) : [])]) {
    if (seen.has(d.id)) continue;
    seen.add(d.id);
    out.push(d);
  }
  return out.slice(0, TOP_K);
}

async function grade(question, docs) {
  if (!docs.length) return "no";
  const text = await gemini(FAST_MODEL, {
    system: 'Grade relevance. Output ONLY: {"binary_score":"yes"} or {"binary_score":"no"}',
    user: `Question: ${question}\n\nDocuments:\n${docs.map((d, i) => `--- Chunk ${i + 1} ---\n${d.text}`).join("\n\n")}`,
    json: true,
  });
  try {
    return String(JSON.parse(text).binary_score).toLowerCase().trim() === "yes" ? "yes" : "no";
  } catch {
    return /yes/i.test(text) ? "yes" : "no";
  }
}

async function generate(state) {
  const { docs, flagged, draft, original, language, relevant } = state;
  if (!docs.length || relevant === "no") return "I couldn't find relevant information in the knowledge base.";
  const target = language === "ne" ? "Nepali" : "English";
  if (flagged.length) {
    return gemini(GEN_MODEL, {
      system: `You are a bilingual legal assistant. Rewrite the answer fixing/removing the flagged hallucinations.
Every sentence must be grounded in the context. Write your answer strictly in ${target}.
Context:
${context(docs)}
Previous draft:
${draft}
Flagged:
${flagged.map((s) => `- ${s}`).join("\n")}
Constraints: short standalone sentences, no bullet points.`,
      user: `Question: ${original}`,
    });
  }
  return gemini(GEN_MODEL, {
    system: `You are a bilingual legal assistant. Answer strictly from context. Write your answer strictly in ${target}.
Constraints: short standalone sentences, no bullet points.`,
    user: `Context:\n${context(docs)}\n\nQuestion: ${original}`,
  });
}

/* the mDeBERTa critic scores every (passage sentence, answer sentence) pair
   and keeps the best entailment probability; here one call scores each
   answer sentence against each retrieved chunk the same way */
async function critic(answer, docs) {
  if (/couldn't find relevant/i.test(answer)) return { flagged: [], citations: [] };
  const sentences = splitSentences(answer);
  if (!sentences.length) return { flagged: [], citations: [] };
  const text = await gemini(FAST_MODEL, {
    system: `You are a natural language inference (NLI) model. For each numbered HYPOTHESIS sentence, find the numbered PREMISE chunk that best entails it and give the probability (0 to 1) that the chunk ENTAILS the sentence. Entailment means the chunk states or directly implies it; plausible but unstated claims are NOT entailed. Return one item per hypothesis.`,
    user: `PREMISES:\n${docs.map((d, i) => `[${i}] ${d.text}`).join("\n\n")}\n\nHYPOTHESES:\n${sentences.map((s, i) => `(${i}) ${s}`).join("\n")}`,
    json: true,
    schema: {
      type: "ARRAY",
      items: {
        type: "OBJECT",
        properties: {
          hypothesis: { type: "INTEGER" },
          premise: { type: "INTEGER" },
          entailment: { type: "NUMBER" },
        },
        required: ["hypothesis", "premise", "entailment"],
      },
    },
  });
  let rows = [];
  try { rows = JSON.parse(text); } catch { rows = []; }
  const byIdx = new Map(rows.map((r) => [r.hypothesis, r]));
  const flagged = [];
  const citations = [];
  sentences.forEach((sentence, i) => {
    const r = byIdx.get(i);
    const score = Math.max(0, Math.min(1, Number(r?.entailment) || 0));
    const doc = docs[r?.premise];
    if (doc && score >= NLI_PASS) {
      citations.push({
        sentence,
        chunk_id: doc.id,
        nli_score: Math.round(score * 1e4) / 1e4,
        source_text: doc.text,
        document_id: doc.act,
        page_number: doc.section,
      });
    } else {
      flagged.push(sentence);
    }
  });
  return { flagged, citations };
}

/* ─────────────────────────────── runners ───────────────────────────── */

export async function runPipeline(question) {
  const language = isNepali(question) ? "ne" : "en";
  let translated = await translate(question, language === "ne" ? "English" : "Nepali");
  let query = question;
  let retrievalRetries = 0;
  let docs;
  let relevant;

  for (;;) {
    docs = retrieve(query, translated);
    relevant = await grade(query, docs);
    if (relevant === "yes" || retrievalRetries >= 1) break;
    const rewritten = unquote(
      await gemini(FAST_MODEL, {
        system: "Rewrite the question as a concise search query. STRICTLY DO NOT ANSWER the question. Output ONLY the query.",
        user: `Question: ${question}`,
      })
    );
    query = rewritten;
    translated = await translate(rewritten, language === "ne" ? "English" : "Nepali");
    retrievalRetries++;
  }

  let draft = "";
  let flagged = [];
  let citations = [];
  let baselineDraft = "";
  let baselineFlagged = null;
  let hallucinationRetries = 0;

  for (;;) {
    draft = await generate({ docs, flagged, draft, original: question, language, relevant });
    if (!baselineDraft) baselineDraft = draft;
    ({ flagged, citations } = await critic(draft, docs));
    if (baselineFlagged === null) baselineFlagged = [...flagged];
    if (!flagged.length) break;
    hallucinationRetries++;
    if (hallucinationRetries >= 2) break;
  }

  return {
    baseline: { answer: baselineDraft || draft, hallucinated_sentences: baselineFlagged || [] },
    corrected: { answer: draft, citations },
    hallucination_retries: hallucinationRetries,
    retrieval_retries: retrievalRetries,
  };
}

export async function runBaseline(question) {
  const docs = bm25(question);
  const answer = await gemini(GEN_MODEL, {
    system: "Answer strictly from the provided context. No external facts.",
    user: `Context:\n${context(docs)}\n\nQuestion: ${question}`,
  });
  return {
    baseline: { answer, hallucinated_sentences: [] },
    corrected: { answer, citations: [] },
  };
}
