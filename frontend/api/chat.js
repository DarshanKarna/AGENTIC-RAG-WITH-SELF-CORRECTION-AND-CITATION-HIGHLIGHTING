import { runPipeline, runBaseline, GEN_MODEL, RateLimited } from "../lib/rag.js";
import { originAllowed } from "./_guard.js";

const MAX_QUESTION = 1000;

export default async function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return res.status(405).json({ detail: "Method not allowed" });
  }
  if (!originAllowed(req)) return res.status(403).json({ detail: "Origin not allowed" });

  const question = String(req.body?.question ?? "").trim();
  if (!question) return res.status(400).json({ detail: "Question cannot be empty." });
  if (question.length > MAX_QUESTION) return res.status(413).json({ detail: "Question is too long." });
  const mode = String(req.body?.mode || "agentic").toLowerCase();

  try {
    const t0 = Date.now();
    const result = mode === "baseline" ? await runBaseline(question) : await runPipeline(question);
    return res.status(200).json({
      ...result,
      inference_time_ms: Date.now() - t0,
      model_used: `${GEN_MODEL} (web demo)`,
      mode: mode === "baseline" ? "baseline" : "agentic",
    });
  } catch (e) {
    if (e instanceof RateLimited) {
      return res.status(429).json({ detail: "The web demo is busy (free-tier rate limit). Please try again in a minute." });
    }
    console.error("[chat]", e);
    return res.status(500).json({ detail: "Pipeline error. Please try again." });
  }
}
