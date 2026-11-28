/**
 * Copies the static single-page app into dist/dafa/ for the hosted web demo
 * (served at darshankarna.com.np/dafa/). The serverless API lives in api/.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const out = path.join(root, "dist", "dafa");
fs.rmSync(path.join(root, "dist"), { recursive: true, force: true });
fs.mkdirSync(out, { recursive: true });
for (const f of ["index.html", "app.js", "style.css", "logo.png"]) {
  fs.copyFileSync(path.join(root, f), path.join(out, f));
}
fs.cpSync(path.join(root, "public"), out, { recursive: true });
console.log("web demo built in dist/dafa");
