// Local preview server: serves public/ and mounts the Vercel functions in
// api/ so the dashboard can be developed without the Vercel CLI.
//
//   node scripts/dev-server.mjs            → http://localhost:3000
//   open http://localhost:3000/?dev=1      (skips the sign-in gate on localhost)
//
// /_repo/<file>.json|csv serves repo-root data files (scoreboard.json etc.) so
// a branch's freshly generated files can be previewed before they reach main.
import http from "node:http";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PUBLIC = path.join(ROOT, "public");
const PORT = Number(process.env.PORT || 3000);
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css",
  ".json": "application/json", ".csv": "text/csv", ".svg": "image/svg+xml", ".txt": "text/plain" };

async function sendFile(res, file) {
  try {
    const body = await readFile(file);
    res.writeHead(200, { "Content-Type": TYPES[path.extname(file)] || "application/octet-stream",
                         "Cache-Control": "no-store" });
    res.end(body);
  } catch {
    res.writeHead(404, { "Content-Type": "text/plain" });
    res.end("Not found");
  }
}

http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://${req.headers.host}`);
  const p = decodeURIComponent(url.pathname);

  const api = p.match(/^\/api\/([a-z0-9-]+)$/);
  if (api) {
    try {
      const mod = await import(pathToFileURL(path.join(ROOT, "api", `${api[1]}.js`)).href);
      req.query = Object.fromEntries(url.searchParams);
      if (req.method === "POST") {
        const chunks = [];
        for await (const c of req) chunks.push(c);
        try { req.body = JSON.parse(Buffer.concat(chunks).toString() || "{}"); } catch { req.body = {}; }
      }
      res.status = (code) => { res.statusCode = code; return res; };
      res.json = (obj) => { res.setHeader("Content-Type", "application/json"); res.end(JSON.stringify(obj)); return res; };
      res.send = (b) => { res.end(typeof b === "string" ? b : JSON.stringify(b)); return res; };
      await mod.default(req, res);
    } catch (e) {
      if (!res.headersSent) res.writeHead(500, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: String(e && e.message || e) }));
    }
    return;
  }

  const repo = p.match(/^\/_repo\/([A-Za-z0-9_.-]+\.(?:json|csv))$/);
  if (repo) return sendFile(res, path.join(ROOT, repo[1]));

  const rel = p === "/" ? "index.html" : p.replace(/^\/+/, "");
  const file = path.join(PUBLIC, rel);
  if (!file.startsWith(PUBLIC)) { res.writeHead(403); return res.end(); }
  return sendFile(res, path.extname(file) ? file : `${file}.html`);
}).listen(PORT, () => console.log(`dashboard dev server → http://localhost:${PORT}/?dev=1`));
