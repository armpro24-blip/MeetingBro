// Bundle the same transcript reader used by History into a self-contained HTML file.
import { build } from "vite";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

const result = await build({
  configFile: false,
  envFile: false,
  publicDir: false,
  esbuild: { jsx: "automatic" },
  define: { "process.env.NODE_ENV": JSON.stringify("production") },
  build: {
    write: false,
    lib: { entry: "src/demo.tsx", name: "MeetingBroDemo", formats: ["iife"] },
  },
});
const { output } = Array.isArray(result) ? result[0] : result;
const script = output.find(item => item.type === "chunk" && item.isEntry);
const css = output.find(item => item.type === "asset" && item.fileName.endsWith(".css"));
if (!script || !css || output.length !== 2) throw new Error("Expected one script and one stylesheet");
const notices = await Promise.all(["../../LICENSE", ...["react", "react-dom", "scheduler"]
  .map(name => `node_modules/${name}/LICENSE`)].map(path => readFile(path, "utf8")));
const licenses = [...new Set(notices)].join("\n").replaceAll("--", "- -");
const html = `<!doctype html>
<!-- MeetingBro, React, React DOM, Scheduler\n${licenses}-->
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>MeetingBro · Search a meeting</title>
<style>${css.source}</style></head>
<body><main id="root"></main><script>${script.code.replace(/<\/script/gi, "<\\/script")}</script></body></html>`;
const dir = process.argv[2] || "dist";
await mkdir(dir, { recursive: true });
const file = join(dir, "MeetingBro.html");
await writeFile(file, html);
console.log("Open " + file + " in your browser.");
