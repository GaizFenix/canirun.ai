#!/usr/bin/env -S pnpm exec tsx
/**
 * Ultimate Ollama model catalog scraper.
 *
 * Strategy:
 * 1. Fetch ALL search pages via HTMX pagination (hx-get="/search?page=N")
 *    with both "popular" and "newest" sorts to catch every model.
 * 2. For each model slug:
 *    - Fetch /library/{slug}       → description, capabilities, pulls.
 *    - Fetch /library/{slug}/tags  → tag variants with size, params, context, quantization.
 * 3. Write structured JSON to out/ollama_models.json.
 * 4. Compare against packages/models/src/index.ts and report missing models.
 *    With --report-file, also write a Markdown report: summary, candidates
 *    to review, cloud-only models skipped and catalog ids no longer listed.
 *    It is report-only and fails if no model is found (markup changed).
 *
 * Usage:
 *   pnpm exec tsx scripts/scrape-ollama.ts
 *   pnpm exec tsx scripts/scrape-ollama.ts --limit 10
 *   pnpm exec tsx scripts/scrape-ollama.ts --out src/data/ollama-catalog.json
 *   pnpm exec tsx scripts/scrape-ollama.ts --report-file out/missing-models.md
 */

import { writeFileSync, mkdirSync, readFileSync, existsSync } from "fs";
import { join, dirname } from "path";
import { fileURLToPath } from "url";

const scriptDir = dirname(fileURLToPath(import.meta.url));

const BASE = "https://ollama.com";
const UA =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";
const CONCURRENCY = 6;
const RATE_LIMIT_MS = 120;
const MAX_PAGES = 50; // safety limit

const NUM_ABBR: Record<string, number> = {
  K: 1_000,
  M: 1_000_000,
  B: 1_000_000_000,
};
const CAPABILITY_KEYWORDS = new Set([
  "tools",
  "thinking",
  "vision",
  "embedding",
  "multimodal",
  "reasoning",
  "code",
  "cloud",
]);

// ── Types ─────────────────────────────────────────────────

interface Variant {
  tag: string;
  params: string | null;
  size_text: string | null;
  size_bytes: number | null;
  context: string | null;
  input: string | null;
  quantization: string | null;
}

interface OllamaModel {
  slug: string;
  name: string | null;
  pulls: number | null;
  pulls_text: string | null;
  capabilities: string[];
  blurb: string | null;
  description: string | null;
  updated: string | null;
  /** Absolute date (YYYY-MM-DD) from the card's "Updated <date>" tooltip. */
  updated_at: string | null;
  /** Listed only as a cloud model: no local weights to run. */
  cloud_only: boolean;
  tags_count: number | null;
  variants: Variant[];
  default_params: string | null;
  default_size: string | null;
  available_sizes?: string[];
  error?: string;
}

interface ScrapedData {
  scraped_at: string;
  total_models: number;
  models: OllamaModel[];
}

// ── Fetch with retry ──────────────────────────────────────

async function fetchPage(
  url: string,
  headers: Record<string, string> = {},
  retries = 3
): Promise<string> {
  for (let i = 0; i < retries; i++) {
    try {
      const res = await fetch(url, {
        headers: { "User-Agent": UA, ...headers },
        signal: AbortSignal.timeout(30000),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.text();
    } catch (e: any) {
      if (i === retries - 1) throw e;
      await sleep(500 * (i + 1));
    }
  }
  throw new Error("Unreachable");
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

// ── Parse pulls ──────────────────────────────────────────

function parsePulls(text: string): number | null {
  const m = text.match(/([0-9]+(?:\.[0-9]+)?)([KMB])?/i);
  if (!m) return null;
  let num = parseFloat(m[1]);
  if (m[2]) num *= NUM_ABBR[m[2].toUpperCase()] || 1;
  return Math.round(num);
}

function parseSize(text: string): number | null {
  const m = text.match(/([0-9]+(?:\.[0-9]+)?)\s*(KB|MB|GB|TB)/i);
  if (!m) return null;
  const num = parseFloat(m[1]);
  const mult: Record<string, number> = {
    KB: 1024,
    MB: 1024 ** 2,
    GB: 1024 ** 3,
    TB: 1024 ** 4,
  };
  return Math.round(num * (mult[m[2].toUpperCase()] || 1));
}

// ── Parse search page (HTMX response) ────────────────────

function decodeEntities(text: string): string {
  return text
    .replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(Number(n)))
    .replace(/&#x([0-9a-f]+);/gi, (_, n) => String.fromCodePoint(parseInt(n, 16)))
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&nbsp;/g, " ")
    .replace(/&amp;/g, "&");
}

// "December 14, 2026" → "2026-12-14" (null if it does not parse).
function toIsoDate(text: string): string | null {
  const time = Date.parse(`${text} UTC`);
  return Number.isNaN(time) ? null : new Date(time).toISOString().slice(0, 10);
}

function parseSearchPage(html: string): OllamaModel[] {
  const models: OllamaModel[] = [];

  // Each model card is an <a href="/library/{slug}" class="group ...">; the
  // rest of the class list changes with each redesign, so only "group" is
  // matched. Splitting on it gives the slug and one chunk per card.
  const parts = html.split(/<a href="\/library\/([^"#?:]+)" class="group[^"]*">/);

  for (let i = 1; i < parts.length; i += 2) {
    const slug = parts[i].trim();
    const item = (parts[i + 1] || "").split("</a>")[0];

    // Pulls — exact count in the tooltip, short form in the inner span:
    // <span title="310,411 downloads">…<span >310.4K</span></span>
    const pullsMatch = item.match(
      /title="([\d,]+) (?:downloads?|pulls?)"[\s\S]*?<span\s*>([^<]+)<\/span>/i
    );
    let pulls: number | null = null;
    let pullsText: string | null = null;
    if (pullsMatch) {
      pulls = parseInt(pullsMatch[1].replace(/,/g, ""), 10) || null;
      pullsText = pullsMatch[2].trim();
    }

    // Blurb — the card's only paragraph
    const blurbMatch = item.match(/<p[^>]*>([^<]+)<\/p>/i);
    const blurb = blurbMatch ? decodeEntities(blurbMatch[1].trim()) : null;

    // Parameter-size chips (hex background), e.g. "9b", "35b-a3b"
    const sizes: string[] = [];
    const sizePattern =
      /<span[^>]*class="[^"]*bg-\[#[0-9a-fA-F]{3,8}\][^"]*"[^>]*>([^<]+)<\/span>/gi;
    let sm: RegExpExecArray | null;
    while ((sm = sizePattern.exec(item)) !== null) {
      sizes.push(sm[1].trim().toLowerCase());
    }

    // Capabilities from colored badge spans
    const capabilities: string[] = [];
    const badgePattern =
      /<span[^>]*class="[^"]*(?:bg-(?:indigo|blue|green|purple|pink|cyan|yellow|red|orange|emerald|teal)-\d+)[^"]*"[^>]*>([^<]+)<\/span>/gi;
    let bm: RegExpExecArray | null;
    while ((bm = badgePattern.exec(item)) !== null) {
      const cap = bm[1].trim().toLowerCase();
      if (CAPABILITY_KEYWORDS.has(cap)) capabilities.push(cap);
    }

    // Tags count — "<span >8 tags</span>"
    const tagsMatch = item.match(/<span\s*>(\d+) tags?<\/span>/i);
    const tagsCount = tagsMatch ? parseInt(tagsMatch[1], 10) || null : null;

    // Updated — <span … title="Updated December 14, 2026">1w</span>
    const updMatch = item.match(/title="Updated ([^"]+)"[^>]*>([^<]*)</i);
    const updatedAt = updMatch ? toIsoDate(updMatch[1].trim()) : null;
    const updated = updMatch ? updMatch[2].trim() || updMatch[1].trim() : null;

    const uniqueCaps = [...new Set(capabilities)].sort();

    models.push({
      slug,
      name: null,
      pulls,
      pulls_text: pullsText,
      capabilities: uniqueCaps,
      blurb,
      description: null,
      updated,
      updated_at: updatedAt,
      // Cloud-only cards carry the "cloud" badge and no size chip or
      // download count, since there are no weights to pull.
      cloud_only: uniqueCaps.includes("cloud") && sizes.length === 0 && pulls === null,
      tags_count: tagsCount,
      variants: [],
      default_params: null,
      default_size: null,
      available_sizes: sizes,
    });
  }

  return models;
}

// ── Parse library page ────────────────────────────────────

function parseLibrary(html: string, model: OllamaModel): void {
  // Name from the og:title meta tag (more stable than the nested page-body markup)
  const nameMatch = html.match(/<meta\s+property="og:title"\s+content="([^"]+)"/i);
  if (nameMatch) model.name = nameMatch[1].trim();

  // Description from meta
  const metaMatch = html.match(
    /<meta\s+name="description"\s+content="([^"]+)"/i
  );
  if (metaMatch) model.description = metaMatch[1].trim();

  // Pulls — value span comes before the "Downloads" label span
  if (!model.pulls) {
    const pullMatch = html.match(
      /<span\s*>([^<]+)<\/span>\s*<span class="hidden sm:flex">&nbsp;Downloads<\/span>/i
    );
    if (pullMatch) {
      const raw = pullMatch[1].trim();
      model.pulls_text = raw;
      model.pulls = parsePulls(raw);
    }
  }

  // Updated — "Updated" label span comes before the value span
  if (!model.updated) {
    const updMatch = html.match(
      /<span class="hidden sm:flex">Updated&nbsp;<\/span>\s*<span\s*>([^<]+)<\/span>/i
    );
    if (updMatch) model.updated = updMatch[1].trim();
  }

  // Available parameter sizes from the hex-background size chips
  const sizes: string[] = [];
  const sizePattern =
    /<span[^>]*class="[^"]*bg-\[#[0-9a-fA-F]{3,8}\][^"]*"[^>]*>([^<]+)<\/span>/gi;
  let sm: RegExpExecArray | null;
  while ((sm = sizePattern.exec(html)) !== null) {
    sizes.push(sm[1].trim().toLowerCase());
  }
  if (sizes.length) model.available_sizes = [...new Set(sizes)];

  // Capabilities from colored badge spans
  const caps = new Set(model.capabilities);
  const chipPattern =
    /<span[^>]*class="[^"]*(?:bg-(?:indigo|blue|green|purple|pink|cyan|yellow|red|orange|emerald|teal)-\d+)[^"]*"[^>]*>([^<]+)<\/span>/gi;
  let cm: RegExpExecArray | null;
  while ((cm = chipPattern.exec(html)) !== null) {
    const txt = cm[1].trim().toLowerCase();
    if (CAPABILITY_KEYWORDS.has(txt)) caps.add(txt);
  }
  model.capabilities = [...caps].sort();
}

// ── Parse tags page ───────────────────────────────────────

function parseTags(html: string, model: OllamaModel): void {
  const variants: Variant[] = [];
  const seen = new Set<string>();

  // The tags page has two layouts:
  // Mobile: <a href="/library/slug:tag" class="md:hidden ..."> with inline text
  // Desktop: grid with col-span-2 <p> elements for size and context
  //
  // We parse the mobile layout since it has all info in a single block:
  // "6488c96fa5fa • 6.6GB • 256K context window • Text, Image input • 6 days ago"

  const escapedSlug = model.slug.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

  // Find each mobile tag link block
  const mobilePattern = new RegExp(
    `<a\\s+href="/library/${escapedSlug}:([^"]+)"\\s+class="md:hidden[^>]*>([\\s\\S]*?)</a>`,
    "gi"
  );
  let tm: RegExpExecArray | null;

  while ((tm = mobilePattern.exec(html)) !== null) {
    const tagName = tm[1];
    const fullTag = `${model.slug}:${tagName}`;
    if (seen.has(fullTag)) continue;
    seen.add(fullTag);

    const block = tm[2].replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");

    // Size (e.g., "6.6GB", "17GB")
    const sizeMatch = block.match(/([0-9]+(?:\.[0-9]+)?)\s*(KB|MB|GB|TB)/i);
    const sizeText = sizeMatch ? sizeMatch[0].trim() : null;
    const sizeBytes = sizeText ? parseSize(sizeText) : null;

    // Context length (e.g., "256K")
    const ctxMatch = block.match(/(\d+(?:\.\d+)?K)\s*context/i);
    const contextLen = ctxMatch ? ctxMatch[1] : null;

    // Input type (Text, Image, Vision, Audio)
    const inputTypes: string[] = [];
    const inputPattern = /\b(Text|Image|Vision|Audio)\b/gi;
    let im: RegExpExecArray | null;
    while ((im = inputPattern.exec(block)) !== null) {
      const t = im[1].charAt(0).toUpperCase() + im[1].slice(1).toLowerCase();
      if (!inputTypes.includes(t)) inputTypes.push(t);
    }
    const input = inputTypes.length > 0 ? inputTypes.join(", ") : null;

    // Parameters from tag name
    const paramMatch = tagName.match(/^([0-9]+(?:\.[0-9]+)?[bBtT])/);
    const params = paramMatch ? paramMatch[1].toLowerCase() : null;

    // Quantization from tag name
    let quantization: string | null = null;
    const quantMatch = tagName.match(
      /(q[0-9]+_[A-Za-z0-9_]+|bf16|fp16|f16|f32|int[48])/i
    );
    if (quantMatch) quantization = quantMatch[1].toLowerCase();

    variants.push({
      tag: fullTag,
      params,
      size_text: sizeText,
      size_bytes: sizeBytes,
      context: contextLen,
      input,
      quantization,
    });
  }

  // If mobile parsing failed, fall back to desktop grid parsing
  if (variants.length === 0) {
    const desktopPattern = new RegExp(
      `href="/library/${escapedSlug}:([^"]+)"[^>]*class="group-hover:underline"`,
      "gi"
    );
    while ((tm = desktopPattern.exec(html)) !== null) {
      const tagName = tm[1];
      const fullTag = `${model.slug}:${tagName}`;
      if (seen.has(fullTag)) continue;
      seen.add(fullTag);

      // Get surrounding context
      const start = Math.max(0, tm.index - 100);
      const end = Math.min(html.length, tm.index + 800);
      const ctx = html.slice(start, end).replace(/<[^>]+>/g, " ");

      const sizeMatch = ctx.match(/([0-9]+(?:\.[0-9]+)?)\s*(KB|MB|GB|TB)/i);
      const ctxMatch = ctx.match(/(\d+(?:\.\d+)?K)/);
      const paramMatch = tagName.match(/^([0-9]+(?:\.[0-9]+)?[bBtT])/);
      let quantization: string | null = null;
      const quantMatch = tagName.match(/(q[0-9]+_[A-Za-z0-9_]+|bf16|fp16|f16|f32|int[48])/i);
      if (quantMatch) quantization = quantMatch[1].toLowerCase();

      variants.push({
        tag: fullTag,
        params: paramMatch ? paramMatch[1].toLowerCase() : null,
        size_text: sizeMatch ? sizeMatch[0].trim() : null,
        size_bytes: sizeMatch ? parseSize(sizeMatch[0]) : null,
        context: ctxMatch ? ctxMatch[1] : null,
        input: null,
        quantization,
      });
    }
  }

  model.variants = variants;
  model.tags_count = variants.length || model.tags_count;

  // Extract default params/size from the "latest" or first variant
  const defaultVar =
    variants.find((v) => v.tag.endsWith(":latest")) || variants[0];
  if (defaultVar) {
    // The ":latest" tag name has no size in it, so its own params regex
    // match is always null — infer it from a sibling variant that shares
    // the same size in bytes (e.g. an explicit "8b" tag) instead.
    let params = defaultVar.params;
    if (!params && defaultVar.size_bytes) {
      const sibling = variants.find(
        (v) =>
          v !== defaultVar && v.params && v.size_bytes === defaultVar.size_bytes
      );
      if (sibling) params = sibling.params;
    }
    model.default_params = params;
    model.default_size = defaultVar.size_text;
  }

  // If no default_params from variants, use available_sizes from library page
  if (!model.default_params && model.available_sizes?.length) {
    model.default_params = model.available_sizes[0];
  }
}

// ── Scrape one model ──────────────────────────────────────

async function scrapeModel(model: OllamaModel): Promise<void> {
  try {
    const [libHtml, tagsHtml] = await Promise.all([
      fetchPage(`${BASE}/library/${model.slug}`),
      fetchPage(`${BASE}/library/${model.slug}/tags`),
    ]);
    parseLibrary(libHtml, model);
    parseTags(tagsHtml, model);
  } catch (e: any) {
    model.error = e.message;
  }
}

// ── Concurrent pool ───────────────────────────────────────

async function pool<T>(
  items: T[],
  concurrency: number,
  fn: (item: T, i: number) => Promise<void>
): Promise<void> {
  let idx = 0;
  const total = items.length;

  async function worker() {
    while (idx < total) {
      const i = idx++;
      await fn(items[i], i);
      await sleep(RATE_LIMIT_MS);
    }
  }

  await Promise.all(
    Array.from({ length: Math.min(concurrency, total) }, () => worker())
  );
}

// Days since the model was last updated, for recency filtering and sorting.
// Uses the absolute date when the card had one; otherwise parses Ollama's
// relative strings (e.g. "6 days ago", "a day ago", "1mo", "12m", "just now").
// Returns null when the date is unknown, so callers do not mistake an
// unparsed date for an old model.
function daysAgo(model: OllamaModel): number | null {
  if (model.updated_at) {
    const time = Date.parse(model.updated_at);
    if (!Number.isNaN(time)) return Math.max(0, (Date.now() - time) / 86_400_000);
  }
  const updated = model.updated;
  if (!updated) return null;
  const s = updated.toLowerCase().trim().replace(/^an?\s+/, "1 ");
  if (["now", "just now", "today"].includes(s)) return 0;
  if (s === "yesterday") return 1;

  // Long form ("4 months ago") or the short form of the current cards
  // ("1mo", "12m"). "mo" is listed before "m" so months are not read as minutes.
  const match = s.match(
    /^(\d+)\s*(second|minute|hour|day|week|month|year|sec|min|mo|s|m|h|d|w|y)s?(?:\s*ago)?$/
  );
  if (!match) return null;

  const n = Number(match[1]);
  const unit = match[2];
  const perDay: Record<string, number> = {
    second: 0,
    sec: 0,
    s: 0,
    minute: 1 / 1440,
    min: 1 / 1440,
    m: 1 / 1440,
    hour: 1 / 24,
    h: 1 / 24,
    day: 1,
    d: 1,
    week: 7,
    w: 7,
    month: 30,
    mo: 30,
    year: 365,
    y: 365,
  };
  return unit in perDay ? n * perDay[unit] : null;
}

// Formats a model's default params for display, flagging that it's just
// the default when the model has more than one tagged version (since in
// that case the params shown don't describe every variant).
function formatParams(model: OllamaModel): string {
  if (!model.default_params) return "?";
  const versions = model.tags_count ?? model.variants.length;
  return versions > 1
    ? `${model.default_params} params (default)`
    : `${model.default_params} params`;
}

// ── Main ──────────────────────────────────────────────────

async function main() {
  const args = process.argv.slice(2);
  const limitIdx = args.indexOf("--limit");
  const limit = limitIdx !== -1 ? parseInt(args[limitIdx + 1]) || 0 : 0;
  const outIdx = args.indexOf("--out");
  const outPath = outIdx !== -1 ? args[outIdx + 1] : "out/ollama_models.json";
  const reportIdx = args.indexOf("--report-file");
  const reportPath = reportIdx !== -1 ? args[reportIdx + 1] : null;

  console.log("🔍 Ultimate Ollama Scraper");
  console.log("=".repeat(60));

  // 1. Fetch all search pages using BOTH sorts to catch everything
  const slugMap = new Map<string, OllamaModel>();
  // Search pages that still failed after retries: the crawl is then partial.
  const failedPages: string[] = [];
  const sorts = ["popular", "newest"];

  for (const sort of sorts) {
    let page = 1;
    let emptyPages = 0;

    while (page <= MAX_PAGES && emptyPages < 2) {
      const sortParam = sort === "popular" ? "" : `&o=${sort}`;
      const url = `${BASE}/search?page=${page}${sortParam}`;

      process.stdout.write(
        `\r  Fetching [${sort}] page ${page}...                    `
      );

      try {
        const html = await fetchPage(url, { "HX-Request": "true" });
        const pageModels = parseSearchPage(html);

        if (pageModels.length === 0) {
          emptyPages++;
          page++;
          continue;
        }

        emptyPages = 0;
        for (const m of pageModels) {
          if (!slugMap.has(m.slug)) {
            slugMap.set(m.slug, m);
          }
        }

        if (limit && slugMap.size >= limit) break;
        page++;
      } catch (e: any) {
        console.error(`\n  Failed page ${page} [${sort}]: ${e.message}`);
        failedPages.push(`${sort} page ${page}: ${e.message}`);
        emptyPages++;
        page++;
      }

      await sleep(80);
    }

    if (limit && slugMap.size >= limit) break;
  }

  const allModels = [...slugMap.values()];
  if (limit) allModels.length = Math.min(allModels.length, limit);

  console.log(
    `\n\n  Discovered ${allModels.length} unique model slugs\n`
  );

  // An empty result means ollama.com changed its markup, not that the
  // catalog is empty: fail loudly instead of writing an empty catalog.
  if (allModels.length === 0) {
    throw new Error(
      "No models found on ollama.com/search: the page markup probably changed and parseSearchPage needs updating."
    );
  }

  // 2. Scrape details for each model
  let done = 0;
  const errors: string[] = [];

  await pool(allModels, CONCURRENCY, async (model) => {
    await scrapeModel(model);
    done++;

    const status = model.error
      ? `ERR: ${model.error}`
      : `${model.tags_count || 0} tags`;
    const params = model.default_params || "?";
    const caps = model.capabilities.join(",") || "-";

    process.stdout.write(
      `\r  [${done}/${allModels.length}] ${model.slug.padEnd(30)} ${params.padEnd(8)} ${(model.pulls_text || "-").padEnd(10)} ${status.slice(0, 30)}`
    );

    if (model.error) errors.push(`${model.slug}: ${model.error}`);
  });

  console.log("\n");

  // 3. Sort by pulls descending
  allModels.sort((a, b) => (b.pulls || 0) - (a.pulls || 0));

  // 4. Write output
  const data: ScrapedData = {
    scraped_at: new Date().toISOString(),
    total_models: allModels.length,
    models: allModels,
  };

  const dir = dirname(outPath);
  if (dir && dir !== ".") mkdirSync(dir, { recursive: true });
  writeFileSync(outPath, JSON.stringify(data, null, 2));
  console.log(`  Wrote ${outPath} with ${allModels.length} models`);

  if (errors.length) {
    console.log(`\n  ${errors.length} errors:`);
    for (const e of errors) console.log(`    - ${e}`);
  }

  // 5. Print summary table
  console.log(
    `\n  ${"#".padStart(4)} ${"Slug".padEnd(32)} ${"Params".padEnd(10)} ${"Pulls".padStart(12)} ${"Size".padEnd(10)} ${"Capabilities".padEnd(30)} ${"Tags".padStart(5)}`
  );
  console.log("  " + "─".repeat(105));

  for (let i = 0; i < Math.min(40, allModels.length); i++) {
    const m = allModels[i];
    console.log(
      `  ${String(i + 1).padStart(4)} ${m.slug.padEnd(32)} ${(m.default_params || "?").padEnd(10)} ${(m.pulls_text || "-").padStart(12)} ${(m.default_size || "-").padEnd(10)} ${(m.capabilities.join(", ") || "-").padEnd(30)} ${String(m.tags_count || 0).padStart(5)}`
    );
  }

  // 6. Check for models missing from packages/models/src/index.ts
  const modelsPath = join(scriptDir, "../packages/models/src/index.ts");
  if (!existsSync(modelsPath) && reportPath) {
    throw new Error(
      `Model catalog not found at ${modelsPath}: cannot compare or write ${reportPath}.`
    );
  }
  if (existsSync(modelsPath)) {
    const content = readFileSync(modelsPath, "utf-8");

    // Extract all ollamaId values from the model catalog
    const ollamaIds = new Set<string>();
    const idPattern = /ollamaId:\s*["']([^"']+)["']/g;
    let idMatch: RegExpExecArray | null;
    while ((idMatch = idPattern.exec(content)) !== null) {
      // Extract base slug (before the colon)
      const id = idMatch[1].split(":")[0];
      ollamaIds.add(id);
    }

    const missing = allModels.filter((m) => !ollamaIds.has(m.slug));
    const present = allModels.filter((m) => ollamaIds.has(m.slug));

    console.log(`\n  ━━━ Coverage Report ━━━`);
    console.log(
      `  In catalog: ${present.length}/${allModels.length} (${Math.round((present.length / allModels.length) * 100)}%)`
    );
    console.log(`  Missing: ${missing.length} models\n`);

    // Filter to only show interesting models: runnable locally, not
    // embedding, popular enough to matter (>100K pulls), and recent enough
    // to be a genuine current release rather than a long-superseded legacy
    // model (updated within the last year). Sorted newest first.
    const MIN_PULLS = 100_000;
    const MAX_AGE_DAYS = 365;
    const isInteresting = (m: OllamaModel) =>
      !m.cloud_only &&
      !m.capabilities.includes("embedding") &&
      m.pulls !== null &&
      m.pulls > MIN_PULLS &&
      (daysAgo(m) ?? 0) <= MAX_AGE_DAYS; // unknown date: keep it in view

    const interestingMissing = missing
      .filter(isInteresting)
      .sort((a, b) => (daysAgo(a) ?? Infinity) - (daysAgo(b) ?? Infinity));

    const cloudMissing = missing.filter((m) => m.cloud_only);
    const boringMissing = missing
      .filter((m) => !m.cloud_only && !isInteresting(m))
      .sort((a, b) => (b.pulls || 0) - (a.pulls || 0));

    if (missing.length > 0) {
      if (interestingMissing.length > 0) {
        console.log(
          `  🔴 ${interestingMissing.length} INTERESTING models missing (>${MIN_PULLS.toLocaleString()} pulls, updated within ${MAX_AGE_DAYS} days, local, not embedding, newest first):`
        );
        console.log(
          `  ${"Slug".padEnd(32)} ${"Updated".padEnd(14)} ${"Pulls".padStart(12)} ${"Params".padEnd(20)} ${"Caps".padEnd(30)} ${"Blurb"}`
        );
        console.log("  " + "─".repeat(124));
        for (const m of interestingMissing) {
          console.log(
            `  ${m.slug.padEnd(32)} ${(m.updated_at || m.updated || "-").padEnd(14)} ${(m.pulls_text || "-").padStart(12)} ${formatParams(m).padEnd(20)} ${(m.capabilities.join(", ") || "-").padEnd(30)} ${(m.blurb || "-").slice(0, 40)}`
          );
        }
      }

      if (boringMissing.length > 0) {
        console.log(
          `\n  ⚪ ${boringMissing.length} other missing (embedding, low pulls or older than ${MAX_AGE_DAYS} days):`
        );
        for (const m of boringMissing.slice(0, 20)) {
          console.log(
            `     ${m.slug.padEnd(32)} ${(m.pulls_text || "-").padStart(12)} ${(m.capabilities.join(", ") || "-").padEnd(30)}`
          );
        }
      }

      if (cloudMissing.length > 0) {
        console.log(`\n  ☁️  ${cloudMissing.length} cloud-only models skipped`);
      }
    }

    // 7. Optional Markdown report (report-only: this never writes AIModel
    // entries itself, just surfaces candidates for a human to review).
    if (reportPath) {
      const report = buildReport({
        date: data.scraped_at.slice(0, 10),
        total: allModels.length,
        local: allModels.filter((m) => !m.cloud_only),
        present,
        interestingMissing,
        boringMissing,
        cloudMissing,
        // Only meaningful after a full crawl: with --limit or a failed
        // search page, ids that are still listed would look removed.
        staleIds: limit || failedPages.length
          ? []
          : [...ollamaIds].filter((id) => !id.includes("/") && !slugMap.has(id)),
        errors,
        failedPages,
        minPulls: MIN_PULLS,
        maxAgeDays: MAX_AGE_DAYS,
      });
      const reportDir = dirname(reportPath);
      if (reportDir && reportDir !== ".")
        mkdirSync(reportDir, { recursive: true });
      writeFileSync(reportPath, report);
      console.log(`\n  Wrote ${reportPath}`);
    }
  }

  console.log("\n  Done!");
}

// ── Markdown report ───────────────────────────────────────

interface ReportInput {
  date: string;
  total: number;
  local: OllamaModel[];
  present: OllamaModel[];
  interestingMissing: OllamaModel[];
  boringMissing: OllamaModel[];
  cloudMissing: OllamaModel[];
  /** Catalog ollamaIds (library ones) that ollama.com/search no longer lists. */
  staleIds: string[];
  errors: string[];
  /** Search pages that failed: counts and coverage may be incomplete. */
  failedPages: string[];
  minPulls: number;
  maxAgeDays: number;
}

// Scraped text is third-party: keep it from adding HTML or breaking tables.
const cell = (text: string | null | undefined) =>
  (text || "-")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\|/g, "\\|")
    .replace(/\s+/g, " ")
    .trim();

const modelLink = (m: OllamaModel) =>
  `[${m.slug.replace(/[[\]\\]/g, "\\$&")}](${BASE}/library/${encodeURIComponent(m.slug)})`;

const modelSizes = (m: OllamaModel) =>
  m.available_sizes?.length ? m.available_sizes.join(", ") : formatParams(m);

function buildReport(r: ReportInput): string {
  const localPresent = r.present.filter((m) => !m.cloud_only).length;
  const pct = r.local.length
    ? Math.round((localPresent / r.local.length) * 100)
    : 0;
  const highlights = [...r.interestingMissing]
    .sort((a, b) => (b.pulls || 0) - (a.pulls || 0))
    .slice(0, 5);

  const lines: string[] = [
    `# Ollama catalog report — ${r.date}`,
    "",
    "Report only: nothing here is added to the catalog automatically. Before adding a model to `packages/models/src/index.ts`, check that it comes from its official publisher (see `CONTRIBUTING.md`).",
    "",
    "## Summary",
    "",
    ...(r.failedPages.length
      ? [
          `> **Warning:** ${r.failedPages.length} search pages could not be fetched, so this crawl is incomplete. Counts and coverage may be low, and catalog ids missing from ollama.com are not checked. Run it again.`,
          "",
        ]
      : []),
    `- **Models on ollama.com:** ${r.total} (${r.local.length} runnable locally, ${r.total - r.local.length} cloud-only).`,
    `- **Already in the catalog:** ${localPresent} of the ${r.local.length} local models (${pct}%).`,
    `- **Candidates to review:** ${r.interestingMissing.length} (local, not embedding, more than ${r.minPulls.toLocaleString("en-US")} downloads, updated in the last ${r.maxAgeDays} days).`,
    `- **Other local models missing:** ${r.boringMissing.length} (embedding, fewer downloads or older).`,
  ];
  if (r.staleIds.length)
    lines.push(
      `- **Catalog ids not listed on ollama.com:** ${r.staleIds.length} (renamed or removed upstream?).`
    );
  if (r.errors.length)
    lines.push(`- **Scrape errors:** ${r.errors.length} models could not be read in full.`);

  if (highlights.length) {
    lines.push("", "### Most downloaded candidates", "");
    for (const m of highlights)
      lines.push(
        `- ${modelLink(m)}: ${m.pulls_text || "?"} downloads, updated ${m.updated_at || m.updated || "?"}. ${cell(m.blurb)}`
      );
  }

  lines.push("", `## Candidates to review (${r.interestingMissing.length}, newest first)`, "");
  if (r.interestingMissing.length) {
    lines.push(
      "| Model | Updated | Downloads | Sizes | Capabilities | Description |",
      "|---|---|---:|---|---|---|"
    );
    for (const m of r.interestingMissing)
      lines.push(
        `| ${modelLink(m)} | ${cell(m.updated_at || m.updated)} | ${cell(m.pulls_text)} | ${cell(modelSizes(m))} | ${cell(m.capabilities.join(", "))} | ${cell(m.blurb)} |`
      );
  } else {
    lines.push("No new candidates.");
  }

  const details = (title: string, body: string[]) => {
    lines.push("", "<details>", `<summary>${title}</summary>`, "", ...body, "", "</details>");
  };

  if (r.boringMissing.length)
    details(
      `Other local models missing (${r.boringMissing.length}, most downloaded first)`,
      r.boringMissing.map(
        (m) =>
          `- ${modelLink(m)}: ${m.pulls_text || "?"} downloads, updated ${m.updated_at || m.updated || "?"}${m.capabilities.length ? `, ${m.capabilities.join(", ")}` : ""}`
      )
    );

  if (r.cloudMissing.length)
    details(
      `Cloud-only models, skipped (${r.cloudMissing.length})`,
      r.cloudMissing.map((m) => `- ${modelLink(m)}: ${cell(m.blurb)}`)
    );

  if (r.staleIds.length)
    details(
      `Catalog ids not listed on ollama.com (${r.staleIds.length})`,
      r.staleIds.sort().map((id) => `- \`${id}\``)
    );

  if (r.failedPages.length)
    details(
      `Search pages that failed (${r.failedPages.length})`,
      r.failedPages.map((e) => `- ${cell(e)}`)
    );

  if (r.errors.length)
    details(`Scrape errors (${r.errors.length})`, r.errors.map((e) => `- ${cell(e)}`));

  lines.push("");
  return lines.join("\n");
}

main().catch((e) => {
  console.error(`\n  ✖ ${e instanceof Error ? e.message : e}`);
  process.exitCode = 1;
});
