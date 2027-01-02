# Surgical Video Search — Cloudflare Worker (Together AI ZDR + Anonymous Telemetry)

This lightweight Cloudflare Worker securely proxies two optional features for the static GitHub Pages webapp so your **Together AI API key never enters browser code**:

1. `POST /api/expand` — Calls Together AI (`meta-llama/Llama-3.3-70B-Instruct-Turbo`) using your Zero Data Retention (ZDR) account to generate 2–4 concise surgical synonym phrasings.
2. `POST /api/telemetry` — Stores anonymous search queries and clip confidence/similarity scores in Cloudflare D1 (SQLite). Never stores IP addresses, video filenames, or thumbnails.

## One-Time Setup Guide

Run these commands from the `cloudflare-worker/` directory:

```bash
cd cloudflare-worker
npm install

# 1. Sign in to your Cloudflare account (opens browser)
npx wrangler login

# 2. Create the free Cloudflare D1 SQLite database for telemetry
npx wrangler d1 create surgical-video-search-telemetry
```

3. Copy the `database_id` printed by Wrangler and paste it into `cloudflare-worker/wrangler.jsonc` (replacing `database_id`), then run `npm run types` to keep `worker-configuration.d.ts` synced.

```bash
# 4. Initialize the database table on Cloudflare
npm run db:init:remote

# 5. Store your Together AI API Token as an encrypted Cloudflare Secret
#    (NEVER commit this token to git or put it in .env.production!)
npx wrangler secret put TOGETHER_API_KEY

# 6. Deploy the Worker
npm run deploy
```

Wrangler will print your live Worker URL, e.g.:
`https://surgical-video-search-api.<your-subdomain>.workers.dev`

### Connect the Worker URL to the Webapp

1. **Production build (`.env.production`):**
   Set `VITE_API_BASE_URL=https://surgical-video-search-api.<your-subdomain>.workers.dev` in `../.env.production` (and/or in GitHub Repo **Settings → Secrets and variables → Actions → Variables** as `VITE_API_BASE_URL`).
2. **Verify health:**
   Visit `https://surgical-video-search-api.<your-subdomain>.workers.dev/api/health` — it should return `{"ok":true,"hasTogetherKey":true,"hasTelemetryDb":true}`.

### Querying Collected Telemetry

```bash
npx wrangler d1 execute surgical-video-search-telemetry --remote \
  --command "SELECT created_at, query_text, scope, used_llm_expansion, top1_confidence, top1_score FROM search_events ORDER BY id DESC LIMIT 25;"
```
