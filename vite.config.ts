import { cpSync, existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";

const __dirname = dirname(fileURLToPath(import.meta.url));

/**
 * Copies only lightweight static directories (`public/meta` and `public/vendor`)
 * into `dist/` during production builds, intentionally skipping the local-dev
 * `public/media` symlink (production fetches binaries from Hugging Face via VITE_ASSET_BASE_URL).
 */
function copyStaticAppAssets(): Plugin {
  let outDir = "dist";
  return {
    name: "copy-static-app-assets",
    apply: "build",
    configResolved(config) {
      outDir = config.build.outDir;
    },
    closeBundle() {
      const publicRoot = resolve(__dirname, "public");
      const distRoot = resolve(__dirname, outDir);
      for (const subdir of ["meta", "vendor"]) {
        const src = resolve(publicRoot, subdir);
        const dst = resolve(distRoot, subdir);
        if (existsSync(src)) {
          cpSync(src, dst, { recursive: true });
        }
      }
    },
  };
}

export default defineConfig(({ mode }) => ({
  base: mode === "production" ? "/surgical-video-search/" : "/",
  worker: {
    format: "es",
  },
  build: {
    target: "es2022",
    sourcemap: false,
    copyPublicDir: false,
  },
  plugins: [copyStaticAppAssets()],
  server: {
    port: 5173,
    strictPort: false,
    fs: {
      // Allow following the local development symlink public/media -> remote_assets
      allow: [".."],
    },
  },
}));
