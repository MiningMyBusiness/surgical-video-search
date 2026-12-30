import "./styles/main.css";
import { SurgicalSearchApp } from "./ui/app.ts";

const root = document.getElementById("app");
if (!root) {
  throw new Error("Missing #app mount element.");
}

const app = new SurgicalSearchApp(root);
app.init().catch((err) => {
  console.error("Failed to initialize Surgical Video Search:", err);
  root.innerHTML = `
    <div style="padding: 32px; max-width: 640px; margin: 40px auto; background: #111823; border: 1px solid rgba(251,113,133,0.4); border-radius: 12px; color: #edf2f7;">
      <h2 style="margin-top: 0; color: #fda4af;">Failed to load Surgical Video Search</h2>
      <p style="color: #9fb0c7;">${err instanceof Error ? err.message : String(err)}</p>
      <p style="color: #6c7f99; font-size: 12px;">Verify that <code>public/meta/</code> and <code>VITE_ASSET_BASE_URL</code> assets are reachable.</p>
    </div>
  `;
});
