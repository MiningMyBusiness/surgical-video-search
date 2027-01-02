import "./styles/main.css";
import { SurgicalSearchApp } from "./ui/app.ts";

const root = document.getElementById("app");
if (!root) {
  throw new Error("Missing #app mount element.");
}

const app = new SurgicalSearchApp(root);
app.init().catch((err) => {
  console.error("Failed to initialize Surgical Video Search:", err);
  const message = err instanceof Error ? err.message : String(err);
  const box = document.createElement("div");
  box.style.cssText =
    "padding: 32px; max-width: 640px; margin: 40px auto; background: #111823; border: 1px solid rgba(251,113,133,0.4); border-radius: 12px; color: #edf2f7;";

  const heading = document.createElement("h2");
  heading.style.cssText = "margin-top: 0; color: #fda4af;";
  heading.textContent = "Failed to load Surgical Video Search";

  const detail = document.createElement("p");
  detail.style.color = "#9fb0c7";
  detail.textContent = message;

  const hint = document.createElement("p");
  hint.style.cssText = "color: #6c7f99; font-size: 12px;";
  hint.innerHTML =
    "Verify that <code>public/meta/</code> and <code>VITE_ASSET_BASE_URL</code> assets are reachable.";

  box.append(heading, detail, hint);
  root.replaceChildren(box);
});
