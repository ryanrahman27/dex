"use strict";
const el = id => document.getElementById(id);
let running = false;
let ready = false;
async function request(url, body) {
  const res = await fetch(url, body === undefined ? {} : {
    method: "POST", headers: {"Content-Type":"application/json", "X-Taku":"dashboard"},
    body: JSON.stringify(body)
  });
  const data = await res.json();
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Check the scene settings.");
  return data;
}
function controls(busy) {
  el("go").disabled = busy || !ready;
  el("stop").disabled = !busy;
  el("fields").disabled = busy;
}
async function tick() {
  try {
    const s = await request("/state");
    if (s.busy || running) {
      const ts = Date.now();
      if (el("view").complete) el("view").src = "/view?t=" + ts;
      if (el("eye").complete) el("eye").src = "/view?eye=true&t=" + ts;
    }
    running = s.busy;
    controls(running);
    el("status").textContent = s.status;
    el("time").textContent = s.time ? s.time.toFixed(1) + " s simulated" : "";
    el("score").textContent = s.verified + " / " + s.total + " skills verified";
    const progress = document.querySelector("progress");
    progress.max = s.total || 1;
    progress.value = s.verified;
    el("routeLabel").textContent = (s.observed || "…") + (s.route ? "  /  " + s.route.join("  →  ") : "");
    if (el("moves").childElementCount !== s.moves.length) {
      el("moves").replaceChildren(...s.moves.map((m,i) => {
        const tag = document.createElement("span");
        tag.textContent = String(i + 1).padStart(2,"0") + "  " + m;
        return tag;
      }));
    }
  } catch {
    el("status").textContent = "Reconnecting";
    controls(true);
  }
  setTimeout(tick,running ? 80 : 500);
}
for (const preset of document.querySelectorAll("[data-path]")) {
  preset.onclick = () => {
    el("start").value = "A";
    el("route").value = preset.dataset.path;
    el("goal").value = "";
  };
}
el("setup").onsubmit = async event => {
  event.preventDefault();
  controls(true);
  el("error").textContent = "";
  try {
    await request("/start", {
      start:el("start").value, seed:Number(el("seed").value), profile:el("profile").value,
      speed:Number(el("speed").value), route:el("route").value, goal:el("goal").value
    });
    running = true;
  } catch (err) {
    el("error").textContent = err.message;
    controls(false);
  }
};
el("stop").onclick = () => request("/stop",{}).catch(e => el("error").textContent=e.message);
request("/config").then(config => {
  config.profiles.forEach(p => el("profile").add(new Option(p,p)));
  for (const [key,value] of Object.entries(config.defaults)) el(key).value=value;
  el("mode").textContent = config.model ? config.model + " · API enabled" : "Local planner";
  el("prompt").hidden = !config.model;
  ready = true;
  tick();
}).catch(() => el("status").textContent = "Cannot load settings");
