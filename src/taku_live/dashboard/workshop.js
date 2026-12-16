"use strict";
const $ = id => document.getElementById(id);
let busy = false;
let ready = false;
let sequence = "";
const examples = {
  Build:"Fit red in socket one, gold in two and blue in three. Close the drawer and test the panel.",
  Swap:"Swap the red and blue keys. Keep gold in the middle, close up and test.",
  Rewire:"Return all three modules to the drawer, then rebuild in red, gold, blue order and test.",
  Strip:"Remove every module and store all three in the drawer. Leave the panel empty and the drawer closed."
};
async function request(url, body) {
  const result = await fetch(url, body ? {method:"POST", headers:{"Content-Type":"application/json","X-Taku":"dashboard"},body:JSON.stringify(body)} : {});
  const data = await result.json();
  if (!result.ok) throw new Error(typeof data.detail==="string" ? data.detail : "Check the work order and seed.");
  return data;
}
function render(code) {
  $("slots").replaceChildren(...[0,1,2].map(i => {
    const span = document.createElement("span");
    const c = (code[i] || "-").toUpperCase();
    span.className=c;
    span.textContent = (i+1)+" · "+c;
    return span;
  }));
}
function controls(running) {
  $("run").disabled=!ready || running;
  $("stop").disabled=!running;
  $("fields").disabled=running;
}
function draw(s) {
  $("status").textContent=s.status.replaceAll("_"," ");
  $("clock").textContent=s.seconds ? s.seconds.toFixed(1)+" S SIMULATED" : "MUJOCO 4";
  $("phase").textContent=s.phase || "";
  $("count").textContent=s.count+" / "+s.plan.length+" verified";
  $("sequence").textContent=s.goal || "";
  $("planner").textContent=s.source ? s.source.toUpperCase()+"  /  SKILLS" : "SKILL SEQUENCE";
  const progress=document.querySelector("progress");
  progress.max=s.plan.length||1;
  progress.value=s.count;
  const key=[s.plan.join(),s.count,s.busy].join(":");
  if (sequence===key) return;
  sequence=key;
  if (s.goal && s.busy) render(s.goal);
  if (!s.plan.length) {
    $("calls").textContent=s.busy ? "Reading the scene…" : "Choose a work order. The sequence appears here once the planner checks it.";
    return;
  }
  $("calls").replaceChildren(...s.plan.map((call,i)=>{
    const tag=document.createElement("span");
    tag.className=i<s.count?"passed":i===s.count&&s.busy?"now":"";
    tag.textContent=(i<s.count?"✓ ":String(i+1).padStart(2,"0")+"  ")+call.replaceAll("_"," ");
    return tag;
  }));
}
async function tick() {
  try {
    const s=await request("/state");
    if (busy || s.busy) {
      const stamp=Date.now();
      if (!s.busy || $("scene").complete) $("scene").src="/view?t="+stamp;
      if (!s.busy || $("eye").complete) $("eye").src="/view?eye=true&t="+stamp;
    }
    busy=s.busy;
    controls(busy);
    draw(s);
  } catch {
    $("status").textContent="Reconnecting";
    controls(true);
  }
  setTimeout(tick,busy ? 70 : 450);
}
$("goal").oninput=()=>render($("goal").value);
for(const btn of document.querySelectorAll("[data-preset]")) {
  btn.onclick=()=>{
    const [start,goal]=btn.dataset.preset.split(":");
    $("start").value=start;
    $("goal").value=goal;
    if (!$("language").hidden) $("prompt").value=examples[btn.textContent];
    render(goal);
  };
}
$("form").onsubmit=async event=>{
  event.preventDefault();
  controls(true);
  $("error").textContent="";
  try {
    await request("/start",{seed:Number($("seed").value),profile:$("profile").value,
        speed:Number($("speed").value),start:$("start").value,goal:$("goal").value,prompt:$("prompt").value});
    busy=true;
  } catch (e) {
    $("error").textContent=e.message;
    controls(false);
  }
};
$("stop").onclick=()=>request("/stop",{}).catch(e=>$("error").textContent=e.message);
request("/config").then(config=>{
  config.profiles.forEach(p=>$("profile").add(new Option(p,p)));
  for(const [k,v] of Object.entries(config.defaults)) $(k).value=v;
  $("language").hidden=!config.model;
  $("mode").textContent=config.model || "Local planner";
  render($("goal").value);
  ready=true;
  tick();
}).catch(()=>$("error").textContent="Cannot load the workshop.");
