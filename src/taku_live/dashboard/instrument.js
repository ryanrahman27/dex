"use strict";
const $ = id => document.getElementById(id);
let busy = false;
let ready = false;
const examples = {
  Sweep: ["dial 8, dial 92, dial 45", "Turn the dial to 8, then 92 and finish at 45."],
  Patch: ["plug in, fader 24, dial 82", "Connect the lead. Set the fader to 24 and the dial to 82."],
  Cycle: ["dial 75, plug in, fader 17, plug out, dial 35, plug in", "Set the dial to 75, connect the cable and move the fader to 17. Disconnect, retune to 35, then reconnect."],
  Recover: ["fader 80, dial 28, plug in", "Set the fader to 80, dial to 28, then plug in."]
};
async function request(url, body) {
  const response = await fetch(url,body?{method:"POST",headers:{"Content-Type":"application/json","X-Taku":"dashboard"},body:JSON.stringify(body)}:{});
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail==="string"?data.detail:"Check the step list and seed.");
  return data;
}
function controls(running) {
  $("fields").disabled = running;
  $("run").disabled = !ready || running;
  $("stop").disabled = !running;
}
function draw(s) {
  $("status").textContent=s.status.replaceAll("_"," ");
  $("clock").textContent=s.seconds?s.seconds.toFixed(1)+" S SIMULATED":"MUJOCO 4";
  $("phase").textContent=s.phase || "";
  $("count").textContent=s.count+" / "+s.plan.length+" verified";
  $("attempt").textContent=s.attempt ? "ATTEMPT "+s.attempt : "";
  const progress=document.querySelector("progress");
  progress.max=s.plan.length || 1;
  progress.value=s.count;
  if(s.path) $("calls").replaceChildren(...s.path.map((step,i)=>{
    const el=document.createElement("span");
    el.className=i<s.index || s.status==="Complete"?"passed":i===s.index?"now":"";
    el.textContent=step.replaceAll("_"," ");
    return el;
  }));
  else $("calls").textContent=s.busy?"Reading the scene…":"Run a sequence to inspect the low-level actions.";
  $("ledger").replaceChildren(...s.plan.map((name,i)=>{
    const el=document.createElement("p");
    const result=s.result?.steps[i];
    const seen=s.reading?.[i];
    const value=result?.actual!=null?" · measured "+result.actual.toFixed(1):
      result?.depth_mm!=null?" · depth "+result.depth_mm.toFixed(1)+" mm":
      seen!=null?" · seen "+seen.toFixed(1):"";
    el.textContent=(result ? (result.passed?"✓ ":"× "):String(i+1).padStart(2,"0")+"   ")+name+value;
    return el;
  }));
  $("details").textContent=s.result?"Physical audit  /  "+s.result.steps.reduce((n,x)=>n+Math.max(0,x.attempts.length-1),0)+" corrective attempts":s.busy?"Yellow crank  /  green fader  /  red cable":"";
}
async function tick(){
  try {
    const s=await request("/state");
    if (busy || s.busy) {
      const t=Date.now();
      if (!s.busy || $("scene").complete) $("scene").src="/view?t="+t;
      if (!s.busy || $("eye").complete) $("eye").src="/view?eye=true&t="+t;
    }
    busy=s.busy;
    controls(busy);
    draw(s);
  } catch {
    $("status").textContent="Reconnecting";
    controls(true);
  }
  setTimeout(tick,busy?70:450);
}
for(const btn of document.querySelectorAll(".presets button")){
  btn.onclick=()=>{
    const [steps,prompt]=examples[btn.textContent];
    $("sequence").value=steps;
    $("stress").value=String(btn.textContent==="Recover");
    if(!$("language").hidden) $("prompt").value=prompt;
  };
}
$("form").onsubmit=async event=>{
  event.preventDefault();
  controls(true);
  $("error").textContent="";
  try{
    await request("/start",{seed:Number($("seed").value),profile:$("profile").value,sequence:$("sequence").value,
      speed:Number($("speed").value),prompt:$("prompt").value,stress:$("stress").value==="true"});
    busy=true;
  }catch(e){
    $("error").textContent=e.message;
    controls(false);
  }
};
$("stop").onclick=()=>request("/stop",{}).catch(e=>$("error").textContent=e.message);
request("/config").then(config=>{
  config.profiles.forEach(p=>$("profile").add(new Option(p,p)));
  for(const [k,v] of Object.entries(config.defaults)) $(k).value=String(v);
  $("language").hidden=!config.model;
  $("mode").textContent=config.model || "Local control";
  ready=true;
  tick();
}).catch(()=>$("error").textContent="Cannot load instrument settings.");
