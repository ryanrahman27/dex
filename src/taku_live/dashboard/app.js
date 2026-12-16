'use strict';
const $ = id => document.getElementById(id);
const names = { blue: 'Blue', red: 'Red', green: 'Green', left: 'Left bin · Teal', right: 'Right bin · Amber' };
const locations = { table:'On table', gripper:'In gripper', moving:'Moving', left:'Left bin', right:'Right bin', outside:'Off target' };
const choices = { pick:['blue','green','red'], place:['left','right'] };
const title = s => s ? s[0].toUpperCase() + s.slice(1).toLowerCase().replaceAll('_',' ') : '';
const pad = x => String(x).padStart(2,'0');
const clock = seconds => pad(Math.floor(seconds/60)) + ':' + pad(Math.floor(seconds%60)) + '.' + Math.floor(seconds*10%10);
let state, skill='pick', target='blue', camera='overview', pending=false, connected=false, lastEvent=0;
const inMission=c=>['observing','planning','executing'].includes(c?.status);
const eventMessage=e=>{
  if(e.status==='CONTROL') return 'Controller · '+(e.controller==='openai'?'OpenAI API':title(e.controller));
  if(e.status==='DECIDED') return [title(e.action),names[e.target],e.latency_ms+' ms'].filter(Boolean).join(' · ');
  return [title(e.skill),names[e.target||e.object],title(e.reason)].filter(Boolean).join(' · ')||
    (e.controller==='openai'?'OpenAI mission':'Workcell initialized');
};
function paintController(c) {
  const api=c.mode==='openai', active=inMission(c);
  $('controller').value=c.mode;
  $('controller').querySelector('[value="openai"]').disabled=!c.model;
  $('controller').title=c.model?'Switching stops the current task and holds the robot.':'Enable API missions with uv run taku serve --controller openai';
  $('controlTitle').textContent=api?'Mission control':'Skill control';
  $('mission').hidden=!api;
  $('desktopHint').hidden=c.mode!=='skydive';
  document.querySelectorAll('.commands fieldset,#manualActions').forEach(el=>el.hidden=api);
  if (!api) return;
  if ($('goal').dataset.generation!==String(c.generation)) {
    $('goal').value=c.goal;
    $('goal').dataset.generation=String(c.generation);
  }
  $('agentStatus').textContent=c.status==='reported'?'Reported done':title(c.status);
  $('agentStatus').className=['blocked','error'].includes(c.status)?'FAILED':active?'RUNNING':'READY';
  $('budget').textContent=c.calls+' / '+c.limit+' CALLS';
  $('start').textContent=active?'Replace goal':'Start mission';
  $('goalHint').textContent=c.status==='reported'?'The model reports completion. Check the camera to confirm.':c.reason?title(c.reason):active?
    'To change course, enter the full revised task. Replacing it cancels the current action.':
    'Left is teal. Right is amber. Each bin holds two blocks.';
  $('modelInfo').textContent=c.model+' · '+(c.vision?'Table image + history':'State only')+' · Billed API';
  const summary=Object.entries(c.goals||{}).filter(([,d])=>d!=='skip').map(([key,d])=>{
    const row=element('div',null,'goalRow');
    row.append(element('i',null,'swatch '+key),element('span',names[key]),
      element('span','→'),element('span',d==='gripper'?'Gripper':title(d)+' bin'));
    if(state.locations?.[key]===d) row.append(element('b','✓','READY'));
    return row;
  });
  $('goals').replaceChildren(...summary);
}
function element(tag, text, cls) {
  const el=document.createElement(tag);
  if (text) el.textContent=text;
  if (cls) el.className=cls;
  return el;
}
function targets() {
  $('targetLabel').textContent=skill==='pick' ? 'Target block' : 'Destination';
  $('targets').replaceChildren(...choices[skill].map(key=>{
    const button=element('button',null,'choice');
    button.dataset.target=key;
    button.append(element('i',null,'swatch '+key),element('span',names[key]));
    button.onclick=()=>{ target=key; controls(); };
    return button;
  }));
}
function controls() {
  const busy=!!state?.active;
  const c=state?.controller,api=c?.mode==='openai';
  const locked=pending||busy||!connected||api;
  $('controller').disabled=pending||!connected;
  $('start').disabled=pending||!connected||!api||!$('goal').value.trim();
  $('stop').disabled=pending||!connected||!inMission(c);
  document.querySelectorAll('[data-skill]').forEach(b=>{
    b.disabled=locked;
    b.setAttribute('aria-pressed',skill===b.dataset.skill);
  });
  document.querySelectorAll('[data-target]').forEach(b=>{
    b.disabled=locked||!state?.available[skill].includes(b.dataset.target);
    b.setAttribute('aria-pressed',target===b.dataset.target);
  });
  $('execute').disabled=locked||!state?.available[skill].includes(target);
  $('cancel').disabled=!busy||pending||!connected||api;
  $('connection').className=connected?'online':'offline';
  $('connection').textContent=connected?'Connected':'Disconnected';
}
function choose(next) {
  skill=next;
  target=state?.available[skill][0]||choices[skill][0];
  targets();
  controls();
}
function paint(data) {
  const prior=state;
  state=data;
  connected=true;
  const newest=data.events.at(-1), a=data.active, visual=data.mode==='rgb-proprioception';
  paintController(data.controller);
  if (!a && (!prior || prior.active || prior.revision!==data.revision)) {
    const last=data.events.findLast(e=>e.skill && e.status==='SUCCEEDED');
    choose((visual?last?.skill==='pick':data.held)?'place':'pick');
  }
  $('clock').textContent=clock(data.sim_time);
  $('engine').textContent='MuJoCo '+data.engine;
  $('context').textContent=visual?'Right arm · RGB + proprioception':'Right arm · Sim-state assisted';
  $('objects').hidden=visual;
  $('visualHint').hidden=!visual;
  const reactive=data.backend==='rgb-reactive',adaptive=reactive||data.backend==='rgb-adaptive',direct=adaptive||data.backend==='rgb-direct',servo=direct||data.backend==='rgb-servo';
  $('latencyLabel').textContent=direct?'Policy time':'Encoder time';
  $('servoMetrics').hidden=$('servoView').hidden=!servo;
  $('source').textContent=servo?'Simulation only · 128 × 128 RGB and joint encoders · One command per 40 ms of simulation.':visual?'Simulation only · Skills use a calibrated overhead image and joint encoders.':'Simulation only · Object locations and contact states come from MuJoCo.';
  $('seed').textContent='SEED '+data.seed;
  if(adaptive) $('source').textContent='Simulation only · Picks use table and wrist RGB. Places use table RGB. One command every 40 ms.';
  if(data.moving_trays) $('source').textContent='Simulation only · Each tray slides 54 mm during its first placement. The arm tracks it from RGB every 40 ms.';
  $('backend').textContent=({'rgb-reactive':'REACTIVE','rgb-adaptive':'DUAL RGB','rgb-direct':'RGB → JOINTS','rgb-servo':'RGB · CNN','rgb-mlp':'RGB · MLP','rgb-prior':'RGB · PRIOR',cem:'LEARNED · CEM'})[data.backend]||'CLASSICAL';
  $('graspLabel').textContent=visual?'Skill camera':'Gripper';
  $('grasp').textContent=servo?'Policy RGB':visual?'Overhead':names[data.held]||'Empty';
  const skillEvent=data.events.findLast(e=>e.skill || e.status==='READY')||{status:'READY'};
  const status=a?'RUNNING':skillEvent.status;
  $('status').textContent=title(status);
  $('status').className=status;
  const current=a||skillEvent;
  if (servo) {
    $('tracking').textContent=reactive&&a||adaptive&&a?.skill==='pick'?title(a.tracking):direct&&a?'Direct control':title(a?.tracking||'ready');
    $('reads').textContent=String(current.frames||0);
    $('latency').textContent=current.inference_ms?current.inference_ms.toFixed(1)+' ms':'–';
  }
  $('step').textContent=[title(current.skill),names[current.target],title(a?.phase||skillEvent.reason),
    current.execution_id?.slice(0,8)].filter(Boolean).join(' · ')||'Ready for a skill';
  for (const [key,value] of Object.entries(data.locations||{})) $('loc-'+key).textContent=locations[value];
  const eventKey=[newest.wall_ns,newest.status,newest.revision].join('/');
  if (lastEvent!==eventKey) {
    lastEvent=eventKey;
    $('events').replaceChildren(...data.events.slice(-7).reverse().map(e=>{
      const row=element('div',null,'event');
      row.append(element('time',clock(e.sim_time)),element('b',title(e.status),e.status),
        element('span',eventMessage(e)),
        element('code',e.execution_id?.slice(0,8)));
      return row;
    }));
  }
  $('developer').hidden=!data.developer;
  controls();
}
async function post(path,body) {
  if (pending) return;
  pending=true;
  controls();
  $('notice').textContent='';
  try {
    const res=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-Taku':'dashboard'},
      body:JSON.stringify(body||{}),signal:AbortSignal.timeout(3000)});
    const result=await res.json();
    if(!res.ok) throw Error(typeof result.detail==='string'?title(result.detail):'Invalid request');
    await refresh();
  } catch(err) {
    $('notice').textContent=err.message+' · Check the timeline before retrying.';
  } finally { pending=false;controls(); }
}
let sequence=0;
async function refresh() {
  const id=++sequence;
  try {
    const res=await fetch('/state',{signal:AbortSignal.timeout(1800)});
    if (!res.ok) throw Error();
    const data=await res.json();
    if(id===sequence) paint(data);
  } catch {
    if (id===sequence) { connected=false;controls(); }
  }
}
async function poll() { await refresh();setTimeout(poll,125); }
let frameURL, lastFrame=0;
async function video() {
  const view=camera;
  try {
    const res=await fetch('/camera/'+view,{signal:AbortSignal.timeout(1800)});
    if(res.status===200 && view===camera) {
      const stamp=Number(res.headers.get('X-Sim-Time'));
      const img=await res.blob();
      if(camera===view && (!state || stamp>state.sim_time-1)) {
        const old=frameURL;
        frameURL=URL.createObjectURL(img);
        $('feed').src=frameURL;
        $('feed').style.visibility='visible';
        if(old) URL.revokeObjectURL(old);
        lastFrame=Date.now();
      }
    }
  } catch { /* the age check below marks a stalled stream */ }
  const live=Date.now()-lastFrame<1800;
  $('videoStatus').className=live?'tag live':'tag';
  $('videoStatus').textContent=live?'LIVE':'WAITING';
  $('videoError').hidden=live||!lastFrame;
  setTimeout(video,55);
}
for(const key of choices.pick) {
  const item=element('div',null,'item'), name=element('b');
  name.append(element('i',null,'swatch '+key),document.createTextNode(names[key]));
  const location=element('span','–');
  location.id='loc-'+key;
  item.append(name,location);
  $('objects').append(item);
  const impulse=element('button','Nudge '+names[key]);
  impulse.onclick=()=>post('/perturb/'+key);
  $('perturb').append(impulse);
}
document.querySelectorAll('[data-skill]').forEach(b=>b.onclick=()=>choose(b.dataset.skill));
const cameras=[...document.querySelectorAll('[data-cam]')];
cameras.forEach((b,i)=>b.onclick=()=>{
  camera=b.dataset.cam;
  cameras.forEach(other=>other.setAttribute('aria-pressed',other===b));
  $('cameraId').textContent='CAM '+pad(i+1);
  $('feed').style.visibility='hidden';
  $('feed').removeAttribute('src');
  lastFrame=0;
});
$('execute').onclick=()=>post('/skills',{skill,target,request_id:crypto.randomUUID(),
  expected_scene_revision:state.revision});
$('cancel').onclick=()=>state?.active && post('/cancel/'+state.active.execution_id);
$('controller').onchange=event=>post('/controller',{mode:event.target.value,generation:state.controller.generation});
$('goal').oninput=controls;
$('mission').onsubmit=event=>{
  event.preventDefault();
  post('/mission',{generation:state.controller.generation,goal:$('goal').value.trim()});
};
$('stop').onclick=()=>post('/mission/stop',{generation:state.controller.generation});
targets();
controls();
poll();
video();
