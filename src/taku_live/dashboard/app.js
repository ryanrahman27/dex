'use strict';
const $ = id => document.getElementById(id);
const names = { blue: 'Blue', red: 'Red', green: 'Green', left: 'Left bin · Teal', right: 'Right bin · Amber' };
const locations = { table:'On table', gripper:'In gripper', moving:'Moving', left:'Left bin', right:'Right bin', outside:'Off target' };
const choices = { pick:['blue','green','red'], place:['left','right'] };
const title = s => s ? s[0].toUpperCase() + s.slice(1).toLowerCase().replaceAll('_',' ') : '';
const pad = x => String(x).padStart(2,'0');
const clock = seconds => pad(Math.floor(seconds/60)) + ':' + pad(Math.floor(seconds%60)) + '.' + Math.floor(seconds*10%10);
let state, skill='pick', target='blue', camera='overview', pending=false, connected=false, lastEvent=0;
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
  const locked=pending||busy||!connected;
  document.querySelectorAll('[data-skill]').forEach(b=>{
    b.disabled=locked;
    b.setAttribute('aria-pressed',skill===b.dataset.skill);
  });
  document.querySelectorAll('[data-target]').forEach(b=>{
    b.disabled=locked||!state?.available[skill].includes(b.dataset.target);
    b.setAttribute('aria-pressed',target===b.dataset.target);
  });
  $('execute').disabled=locked||!state?.available[skill].includes(target);
  $('cancel').disabled=!busy||pending||!connected;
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
  const newest=data.events.at(-1), a=data.active;
  if (!a && (!prior || prior.active || prior.revision!==data.revision)) {
    choose(data.held?'place':'pick');
  }
  $('clock').textContent=clock(data.sim_time);
  $('engine').textContent='MuJoCo '+data.engine;
  $('context').textContent='Right arm · Sim-state assisted';
  $('seed').textContent='SEED '+data.seed;
  $('backend').textContent=data.backend==='cem'?'LEARNED · CEM':'CLASSICAL';
  $('grasp').textContent=names[data.held]||'Empty';
  const status=a?'RUNNING':newest.status;
  $('status').textContent=title(status);
  $('status').className=status;
  const current=a||newest;
  $('step').textContent=[title(current.skill),names[current.target],title(a?.phase||newest.reason),
    current.execution_id?.slice(0,8)].filter(Boolean).join(' · ')||'Ready for a skill';
  for (const [key,value] of Object.entries(data.locations)) $('loc-'+key).textContent=locations[value];
  if (lastEvent!==newest.wall_ns) {
    lastEvent=newest.wall_ns;
    $('events').replaceChildren(...data.events.slice(-7).reverse().map(e=>{
      const row=element('div',null,'event');
      row.append(element('time',clock(e.sim_time)),element('b',title(e.status),e.status),
        element('span',[title(e.skill),names[e.target||e.object],title(e.reason)].filter(Boolean).join(' · ')||'Workcell initialized'),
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
  $('feed').removeAttribute('src');
  lastFrame=0;
});
$('execute').onclick=()=>post('/skills',{skill,target,request_id:crypto.randomUUID(),
  expected_scene_revision:state.revision});
$('cancel').onclick=()=>state?.active && post('/cancel/'+state.active.execution_id);
targets();
controls();
poll();
video();
