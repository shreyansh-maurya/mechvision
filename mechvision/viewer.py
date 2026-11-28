"""Three.js exploded-view viewer. Central object stays intact; copies float around it."""
import json
from .schema import to_dict

def build_viewer_html(model, exploded, height=720):
    data = to_dict(model); data["exploded"] = exploded
    return HTML.replace("__DATA__", json.dumps(data).replace("</", "<\\/")).replace("__H__", str(height))

HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;background:#050b14;color:#bfefff;font:12px 'Segoe UI',sans-serif;overflow:hidden}
#w{position:relative;height:__H__px;display:flex}#cv{flex:1;position:relative;min-width:0}canvas{display:block}
#side,#info{width:230px;background:#08121fee;border-left:1px solid #0ff3;padding:8px;overflow:auto}
#side{border-left:0;border-right:1px solid #0ff3}h4{margin:6px 0;color:#00e5ff;letter-spacing:1px;font-size:11px}
button{background:#06324a;color:#bff;border:1px solid #0ff5;border-radius:3px;padding:4px 6px;margin:2px;cursor:pointer;font-size:11px}
button:hover,button.on{background:#0a6b94}.it{padding:4px;border-bottom:1px solid #0ff1;cursor:pointer}.it:hover,.it.sel{background:#0a3a55}
.lb{position:absolute;pointer-events:none;color:#7ff;font-size:10px;text-shadow:0 0 4px #00e5ff;white-space:nowrap;transform:translate(-50%,-130%)}
.tag{font-size:9px;padding:1px 4px;border-radius:2px;margin-left:4px}.observed{background:#0a5}.inferred{background:#a60}.uncertain{background:#a22}
.k{color:#6ab}.warn{color:#fb4;font-size:10px;margin:4px 0}input[type=range]{width:100%}</style></head><body>
<div id="w"><div id="side"><h4>CONTROLS</h4><div id="btns"></div><h4>JOINTS</h4><div id="jts"></div><h4>COMPONENTS</h4><div id="list"></div></div>
<div id="cv"></div><div id="info"><h4>COMPONENT INFORMATION</h4><div id="ci">Select a component.</div><h4>JOINT INFORMATION</h4><div id="ji">-</div></div></div>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
const D=__DATA__,C=D.components,J=D.joints,EX=D.exploded,V=(a)=>new THREE.Vector3(a[0],a[2],-a[1]); // z-up data -> y-up three
const $=id=>document.getElementById(id),esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const host=$('cv'),W=()=>host.clientWidth,H=()=>host.clientHeight;
const scene=new THREE.Scene();scene.background=new THREE.Color(0x050b14);scene.fog=new THREE.Fog(0x050b14,6,18);
const cam=new THREE.PerspectiveCamera(50,1,.01,100),ren=new THREE.WebGLRenderer({antialias:true});host.appendChild(ren.domElement);
const ctl=new THREE.OrbitControls(cam,ren.domElement);ctl.enableDamping=true;
scene.add(new THREE.AmbientLight(0x6688aa,.8));const dl=new THREE.DirectionalLight(0xffffff,.9);dl.position.set(3,5,4);scene.add(dl);
const grid=new THREE.GridHelper(8,40,0x0a6b94,0x0a2a3a);grid.position.y=-1.2;scene.add(grid);
let R=0;C.forEach(c=>{R=Math.max(R,V(EX[c.id]).length())});R=Math.max(R,.5);
function resetCam(){cam.position.set(R*1.8,R*1.2,R*2.2);ctl.target.set(0,0,0);ctl.update()}
const colr={observed:0x2bd4ff,inferred:0xffa63a,uncertain:0xff5566};
const M={};// per component objects
C.forEach(c=>{const s=V([c.size[0],c.size[1],c.size[2]]);const g=new THREE.BoxGeometry(Math.abs(s.x),Math.abs(s.y),Math.abs(s.z));
 const cen=new THREE.Mesh(g,new THREE.MeshStandardMaterial({color:0x1d5f86,metalness:.5,roughness:.4,transparent:true,opacity:.85,emissive:0x000000}));
 cen.add(new THREE.LineSegments(new THREE.EdgesGeometry(g),new THREE.LineBasicMaterial({color:0x66e6ff})));
 const cp=new THREE.Mesh(g,new THREE.MeshBasicMaterial({color:colr[c.evidence]||0x2bd4ff,wireframe:true,transparent:true,opacity:.7}));
 cp.add(new THREE.Mesh(g,new THREE.MeshBasicMaterial({color:colr[c.evidence]||0x2bd4ff,transparent:true,opacity:.12})));
 const lg=new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),new THREE.Vector3()]);
 const ln=new THREE.Line(lg,new THREE.LineBasicMaterial({color:0x00e5ff,transparent:true,opacity:.6}));
 const lab=document.createElement('div');lab.className='lb';lab.textContent=c.name;host.appendChild(lab);
 cen.userData.id=cp.userData.id=c.id;scene.add(cen,cp,ln);
 M[c.id]={c,cen,cp,ln,lab,base:V(c.pos),ex:V(EX[c.id]),pos:V(c.pos),dpos:new THREE.Vector3()};cen.position.copy(M[c.id].base)});
const jc={};J.forEach(j=>jc[j.child]=j);const val={};J.forEach(j=>val[j.name]=j.initial||0);
const chain={};C.forEach(c=>{const a=[];let x=c.id;while(jc[x]){a.push(jc[x]);x=jc[x].parent}chain[c.id]=a});
function pose(){C.forEach(c=>{const m=M[c.id];let p=m.base.clone(),q=new THREE.Quaternion();
 chain[c.id].forEach(j=>{const ax=V(j.axis).normalize(),o=V(j.origin),v=val[j.name];
  if(j.type=='revolute'||j.type=='continuous'){const qq=new THREE.Quaternion().setFromAxisAngle(ax,v);p=o.clone().add(p.sub(o).applyQuaternion(qq));q.premultiply(qq)}
  else if(j.type=='prismatic')p.add(ax.clone().multiplyScalar(v))});
 m.pos.copy(p);m.cen.position.copy(p);m.cen.quaternion.copy(q);m.q=q})}
let t=1,tt=1,labels=true,sel=null,playing=false,clock=0;
function select(id){sel=id;document.querySelectorAll('.it').forEach(e=>e.classList.toggle('sel',e.dataset.id==id));
 Object.values(M).forEach(m=>{const on=m.c.id==id;m.cen.material.emissive.setHex(on?0x00aacc:0);m.cp.material.opacity=on?1:.7;m.ln.material.color.setHex(on?0xffffff:0x00e5ff)});
 const m=M[id];if(!m)return;const c=m.c,cs=c.connections.map(x=>M[x]?M[x].c.name:x).join(', ')||'-';
 $('ci').innerHTML=`<b style="color:#fff;font-size:14px">${esc(c.name)}</b><span class="tag ${c.evidence}">${esc(c.evidence)}</span><br><span class="k">Category</span> ${esc(c.category)}<br><span class="k">Confidence</span> ${Math.round(c.confidence*100)}%<br><br><span class="k">Purpose</span><br>${esc(c.purpose)}<br><br><span class="k">Working principle</span><br>${esc(c.principle)}<br><br><span class="k">Mechanism</span><br>${esc(c.mechanism)}<br><br><span class="k">Connected to</span> ${esc(cs)}<br><span class="k">Material</span> ${esc(c.material)}<br><span class="k">Movement</span> ${esc(c.movement)}<br><br><span class="k">Significance</span><br>${esc(c.significance)}`+(D.source=='offline'?'<div class="warn">Offline template: generic, not verified from your video.</div>':'<div class="warn">AI inference from video; hidden internals are not verified.</div>');
 const js=J.filter(j=>j.child==id||j.parent==id);$('ji').innerHTML=js.length?js.map(j=>`<b>${esc(j.name)}</b> (${esc(j.type)})<br>${esc(j.parent)} → ${esc(j.child)}<br>axis [${j.axis.join(', ')}]<br>limits ${j.limits?j.limits.map(x=>(+x).toFixed(2)).join(' … '):'none'}<br><br>`).join(''):'No joints on this component.'}
const L=$('list');C.forEach(c=>{const d=document.createElement('div');d.className='it';d.dataset.id=c.id;d.innerHTML=esc(c.name)+`<span class="tag ${c.evidence}">${c.evidence[0].toUpperCase()}</span>`;d.onclick=()=>select(c.id);L.appendChild(d)});
const jt=$('jts');J.filter(j=>j.type!='fixed').forEach(j=>{const lo=j.limits?j.limits[0]:0,hi=j.limits?j.limits[1]:6.283,d=document.createElement('div'),rv=j.type!='prismatic';
 d.innerHTML=`${esc(j.name)} <span id="v_${esc(j.name)}"></span><input type="range" min="${lo}" max="${hi}" step="0.01" value="${val[j.name]}">`;
 const inp=d.querySelector('input'),lb=d.querySelector('span'),f=()=>lb.textContent=rv?(val[j.name]*57.296).toFixed(0)+'°':val[j.name].toFixed(2)+' m';
 inp.oninput=()=>{val[j.name]=+inp.value;f();pose()};j.sync=()=>{inp.value=val[j.name];f()};f();jt.appendChild(d)});
if(!jt.children.length)jt.textContent='No movable joints.';
const B=[['Exploded',()=>{tt=tt?0:1}],['Labels',()=>{labels=!labels}],['Auto-rotate',()=>{ctl.autoRotate=!ctl.autoRotate}],['Reset camera',resetCam],
 ['Zoom +',()=>{cam.position.multiplyScalar(.85)}],['Zoom −',()=>{cam.position.multiplyScalar(1.18)}],['Show all',()=>{select(null);Object.values(M).forEach(m=>{m.cen.visible=m.cp.visible=true})}],
 ['▶ Play',()=>{playing=true}],['⏸ Pause',()=>{playing=false}],['↺ Reset sim',()=>{playing=false;J.forEach(j=>val[j.name]=j.initial||0);J.forEach(j=>j.sync&&j.sync());pose()}]];
B.forEach(([n,f])=>{const b=document.createElement('button');b.textContent=n;b.onclick=()=>{f();if(n=='Exploded'||n=='Labels'||n=='Auto-rotate')b.classList.toggle('on')};$('btns').appendChild(b)});
const rc=new THREE.Raycaster(),mv=new THREE.Vector2();ren.domElement.addEventListener('click',e=>{const r=ren.domElement.getBoundingClientRect();
 mv.set((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1);rc.setFromCamera(mv,cam);
 const h=rc.intersectObjects(Object.values(M).flatMap(m=>[m.cp,m.cen]),false)[0];if(h)select(h.object.userData.id)});
function size(){ren.setSize(W(),H());cam.aspect=W()/H();cam.updateProjectionMatrix()}addEventListener('resize',size);size();resetCam();pose();
const pv=new THREE.Vector3();
(function loop(){requestAnimationFrame(loop);t+=(tt-t)*.08;
 if(playing){clock+=.02;J.forEach(j=>{if(j.type=='fixed')return;if(j.limits){const k=.5-.5*Math.cos(clock);val[j.name]=j.limits[0]+(j.limits[1]-j.limits[0])*k}else val[j.name]=clock;j.sync&&j.sync()});pose()}
 Object.values(M).forEach(m=>{m.cp.position.copy(m.pos).add(m.ex.clone().sub(m.base).multiplyScalar(t));m.cp.quaternion.copy(m.q||m.cp.quaternion);
  const show=t>.03;m.cp.visible=show;m.ln.visible=show;
  const a=m.ln.geometry.attributes.position;a.setXYZ(0,m.pos.x,m.pos.y,m.pos.z);a.setXYZ(1,m.cp.position.x,m.cp.position.y,m.cp.position.z);a.needsUpdate=true;
  pv.copy(m.cp.position).project(cam);m.lab.style.display=(labels&&show&&pv.z<1)?'block':'none';m.lab.style.left=(pv.x*.5+.5)*W()+'px';m.lab.style.top=(-pv.y*.5+.5)*H()+'px'});
 ctl.update();ren.render(scene,cam)})();
</script></body></html>"""
