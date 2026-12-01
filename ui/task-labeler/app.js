'use strict';
const dataset=JSON.parse(document.getElementById('dataset').textContent);
const $=id=>document.getElementById(id),serverKey='/*SERVER_KEY*/';
const factors=[
 {key:'capability',title:'Capability',definition:'Can the bot complete the task at all, regardless of quality?',options:['Capable of end to end flow','capable, but blocked by auth','can gather context only','cannot help']},
 {key:'context',title:'Context',definition:'Does the bot have enough context to do a good job?',options:['current sufficient','sufficient by asking human for more clarification','incomplete context']},
 {key:'risk',title:'Risk',definition:'How risky is this task?',options:['Low','Medium','High','Private']}
];
let answers={},cursor=0,active=0,blocked=true,busy=false,revision=0;
const complete=a=>a?.override==="Homework"||factors.every(f=>f.options.includes(a?.[f.key]));
async function api(body){
 const response=await fetch('/api/labels',{method:body?'POST':'GET',headers:{'X-Labeler-Key':serverKey,'Content-Type':'application/json'},body:body?JSON.stringify(body):undefined,signal:AbortSignal.timeout(10000)});
 const data=await response.json();if(!response.ok)throw Error(data.error||'Save unavailable');return data;
}
async function load(){
 try{const value=await api();answers=value.answers;revision=value.revision;blocked=false;draw();}
 catch{$('progress').textContent='Saving unavailable — open the live labeling page in ChatGPT’s browser.';}
}
function draw(){
 cursor=dataset.tasks.findIndex(t=>!complete(answers[t.id]));
 const task=dataset.tasks[cursor],a=answers[task?.id]||{};
 active=Math.max(0,factors.findIndex(f=>!f.options.includes(a[f.key])));
 $('progress').textContent=`${dataset.tasks.filter(t=>complete(answers[t.id])).length} out of ${dataset.tasks.length} completed`;
 $('category').textContent=task?.category||'';$('title').textContent=task?(task.title||'(Untitled task)'):'All tasks labeled';
 $('factors').replaceChildren();
 if(!task&&!blocked)return;
 factors.forEach((f,fi)=>{
 const section=document.createElement('section');section.className='factor'+(task&&fi===active?' active':'');
 const heading=document.createElement('h2');heading.textContent=f.title;heading.title=f.definition;section.append(heading);
 const choices=document.createElement('div');choices.className='choices';
 f.options.forEach((option,i)=>{const button=document.createElement('button');button.disabled=blocked||busy||!task;
 button.setAttribute('aria-pressed',String(a[f.key]===option));button.setAttribute('aria-label',f.title+': '+option);
 const key=document.createElement('kbd');key.textContent=String(i+1);const label=document.createElement('span');label.textContent=option;
 button.append(key,label);button.onclick=()=>choose(fi,i);choices.append(button);});
 section.append(choices);$('factors').append(section);
 });
 const homework=document.createElement('button');
 homework.textContent='H  Homework';homework.disabled=blocked||busy||!task;
 homework.onclick=()=>saveChoice('override','Homework');$('factors').append(homework);
}
async function choose(fi,index){
 const f=factors[fi];if(f?.options[index])return saveChoice(f.key,f.options[index]);
}
async function saveChoice(factor,value){
 const task=dataset.tasks[cursor];if(blocked||busy||!task)return;
 busy=true;draw();
 const request={id:task.id,factor,value,revision,request_id:crypto.randomUUID()};
 try{
   const saved=await api(request);answers=saved.answers;revision=saved.revision;
 }catch{
   // Recover uncertain outcomes by reading the authoritative disk-backed state.
   try{const saved=await api();answers=saved.answers;revision=saved.revision;}
   catch{blocked=true;}
   alert('The save could not be confirmed. Progress has been checked against disk; if unavailable, reload this page after reconnection.');
 }finally{busy=false;draw();if(blocked)$('progress').textContent='Saving unavailable. Saved answers remain on disk.';}
}
document.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.metaKey||e.altKey||e.repeat||e.target.isContentEditable||['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName))return;
 if(e.key.toLowerCase()==='h'){e.preventDefault();saveChoice('override','Homework');return;}
 if(/^[1-4]$/.test(e.key)){e.preventDefault();choose(active,Number(e.key)-1);}
});
draw();
load();
