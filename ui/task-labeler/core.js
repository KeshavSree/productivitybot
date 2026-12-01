(function(root){
  'use strict';
  const LEVELS=['Fully Autonomous','Draft for Review','Gather Context','Fully Manual'];
  function validate(dataset, value){
    if(!value || value.version!==1 || value.dataset_id!==dataset.dataset_id || !value.answers || typeof value.answers!=='object' || Array.isArray(value.answers)) throw Error('This file belongs to a different task snapshot or format.');
    const ids=new Set(dataset.tasks.map(t=>t.id));
    for(const [id,a] of Object.entries(value.answers)){
      if(!ids.has(id)||!a||!['labeled','skipped','draft'].includes(a.status)||
        (a.status==='labeled'&&!LEVELS.includes(a.label))||
        (a.status!=='labeled'&&a.label!==null)||typeof a.note!=='string'||a.note.length>10000||
        typeof a.private!=='boolean'||typeof a.updated_at!=='string'||!Number.isFinite(Date.parse(a.updated_at))) throw Error('Invalid label file. No answers were changed.');
    }
    return JSON.parse(JSON.stringify(value.answers));
  }
  function stats(tasks, answers){
    return {total:tasks.length,labeled:tasks.filter(t=>answers[t.id]?.status==='labeled').length,
      skipped:tasks.filter(t=>answers[t.id]?.status==='skipped').length};
  }
  function nextPending(tasks, answers, current){
    for(let n=1;n<=tasks.length;n++){
      const i=(current+n)%tasks.length;
      if(!['labeled','skipped'].includes(answers[tasks[i].id]?.status)) return i;
    }
    return -1;
  }
  function output(dataset,answers){
    return {version:1,dataset_id:dataset.dataset_id,source:dataset.source,snapshot_at:dataset.captured_at,
      exported_at:new Date().toISOString(),labeler:'human',purpose:'evaluation_only_not_execution_authorization',
      answers, tasks:dataset.tasks.map(t=>({...t,exclude_from_provider:!!(t.private||answers[t.id]?.private)}))};
  }
  const api={LEVELS,validate,stats,nextPending,output};
  if(typeof module!=='undefined'&&module.exports) module.exports=api;
  else root.LabelCore=api;
})(typeof globalThis!=='undefined'?globalThis:this);
