// An entry's button. A run's variant entry folds each checkpoint's own
// entry under it, collapsed unless its key is in `open`.
function selRefs(refs,on,open){
 function b(x){return '<button class="tog'+(on.indexOf(x.key)>=0?' on':'')+'" data-k="'+x.key+'" style="border-left:4px solid '+x.color+'">'+x.label+'</button>'}
 return refs.map(function(x){return b(x)+(x.fold&&x.fold.length?'<details class=selfold data-g="'+x.key+'"'+(open.indexOf(x.key)>=0?' open':'')+'><summary class=mut>all checkpoints</summary>'+x.fold.map(b).join("")+'</details>':'')}).join("")}
// presetKeys: the keys on once preset i is picked: its runs, with what
// was on that is no run.
function presetKeys(D,i,on){var rs=D.runs.map(function(r){return r.key});
 return D.presets[i].runs.concat(on.filter(function(k){return rs.indexOf(k)<0}))}
// selBar: the bar, the presets then one fold of every run and reference,
// whose line names the runs on. A preset is lit when its runs alone are.
function selBar(D,on,open){
 var runs=D.runs.filter(function(r){return on.indexOf(r.key)>=0}),n=on.length-runs.length;
 function lit(p){return p.runs.length===runs.length&&runs.every(function(r){return p.runs.indexOf(r.key)>=0})}
 return (D.presets||[]).map(function(p,i){return '<button class="tog'+(lit(p)?' on':'')+'" data-p="'+i+'">'+p.label+'</button>'}).join("")+
  '<details class=selfold data-g="*"'+(open.indexOf("*")>=0?' open':'')+'><summary><span class=mut>on:</span> '+runs.map(function(r){return r.label}).join("; ")+(n?' <span class=mut>and '+n+(n>1?' references':' reference')+'</span>':'')+'</summary>'+
  '<div class=selrow><span class=mut>runs</span>'+selRefs(D.runs,on,open)+'</div>'+
  '<div class=selrow><span class=mut title="used by the nowcast charts; the loss and attention-bias panels show runs only">references</span>'+selRefs(D.refs,on,open)+'</div></details>'}
// Every key the selector can turn on: runs, references and folded checkpoints.
function selKeys(D){var o=D.runs.concat(D.refs).map(function(x){return x.key});
 D.refs.forEach(function(r){(r.fold||[]).forEach(function(f){o.push(f.key)})});return o}
// Whether a nowcast reference series is drawn: its own key is on, or its
// run's variant entry (`group`) is on and its checkpoint (`ck`) is one the
// run's checkpoint picker has chosen (`chosen`: run key to checkpoint ids).
function refShown(m,on,chosen){if(on.indexOf(m.id)>=0)return true;
 return !!m.group&&on.indexOf(m.group)>=0&&(chosen[m.of]||[]).indexOf(m.ck)>=0}
if(typeof module!=="undefined")module.exports={selRefs:selRefs,selBar:selBar,presetKeys:presetKeys,selKeys:selKeys,refShown:refShown};
if(typeof window!=="undefined")(function(){var D=null,on=[],open=[];
 function render(){var el=document.getElementById("selbar");if(!el||!D)return;
  el.innerHTML='<b>Show runs:</b>'+ftInfo("runs")+selBar(D,on,open);
  el.onclick=function(e){var bt=e.target.closest("button");if(!bt)return;
   if(bt.dataset.p!==undefined)window.ftSel.set(presetKeys(D,+bt.dataset.p,on));else window.ftSel.toggle(bt.dataset.k)};
  // A fold opened stays open as the bar is drawn again.
  [].forEach.call(el.querySelectorAll("details[data-g]"),function(d){d.ontoggle=function(){var i=open.indexOf(d.dataset.g);
   if(d.open&&i<0)open.push(d.dataset.g);else if(!d.open&&i>=0)open.splice(i,1)}})}
 // The selection is saved with the keys it was made from, so a run or
 // reference configured since starts as its default says.
 function keys(){return selKeys(D)}
 function save(){try{sessionStorage.setItem("ftsel",JSON.stringify({on:on,known:keys()}))}catch(e){}}
 window.ftSel={
  init:function(d){D=d;var s=null;try{s=JSON.parse(sessionStorage.getItem("ftsel")||"null")}catch(e){}
   var all=keys(),saved=s&&Array.isArray(s.on)?s:{on:[],known:[]};
   on=saved.on.filter(function(k){return all.indexOf(k)>=0}).concat(d.defaults.filter(function(k){return saved.known.indexOf(k)<0&&saved.on.indexOf(k)<0}));
   if(!on.length)on=d.defaults.slice();render()},
  get:function(){return on.slice()},
  // set: select exactly these keys (page/tabs.js), at least one.
  set:function(ks){var all=keys(),got=ks.filter(function(k){return all.indexOf(k)>=0});if(!got.length)return;on=got;
   save();render();window.dispatchEvent(new Event("ftsel"))},
  // The references on: entries and folded checkpoints alike.
  refsOn:function(){var o=[];D.refs.forEach(function(r){if(on.indexOf(r.key)>=0)o.push(r);
   (r.fold||[]).forEach(function(f){if(on.indexOf(f.key)>=0)o.push(f)})});return o},
  toggle:function(k){var i=on.indexOf(k);if(i>=0){if(on.length>1)on.splice(i,1)}else on.push(k);
   save();render();window.dispatchEvent(new Event("ftsel"))}}})();
