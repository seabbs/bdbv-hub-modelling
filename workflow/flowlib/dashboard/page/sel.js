// An entry's button. A run's variant entry folds each checkpoint's own
// entry under it, collapsed unless its key is in `open`.
function selRefs(refs,on,open){
 function b(x){return '<button class="tog'+(on.indexOf(x.key)>=0?' on':'')+'" data-k="'+x.key+'" style="border-left:4px solid '+x.color+'">'+x.label+'</button>'}
 return refs.map(function(x){return b(x)+(x.fold&&x.fold.length?'<details class=selfold data-g="'+x.key+'"'+(open.indexOf(x.key)>=0?' open':'')+'><summary class=mut>all checkpoints</summary>'+x.fold.map(b).join("")+'</details>':'')}).join("")}
// Every key the selector can turn on: runs, references and folded checkpoints.
function selKeys(D){var o=D.runs.concat(D.refs).map(function(x){return x.key});
 D.refs.forEach(function(r){(r.fold||[]).forEach(function(f){o.push(f.key)})});return o}
// Whether a nowcast reference series is drawn: its own key is on, or its
// run's variant entry (`group`) is on and its checkpoint (`ck`) is one the
// run's checkpoint picker has chosen (`chosen`: run key to checkpoint ids).
function refShown(m,on,chosen){if(on.indexOf(m.id)>=0)return true;
 return !!m.group&&on.indexOf(m.group)>=0&&(chosen[m.of]||[]).indexOf(m.ck)>=0}
if(typeof module!=="undefined")module.exports={selRefs:selRefs,selKeys:selKeys,refShown:refShown};
if(typeof window!=="undefined")(function(){var D=null,on=[],open=[];
 function render(){var el=document.getElementById("selbar");if(!el||!D)return;
  el.innerHTML='<b>Show runs:</b>'+ftInfo("runs")+selRefs(D.runs,on,open)+'<span class=sep></span><span class=mut title="used by the nowcast charts; the loss and attention-bias panels show runs only">references</span>'+selRefs(D.refs,on,open)+'<span class=mut style="margin-left:10px">applies to every chart</span>';
  el.onclick=function(e){var bt=e.target.closest("button");if(!bt)return;window.ftSel.toggle(bt.dataset.k)};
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
