// A tab per run training, and one of them all (page.run_tabs), in the
// top bar when several train at once. A run's tab shows its status block
// alone (page.run_status) and selects it alone, with the references on,
// so the bias and LoRA panels detail it; "all" shows every block and
// selects every run, overlaid as the panels draw them.
// tabSelection: the runs and references a tab selects.
function tabSelection(tab,runs,refs){return (tab==="all"?runs.slice():[tab]).concat(refs)}
// tabShows: whether a tab shows run's status block.
function tabShows(tab,run){return tab==="all"||tab===run}
if(typeof module!=="undefined")module.exports={tabSelection:tabSelection,tabShows:tabShows};
else (function(){
 var tab=null;try{tab=sessionStorage.getItem("fttab")}catch(e){}
 function tabs(){return [].slice.call(document.querySelectorAll("[data-tab]"))}
 // Show the tab's blocks; a tab no longer there (its run stopped) is all.
 function show(){var ks=tabs().map(function(b){return b.dataset.tab});
  if(!ks.length)return;if(ks.indexOf(tab)<0)tab="all";
  tabs().forEach(function(b){b.classList.toggle("on",b.dataset.tab===tab)});
  [].forEach.call(document.querySelectorAll(".runtab[data-run]"),function(d){d.hidden=!tabShows(tab,d.dataset.run)})}
 function pick(t){tab=t;try{sessionStorage.setItem("fttab",t)}catch(e){}show();
  if(!window.ftSel)return;
  var D=JSON.parse(document.getElementById("seldata").textContent);
  var refs=window.ftSel.refsOn().map(function(r){return r.key});
  window.ftSel.set(tabSelection(t,D.runs.map(function(r){return r.key}),refs))}
 document.addEventListener("click",function(e){var b=e.target.closest("[data-tab]");if(b)pick(b.dataset.tab)});
 // live.js replaces the bar and the status section whole on an update.
 window.addEventListener("ftpart",show);
 show();
})();
