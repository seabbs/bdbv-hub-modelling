// Update the page in place every 60 s, keeping every selection, zoom, open
// section and full-screen card. The server sends each part's hash and the
// html of the parts whose hash changed (/sections.json?have=key:hash,...).
// A part with data (<script type=application/json>) gets only its new data
// and an ftdata event, so its script redraws with its own state; a part
// without is replaced, except while one of its cards is full screen.
// "runs" (from site.py) is the selector's runs and references: it keeps what
// was selected, and comes last, so the panels have the new data.
(function(){
 var have={},first=true;
 function apply(key,html){
  if(key==="runs"){var d=JSON.parse(html);document.getElementById("seldata").textContent=html;window.ftSel.init(d);window.dispatchEvent(new Event("ftsel"));return true}
  if(key==="bar"){var b=document.getElementById("livebar");if(b)b.innerHTML=html;window.dispatchEvent(new Event("ftpart"));return true}
  var sec=document.getElementById(key);if(!sec)return true;
  var t=document.createElement("template");t.innerHTML=html;
  var data=t.content.querySelectorAll('script[type="application/json"]');
  if(data.length){
   [].forEach.call(data,function(s){var o=document.getElementById(s.id);if(o)o.textContent=s.textContent});
   // Each training run's learning-rate card, in place and as shown.
   [].forEach.call(t.content.querySelectorAll(".lrc"),function(lr){var old=document.getElementById(lr.id);
    if(old&&!old.classList.contains("fs")){lr.style.display=old.style.display;old.replaceWith(lr)}});
   window.dispatchEvent(new CustomEvent("ftdata",{detail:key}));return true}
  if(sec.querySelector(".fs"))return false;
  [].slice.call(sec.childNodes).forEach(function(n){if(n.nodeName!=="SUMMARY")sec.removeChild(n)});
  sec.appendChild(t.content);window.dispatchEvent(new Event("ftpart"));return true}
 function poll(){
  if(window.ftPlaying)return;
  var q=Object.keys(have).map(function(k){return k+":"+have[k]}).join(",");
  fetch("sections.json?have="+encodeURIComponent(q)).then(function(r){return r.json()}).then(function(j){
   // The first answer only records what the page was built with.
   Object.keys(j).forEach(function(k){var v=j[k];
    if(first||v.html===undefined){have[k]=v.hash;return}
    if(apply(k,v.html))have[k]=v.hash});
   first=false}).catch(function(){})}
 poll();setInterval(poll,60000);
})();
