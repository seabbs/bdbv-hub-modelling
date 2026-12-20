// A fold marked data-keep=NAME keeps its open or closed state in
// localStorage, across reloads and live.js's in-place updates.
(function(){
 var pre="ftKeep:";
 function restore(){[].forEach.call(document.querySelectorAll("details[data-keep]"),function(d){
  var v=null;try{v=localStorage.getItem(pre+d.dataset.keep)}catch(e){}
  if(v!==null)d.open=v==="1"})}
 document.addEventListener("toggle",function(e){var d=e.target;
  if(!d.dataset||!d.dataset.keep)return;
  try{localStorage.setItem(pre+d.dataset.keep,d.open?"1":"0")}catch(err){}},true);
 window.addEventListener("ftpart",restore);
 restore();
})();
