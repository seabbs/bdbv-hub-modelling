// The page's modes, kept for the session: the loss scale (m-), the loss
// x range (r-) and the score scale (s-: absolute, or relative to each
// run's own zero-shot), as body classes and window.ftMode, ftRng and
// ftScale. One handler on the page, so a mode bar a live update
// replaces (live.js) still switches.
(function(){var m="start",r="full",s="abs";
 try{m=sessionStorage.getItem("ftmode")||m;r=sessionStorage.getItem("ftrange")||r;s=sessionStorage.getItem("ftscale")||s}catch(e){}
 function mark(){[].forEach.call(document.querySelectorAll(".modebar button"),function(b){
   b.classList.toggle("on",b.dataset.mode==m||b.dataset.rng==r||b.dataset.scale==s)})}
 function paint(){var c=document.body.className.replace(/\b[mrs]-\w+/g,"").trim();
  document.body.className=c+" m-"+m+" r-"+r+" s-"+s;mark();
  try{sessionStorage.setItem("ftmode",m);sessionStorage.setItem("ftrange",r);sessionStorage.setItem("ftscale",s)}catch(e){}
  window.ftMode=m;window.ftRng=r;window.ftScale=s;window.dispatchEvent(new Event("ftmode"))}
 document.addEventListener("click",function(e){var b=e.target.closest(".modebar button");if(!b)return;
  if(b.dataset.mode)m=b.dataset.mode;if(b.dataset.rng)r=b.dataset.rng;if(b.dataset.scale)s=b.dataset.scale;paint()});
 window.addEventListener("ftpart",mark);
 paint()})();
