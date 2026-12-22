// The overview: each model's relative skill against the reference
// (D.reference, 1), grouped by dataset and level (D.groups), on a log
// axis. The data come from the server (flowlib.dashboard.overview).
// overviewBars: the models shown, in the shared selector's choice (`on`):
// each run on at the checkpoints the nowcasts' picker has chosen
// (`chosen`: run key to simulations), else its latest scored one; each
// run's variant on, at its run's checkpoints or by a checkpoint's own
// entry; then each reference on that has values. Each model's `values` by
// group are [value, forecasts] or null where it has no score.
function overviewBars(D,on,chosen){var out=[],V=D.values||{};
 function has(id){return Object.keys(V).some(function(g){return V[g][id]})}
 function vals(id){var o={};D.groups.forEach(function(g){var x=(V[g.key]||{})[id];o[g.key]=x?x:null});return o}
 function latest(k){var all=[];Object.keys(V).forEach(function(g){Object.keys(V[g]).forEach(function(id){var p=id.split("#");
  if(p.length==2&&p[0]==k)all.push(+p[1])})});return all.length?[Math.max.apply(null,all)]:[]}
 function picked(run,k){var ns=(chosen&&chosen[run])||[];return ns.length?ns.slice():latest(k)}
 function bars(m,ns){ns=ns.filter(function(n,i){return ns.indexOf(n)==i}).sort(function(a,b){return a-b});
  ns.forEach(function(n,i){var id=m.key+"#"+n;out.push({id:id,label:m.label+" n"+n,color:m.color,
   op:Math.max(0.4,1-0.25*(ns.length-1-i)),values:vals(id)})})}
 D.runs.forEach(function(r){if(on.indexOf(r.key)>=0)bars(r,picked(r.key,r.key))});
 (D.variants||[]).forEach(function(v){var ns=on.indexOf(v.key)>=0?picked(v.of,v.key):[];
  Object.keys(v.checkpoints).forEach(function(c){if(on.indexOf(c)>=0)ns.push(v.checkpoints[c])});bars(v,ns)});
 on.forEach(function(k){var s=(D.series||{})[k];if(!s||!has(k))return;
  out.push({id:k,label:s.label,color:s.color,op:1,values:vals(k)})});
 return {models:out,groups:D.groups}}
// logTicks: round values from lo to hi for a log axis, 1 among them: the
// finest steps whose labels keep apart.
function logTicks(lo,hi){var span=Math.log(hi/lo),got=[1];
 function within(v){return v>=lo-1e-9&&v<=hi+1e-9}
 function apart(t){return t.length>1&&t.every(function(v,i){return !i||Math.log(v/t[i-1])>=0.045*span})}
 function even(step){var t=[];if((hi-lo)/step>60)return t;
  for(var i=Math.max(1,Math.ceil(lo/step-1e-9));i*step<=hi+1e-9;i++)t.push(+(i*step).toPrecision(6));return t}
 function decades(m){var t=[];for(var e=-6;e<=6;e++)m.forEach(function(f){var v=+(f*Math.pow(10,e)).toPrecision(3);if(within(v))t.push(v)});return t}
 [even(0.01),even(0.02),even(0.05),even(0.1),decades([1,1.25,1.5,1.75,2,2.5,3,3.5,4,5,6,7,8,9]),decades([1,1.25,1.5,2,2.5,3,4,5,6,8]),decades([1,1.5,2,3,5,7]),decades([1,2,5]),decades([1])]
  .some(function(t){if(!apart(t))return false;got=t;return true});
 return got}
if(typeof module!=="undefined")module.exports={overviewBars:overviewBars,logTicks:logTicks};
if(typeof document!=="undefined")(function(){
var $=function(i){return document.getElementById(i)},D=null;
function load(){var s=$("ovdata");D=s?JSON.parse(s.textContent):null}
function esc(t){return String(t).replace(/[&<>"]/g,function(c){return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]})}
function fmt(v){return String(+(+v).toPrecision(3))}
function draw(){var el=$("ovplot");if(!el||!D)return;
 var on=window.ftSel?ftSel.get():D.runs.map(function(r){return r.key});
 var B=overviewBars(D,on,window.ftChosenN||{}),M=B.models,G=B.groups;
 var vs=[1];M.forEach(function(m){G.forEach(function(g){var x=m.values[g.key];if(x)vs.push(x[0])})});
 var lo=Math.min.apply(null,vs)/1.08,hi=Math.max.apply(null,vs)*1.08;
 var W=Math.max(360,el.clientWidth-4),H=300,L=46,R=8,T=8,Bm=34;
 var sy=function(v){return T+(Math.log(hi)-Math.log(v))/(Math.log(hi)-Math.log(lo))*(H-T-Bm)};
 var gw=(W-L-R)/Math.max(1,G.length),bw=Math.max(3,Math.min(22,(gw-12)/Math.max(1,M.length)));
 var s='<svg viewBox="0 0 '+W+' '+H+'" width="100%" role="img" aria-label="relative skill by group and model">';
 logTicks(lo,hi).forEach(function(v){s+='<line x1="'+L+'" x2="'+(W-R)+'" y1="'+sy(v)+'" y2="'+sy(v)+'" class=grid /><text x="'+(L-4)+'" y="'+(sy(v)+3)+'" text-anchor=end class=ax>'+fmt(v)+'</text>'});
 s+='<text transform="translate(11,'+((T+H-Bm)/2)+') rotate(-90)" text-anchor=middle class=ax>relative skill (log scale)</text>';
 var y1=sy(1);
 G.forEach(function(g,gi){var x0=L+gi*gw,xs=x0+(gw-bw*M.length)/2,w=g.label.split(" ");
  if(gi)s+='<line x1="'+x0+'" x2="'+x0+'" y1="'+T+'" y2="'+(H-Bm)+'" stroke="var(--line)" />';
  s+='<text x="'+(x0+gw/2)+'" y="'+(H-Bm+14)+'" text-anchor=middle class=ax>'+esc(w[0])+'</text><text x="'+(x0+gw/2)+'" y="'+(H-Bm+27)+'" text-anchor=middle class=ax>'+esc(w.slice(1).join(" "))+'</text>';
  if(g.missing){s+='<text x="'+(x0+gw/2)+'" y="'+(y1-8)+'" text-anchor=middle class=ax font-style=italic>no scores<title>'+esc(g.label+": "+g.missing)+'</title></text>';return}
  M.forEach(function(m,mi){var x=m.values[g.key],bx=xs+mi*bw;
   if(!x){s+='<text x="'+(bx+bw/2)+'" y="'+(y1-3)+'" text-anchor=middle class=ax>×<title>'+esc(m.label+", "+g.label+": no score")+'</title></text>';return}
   var y=sy(x[0]),top=Math.min(y,y1),h=Math.max(1,Math.abs(y-y1));
   s+='<rect x="'+bx+'" y="'+top+'" width="'+Math.max(1,bw-1)+'" height="'+h+'" fill="'+m.color+'" fill-opacity="'+m.op+'"><title>'+esc(m.label+", "+g.label+": "+fmt(x[0])+" ("+g.score+"; "+x[1]+" forecasts)")+'</title></rect>'})});
 s+='<line x1="'+L+'" x2="'+(W-R)+'" y1="'+y1+'" y2="'+y1+'" stroke="var(--fg)" stroke-width=1.2 stroke-dasharray="5 3" />';
 el.innerHTML=s+'</svg>';
 var ref=(D.series||{})[D.reference];
 $("ovleg").innerHTML=M.map(function(m){return '<span><i style="background:'+m.color+';opacity:'+m.op+'"></i>'+esc(m.label)+'</span>'}).join("")
  +'<span class=mut>dashed line: '+esc(ref?ref.label:"reference")+' (1); × no score; hover a bar for its value and forecasts</span>'}
load();draw();
window.addEventListener("ftsel",draw);
window.addEventListener("ftchosen",draw);
window.addEventListener("ftdata",function(e){if(e.detail!=="overview")return;load();draw()});
var rsz=null;window.addEventListener("resize",function(){clearTimeout(rsz);rsz=setTimeout(draw,150)});
var sec=$("overview");if(sec)sec.addEventListener("toggle",function(){if(sec.open)draw()});
})();
