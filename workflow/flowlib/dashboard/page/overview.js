// The overview: each model's skill relative to a baseline (1), grouped by
// dataset and level (D.groups), on a log axis; or its mean scores with
// their parts. The data come from the server (flowlib.dashboard.overview).
// overviewBars: the models shown, in the shared selector's choice (`on`):
// each run on at the checkpoints its buttons have chosen (`chosen`: run
// key to simulations), else its latest scored one; each
// run's variant on, at its run's checkpoints or by a checkpoint's own
// entry; then each reference on that has values. Each model's `values` by
// group are [value, forecasts] or null where it has no score.
// overviewChecks: a run's checkpoints (simulations, fewest first) scored in
// any group, by it or a variant of it: its buttons.
function overviewChecks(D,run){var V=D.values||{},keys=[run],all=[];
 (D.variants||[]).forEach(function(v){if(v.of==run)keys.push(v.key)});
 Object.keys(V).forEach(function(g){Object.keys(V[g]).forEach(function(id){var p=id.split("#"),n=+p[1];
  if(p.length==2&&keys.indexOf(p[0])>=0&&all.indexOf(n)<0)all.push(n)})});
 return all.sort(function(a,b){return a-b})}
// overviewChosen: a run's chosen checkpoints among those scored, else its
// `last` ones (1 unless given; "all" for every one).
function overviewChosen(D,run,chosen,last){var all=overviewChecks(D,run),ns=(chosen&&chosen[run])||[];
 ns=all.filter(function(n){return ns.indexOf(n)>=0});return ns.length?ns:last=="all"?all:all.slice(-(last||1))}
// overviewPart: the data over a part of the horizons: `nowcast`,
// `forecast`, or every one.
function overviewPart(D,part){var h=(D.horizons||{})[part];return h?Object.assign({},D,h):D}
// overviewView: the data with its values on the scale shown: `log`, or
// `abs`, the absolute scores; relative to series `base` (the random walk
// unless given), in the groups where it has a value.
function overviewView(D,scale,base){var V=(scale=="abs"?D.natural:D.values)||{},out={};
 base=base||D.reference;
 Object.keys(V).forEach(function(g){var b=base==D.reference?[1]:V[g][base];if(!b)return;out[g]={};
  Object.keys(V[g]).forEach(function(s){var x=V[g][s];out[g][s]=[x[0]/b[0],x[1]]})});
 return Object.assign({},D,{values:out,reference:base})}
// overviewScores: the data with the mean scores themselves on a scale as
// its values, [score, forecasts, parts], in the groups that have them.
function overviewScores(D,scale){var V=((D.scores||{})[scale=="abs"?"abs":"log"])||{},out={};
 Object.keys(V).forEach(function(g){out[g]={};Object.keys(V[g]).forEach(function(s){var x=V[g][s];out[g][s]=[x.value,x.n,x.parts]})});
 return Object.assign({},D,{values:out,groups:D.groups.filter(function(g){return out[g.key]})})}
// overviewOpacity: a reference's, paler for each further size of it.
function overviewOpacity(D,k){var b=k.split("@")[0],same=Object.keys(D.series||{}).filter(function(x){return x.split("@")[0]==b});
 return Math.max(0.35,1-0.3*Math.max(0,same.indexOf(k)))}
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
  out.push({id:k,label:s.label,color:s.color,op:overviewOpacity(D,k),values:vals(k)})});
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
// linTicks: about four round values from 0 to hi.
function linTicks(hi){if(!(hi>0))return [0];var st=Math.pow(10,Math.floor(Math.log10(hi/4)));
 st=[1,2,2.5,5,10].map(function(m){return m*st}).find(function(v){return v>=hi/5});var o=[];
 for(var i=0;i*st<=hi*1.0001;i++)o.push(+(i*st).toPrecision(6));return o}
// overviewFit: how `groups` of `models` bars fill rows `width` wide: the
// groups `per` row and a bar's width. As models are added the groups wrap
// onto more rows, so a bar is 10 to 28 wide, thinner only where one group
// alone is wider than the row. A group is at least 84 wide, for its name.
function overviewFit(groups,models,width){var gap=14,m=Math.max(1,models),
 per=Math.max(1,Math.min(groups,Math.floor(width/Math.max(84,10*m+gap))));
 return {per:per,bar:Math.max(1,Math.min(28,(width/per-gap)/m))}}
if(typeof module!=="undefined")module.exports={overviewFit:overviewFit,overviewBars:overviewBars,overviewChecks:overviewChecks,overviewChosen:overviewChosen,overviewPart:overviewPart,overviewView:overviewView,overviewScores:overviewScores,logTicks:logTicks,linTicks:linTicks};
if(typeof document!=="undefined")(function(){
var $=function(i){return document.getElementById(i)},D=null,KEY="ftov",S={chk:{},scale:"log",show:"rel",part:"all",base:"",last:1};
try{Object.assign(S,JSON.parse(sessionStorage.getItem(KEY)||"{}"))}catch(e){}
function save(){try{sessionStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
function load(){var s=$("ovdata");D=s?JSON.parse(s.textContent):null}
function esc(t){return String(t).replace(/[&<>"]/g,function(c){return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]})}
function fmt(v){return String(+(+v).toPrecision(3))}
function base(){return (D.bases||[]).indexOf(S.base)>=0?S.base:D.reference}
function view(){var P=overviewPart(D,S.part);return S.show=="score"?overviewScores(P,S.scale):overviewView(P,S.scale,base())}
// The runs and references on in the page's selector.
function shown(){return window.ftSel?ftSel.get():D.runs.map(function(r){return r.key})}
function button(k,v,label,on,c){return '<button class="tog'+(on?' on':'')+'" data-o="'+k+'" data-v="'+esc(v)+'" aria-pressed="'+on+'" style="'+(on&&c?'background:'+c+';border-color:'+c:'')+'">'+esc(label)+'</button>'}
function set(name,bs){return '<span class=lg><b>'+name+'</b> '+bs.join("")+'</span>'}
function controls(){var b=$("ovscale");if(!b)return;var rel=S.show!="score";
 b.innerHTML=set("Show",[button("show","rel","relative",rel),button("show","score","scores and their parts",!rel)])
  +set("Days",[["all","overall"],["nowcast","nowcast"],["forecast","forecast"]].map(function(x){return button("part",x[0],x[1],S.part==x[0])}))
  +(rel&&(D.bases||[]).length>1?set("Relative to",D.bases.map(function(k){return button("base",k,((D.series||{})[k]||{label:k}).label,k==base())})):"")
  +set("Scale",[button("scale","log","log",S.scale!="abs"),button("scale","abs","absolute",S.scale=="abs")])}
// How many checkpoints each run shows, then each run shown (itself or a
// variant of it): a button a scored checkpoint, to pick its own.
function chips(V,on){var el=$("ovck");if(!el)return;var own=Object.keys(S.chk).length;
 el.innerHTML=set("Checkpoints",[[1,"latest"],[2,"last 2"],[3,"last 3"],["all","all"]].map(function(x){return button("last",x[0],x[1],!own&&String(S.last)==String(x[0]))}))
  +D.runs.filter(function(r){return on.indexOf(r.key)>=0||(D.variants||[]).some(function(v){return v.of==r.key&&on.indexOf(v.key)>=0})}).map(function(r){
  var all=overviewChecks(V,r.key),ch=overviewChosen(V,r.key,S.chk,S.last);
  return '<span class=lg><b style="color:'+r.color+'">'+esc(r.label)+'</b> '+(all.length?all.map(function(n){var o=ch.indexOf(n)>=0;
   return '<button class="tog'+(o?' on':'')+'" data-run="'+esc(r.key)+'" data-n="'+n+'" aria-pressed="'+o+'" style="'+(o?'background:'+r.color+';border-color:'+r.color:'')+'">n'+n+'</button>'}).join(""):'<span class=mut>no checkpoints scored yet</span>')+'</span>'}).join("")}
document.addEventListener("click",function(e){var b=e.target.closest&&e.target.closest("#ovck button,#ovscale button");if(!b||!D)return;
 var d=b.dataset,find;
 if(d.o){S[d.o]=d.o=="last"&&d.v!="all"?+d.v:d.v;if(d.o=="last")S.chk={};find='[data-o="'+d.o+'"][data-v="'+CSS.escape(d.v)+'"]'}
 else{var k=d.run,n=+d.n,ns=overviewChosen(view(),k,S.chk,S.last).slice(),i=ns.indexOf(n);
  if(i>=0){if(ns.length>1)ns.splice(i,1)}else ns.push(n);S.chk[k]=ns;find='#ovck [data-run="'+CSS.escape(k)+'"][data-n="'+n+'"]'}
 save();draw();var again=document.querySelector(find);if(again)again.focus()});
var H=168,T=6,Bm=30;
function names(g,x){var w=g.label.split(" ");
 return '<text x="'+x+'" y="'+(H-Bm+13)+'" text-anchor=middle class=ax>'+esc(w[0])+'</text><text x="'+x+'" y="'+(H-Bm+25)+'" text-anchor=middle class=ax>'+esc(w.slice(1).join(" "))+'</text>'}
function none(x,y,t){return '<text x="'+x+'" y="'+y+'" text-anchor=middle class=ax>×<title>'+esc(t)+'</title></text>'}
function svg(W,label,body){return '<svg viewBox="0 0 '+W+' '+H+'" width="'+W+'" height="'+H+'" role="img" aria-label="'+label+'">'+body+'</svg>'}
// Relative scores: rows on one log axis, the means and the validation set,
// then the levels, each on as many rows as its bars need.
function relative(V,B,W){var M=B.models,scale=S.scale=="abs"?"absolute":"log scale",vs=[1],L=46,R=8;
 M.forEach(function(m){B.groups.forEach(function(g){var x=m.values[g.key];if(x)vs.push(x[0])})});
 var lo=Math.min.apply(null,vs)/1.08,hi=Math.max.apply(null,vs)*1.08;
 function sy(v){return T+(Math.log(hi)-Math.log(v))/(Math.log(hi)-Math.log(lo))*(H-T-Bm)}
 var y1=sy(1),ticks=logTicks(lo,hi);ticks=ticks.filter(function(v,i){return v==1||ticks.length<10||(i-ticks.indexOf(1))%2==0});
 var all=[false,true].map(function(k){return B.groups.filter(function(g){return !!g.row==k})}),
  fit=overviewFit(Math.max(all[0].length,all[1].length,1),M.length,W-L-R);
 function rows(G){var out="",per=Math.max(1,Math.min(fit.per,G.length));for(var i=0;i<G.length;i+=per)out+=row(G.slice(i,i+per),per);return out}
 function row(G,per){
  var gw=(W-L-R)/per,bw=fit.bar,s="";
  ticks.forEach(function(v){s+='<line x1="'+L+'" x2="'+(W-R)+'" y1="'+sy(v)+'" y2="'+sy(v)+'" class=grid /><text x="'+(L-4)+'" y="'+(sy(v)+3)+'" text-anchor=end class=ax>'+fmt(v)+'</text>'});
  s+='<text transform="translate(11,'+((T+H-Bm)/2)+') rotate(-90)" text-anchor=middle class=ax>relative score</text>';
  G.forEach(function(g,gi){var x0=L+gi*gw,xs=x0+(gw-bw*M.length)/2;
   if(gi)s+='<line x1="'+x0+'" x2="'+x0+'" y1="'+T+'" y2="'+(H-Bm)+'" stroke="var(--line)" />';
   s+=names(g,x0+gw/2);
   if(!V.values[g.key]){s+='<text x="'+(x0+gw/2)+'" y="'+(y1-8)+'" text-anchor=middle class=ax font-style=italic>no scores<title>'+esc(g.label+": "+(g.missing||"the baseline has no score here"))+'</title></text>';return}
   M.forEach(function(m,mi){var x=m.values[g.key],bx=xs+mi*bw;
    if(!x){s+=none(bx+bw/2,y1-3,m.label+", "+g.label+": no score");return}
    var y=sy(x[0]);
    s+='<rect x="'+bx+'" y="'+Math.min(y,y1)+'" width="'+Math.max(1,bw-1)+'" height="'+Math.max(1,Math.abs(y-y1))+'" fill="'+m.color+'" fill-opacity="'+m.op+'"><title>'+esc(m.label+", "+g.label+": "+fmt(x[0])+" ("+g.score+", "+scale+"; "+x[1]+" forecasts)")+'</title></rect>'})});
  return svg(W,"relative skill by group and model",s+'<line x1="'+L+'" x2="'+(W-R)+'" y1="'+y1+'" y2="'+y1+'" stroke="var(--fg)" stroke-width=1.2 stroke-dasharray="5 3" />')}
 return all.map(rows).join("")}
// A part's fill: solid, or a hatch rising or falling, drawn once a colour.
var PATS={};
function fill(c,kind){if(kind=="solid")return c;var k=c+kind;if(!PATS[k])PATS[k]={id:"ovp"+Object.keys(PATS).length,c:c,kind:kind};return "url(#"+PATS[k].id+")"}
function defs(){return '<svg width=0 height=0 style="position:absolute"><defs>'+Object.keys(PATS).map(function(k){var p=PATS[k];
 return '<pattern id="'+p.id+'" width=5 height=5 patternUnits="userSpaceOnUse" patternTransform="rotate('+(p.kind=="hatch-down"?135:45)+')"><rect width=5 height=5 fill="var(--bg)" /><line x1=0 y1=0 x2=0 y2=5 stroke="'+p.c+'" stroke-width=2.2 /></pattern>'}).join("")+'</defs></svg>'}
// The scores themselves: a panel a level, each on its own axis from 0,
// each bar its parts stacked, or whole where it has none (CRPS).
function scores(B,W){var M=B.models,P=D.parts||[],L=42,R=4,
  n=Math.max(1,Math.min(B.groups.length,Math.floor(W/Math.max(190,10*M.length+L+R+12)))),w=Math.floor(W/n)-4;
 return B.groups.map(function(g){var vs=M.map(function(m){return m.values[g.key]}),hi=Math.max.apply(null,vs.map(function(x){return x?x[0]:0}))*1.05||1;
  var sy=function(v){return T+(1-v/hi)*(H-T-Bm)},bw=overviewFit(1,M.length,w-L-R).bar,xs=L+(w-L-R-bw*M.length)/2,s="";
  linTicks(hi).forEach(function(v){s+='<line x1="'+L+'" x2="'+(w-R)+'" y1="'+sy(v)+'" y2="'+sy(v)+'" class=grid /><text x="'+(L-4)+'" y="'+(sy(v)+3)+'" text-anchor=end class=ax>'+fmt(v)+'</text>'});
  s+=names(g,L+(w-L-R)/2);
  M.forEach(function(m,i){var x=vs[i],bx=xs+i*bw,bb=Math.max(1,bw-1);if(!x){s+=none(bx+bw/2,sy(0)-3,m.label+", "+g.label+": no score");return}
   var t=m.label+", "+g.label+": "+fmt(x[0])+(x[2]?" ("+P.map(function(p,k){return p[0]+" "+fmt(x[2][k])}).join(", ")+")":" (CRPS, with no parts)")+"; "+x[1]+" forecasts",at=0;
   s+='<g opacity="'+m.op+'"><title>'+esc(t)+'</title>'+(x[2]||[x[0]]).map(function(v,k){var y=sy(at+v),h=sy(at)-y;at+=v;
    return '<rect x="'+bx+'" y="'+y+'" width="'+bb+'" height="'+Math.max(0,h)+'" fill="'+(x[2]?fill(m.color,P[k][1]):m.color)+'" stroke="'+m.color+'" stroke-width=.8 />'}).join("")+'</g>'});
  return svg(w,g.label+" scores by model",s)}).join("")}
function draw(){var el=$("ovplot");if(!el||!D)return;
 var V=view(),on=shown(),picks={},rel=S.show!="score";PATS={};chips(V,on);controls();
 D.runs.forEach(function(r){picks[r.key]=overviewChosen(V,r.key,S.chk,S.last)});
 if(rel)on=on.filter(function(k){return k!=V.reference});
 var B=overviewBars(V,on,picks),W=Math.max(360,el.clientWidth-4),h=rel?relative(V,B,W):scores(B,W),ref=(D.series||{})[V.reference];
 var key=rel?"":'<span class=mut>parts:</span>'+(D.parts||[]).map(function(p){return '<span><svg width=16 height=12><rect x=.5 y=.5 width=15 height=11 fill="'+fill("var(--fg)",p[1])+'" stroke="var(--fg)" stroke-width=.8 /></svg> '+esc(p[0])+'</span>'}).join("");
 el.innerHTML=defs()+(h||'<p class=mut>no scores yet</p>');
 $("ovleg").innerHTML=B.models.map(function(m){return '<span><i style="background:'+m.color+';opacity:'+m.op+'"></i>'+esc(m.label)+'</span>'}).join("")+key
  +'<span class=mut>'+(rel?'dashed line: '+esc(ref?ref.label:"reference")+' (1); ':'each panel has its own axis; Ebola is a CRPS, with no parts; ')+'× no score; hover a bar for its value and forecasts</span>'}
load();draw();
window.addEventListener("ftsel",draw);
window.addEventListener("ftdata",function(e){if(e.detail!=="overview")return;load();draw()});
var rsz=null;window.addEventListener("resize",function(){clearTimeout(rsz);rsz=setTimeout(draw,150)});
var sec=$("overview");if(sec)sec.addEventListener("toggle",function(){if(sec.open)draw()});
})();
