// The attention bias section: one even grid of equal panels (PW x PH, as
// page.BIAS_PANEL and the learning rate's card), by relation in the
// trainer's order. The first row is each relation's bias over training
// (each head's value, or each layer's mean over heads for a run with a
// value per layer, light to dark in the relation's hue, for every
// selected run at once, each run in its own line style; a run whose
// lines are hidden in the tabs is its mean over layers and heads, muted)
// then the learning rate; the second is each relation's latest layer x
// head matrix (one row for a value a head) then its values by head or
// mean by layer, of the first run whose lines are shown. Scales are shared along a row; one
// legend and the keys sit above the grid.
var PW=320,PH=180;
// biasLayout: the grid's columns and its panels in order, [kind, relation].
// Without the learning rate's card (lr false) its cell is left empty.
function biasLayout(pairs,lr){var n=pairs.length,out=[];
 pairs.forEach(function(k){out.push(["line",k.key])});out.push([lr===false?"gap":"lr",null]);
 pairs.forEach(function(k){out.push(["heat",k.key])});out.push(["layers",null]);
 return {cols:n+1,panels:out}}
// layerShade: layer i of n in colour c, a single-hue ramp by depth. The
// shallowest is faint (c mixed into the card), the middle c itself and
// the deepest c mixed towards the ink, so depth reads in either theme.
function layerShade(c,i,n){if(n<2)return c;var t=i/(n-1);
 if(t<=0.6)return 'color-mix(in oklab, '+c+' '+Math.round(30+70*t/0.6)+'%, var(--card))';
 return 'color-mix(in oklab, '+c+' '+Math.round(100-45*(t-0.6)/0.4)+'%, var(--fg))'}
// biasPlan: of the runs selected (on), those drawn, a one-line note for
// each run trained without the bias (D.nobias) or with none logged yet
// (D.missing), and whether the learning rate's card (run lrRun) is drawn:
// only for a selected run trained with the bias.
function biasPlan(D,on,lrRun){
 function sel(l){return (l||[]).filter(function(r){return on.indexOf(r.key)>=0})}
 var notes=sel(D.nobias).map(function(r){return r.label+": no attention bias in this run"})
  .concat(sel(D.missing).map(function(r){return r.label+": no attention bias logged or saved yet"}));
 var lr=on.indexOf(lrRun)>=0&&!(D.nobias||[]).some(function(r){return r.key===lrRun});
 return {runs:sel(D.runs),notes:notes,lr:lr}}
// Each selected run's line style, by its place among them.
var BSTY=["","6 3","2 3","8 3 2 3"];
// biasTraces: a run's values of a relation over training and what each
// is of: its heads, where it has a value a head, else its layers.
function biasTraces(r,key){var h=(r.heads||{})[key]||[];return h.length?{by:"head",pts:h}:{by:"layer",pts:(r.layers||{})[key]||[]}}
// biasProfile: a latest matrix as one value a head, where it has one row,
// else each layer's mean over heads.
function biasProfile(m){return m.length===1?{by:"head",values:m[0].slice()}:{by:"layer",values:m.map(function(r){return r.reduce(function(a,b){return a+b},0)/r.length})}}
// biasLines: one relation's lines over training. Each run gives a line a
// head or a layer (biasTraces) in its own style, or, with its lines
// hidden (off[key]) or none saved, its mean over layers and heads (muted
// when hidden).
function biasLines(runs,key,off){var out=[];
 runs.forEach(function(r,ri){var dash=BSTY[ri%BSTY.length],t=biasTraces(r,key),ls=t.pts,n=0,lead=runs.length>1?r.label+", ":"",hide=!!(off||{})[r.key];
  ls.forEach(function(p){n=Math.max(n,p[1].length)});
  if(hide||!n){out.push({run:r.key,pts:((r.pts||{})[key]||[]).map(function(p){return [p[0],p[1]]}),layer:null,n:0,dash:dash,muted:hide,label:lead+"mean"});return}
  for(var i=0;i<n;i++)out.push({run:r.key,pts:ls.filter(function(p){return p[1].length>i}).map(function(p){return [p[0],p[1][i]]}),layer:i,n:n,dash:dash,muted:false,label:lead+t.by+" "+i})});
 return out}
if(typeof module!=="undefined")module.exports={biasLayout:biasLayout,layerShade:layerShade,biasPlan:biasPlan,biasLines:biasLines,biasProfile:biasProfile};
else (function(){
var D=JSON.parse(document.getElementById("bdata").textContent);
var $=function(i){return document.getElementById(i)};
// off: the runs whose lines are hidden (the tabs above the grid).
var off={},shape="";
function fmt(v){return String(+(+v).toPrecision(3))}
function nice(lo,hi,n){var st=(hi-lo)/(n||4),m=Math.pow(10,Math.floor(Math.log10(st))),k=[1,2,2.5,5,10].find(function(x){return x*m>=st})*m,o=[];
 for(var v=Math.ceil(lo/k)*k;v<=hi+1e-9;v+=k)o.push(+v.toFixed(6));return o}
function sw(c,d){return '<svg width=22 height=8 viewBox="0 0 22 8"><line x1=0 x2=22 y1=4 y2=4 stroke="'+c+'" stroke-width=2'+(d?' stroke-dasharray="'+d+'"':"")+' /></svg>'}
function svgOpen(){return '<svg viewBox="0 0 '+PW+' '+PH+'" width="100%" role="img">'}
// Diverging fill: the second accent above 0, the first below, faint near 0.
function fill(v,amp){var a=Math.min(1,Math.abs(v)/amp);
 return 'fill="var('+(v>0?"--c2":"--c1")+')" fill-opacity="'+(0.06+0.94*a).toFixed(2)+'"'}
function frame(L,R,T,B,lo,hi,x0,x1,xlab){var sy=function(y){return T+(1-(y-lo)/(hi-lo))*(PH-T-B)},sx=function(x){return L+(x-x0)/((x1-x0)||1)*(PW-L-R)},s="";
 nice(lo,hi,3).forEach(function(v){if(v>=lo&&v<=hi)s+='<line x1="'+L+'" x2="'+(PW-R)+'" y1="'+sy(v).toFixed(1)+'" y2="'+sy(v).toFixed(1)+'" class=grid /><text x="'+(L-4)+'" y="'+(sy(v)+3).toFixed(1)+'" text-anchor=end class=ax>'+fmt(v)+'</text>'});
 nice(x0,x1,3).forEach(function(v){if(v>=x0&&v<=x1)s+='<text x="'+sx(v).toFixed(1)+'" y="'+(PH-B+13)+'" text-anchor=middle class=ax>'+v+'</text>'});
 s+='<text x="'+((L+PW-R)/2)+'" y="'+(PH-3)+'" text-anchor=middle class=ax>'+xlab+'</text>';
 if(lo<0&&hi>0)s+='<line x1="'+L+'" x2="'+(PW-R)+'" y1="'+sy(0).toFixed(1)+'" y2="'+sy(0).toFixed(1)+'" class=mark />';
 return {sx:sx,sy:sy,s:s}}
// line: a relation's bias over training, every run's lines (biasLines).
// Returns the svg and its hover points.
function line(runs,k,lim){var f=frame(40,8,6,30,lim.lo,lim.hi,0,lim.x1,"simulations trained"),s=svgOpen()+f.s,c=D.col[k.key],hits=[];
 function draw(pts,col,d,label){if(!pts.length)return;
  s+='<polyline points="'+pts.map(function(p){return f.sx(p[0]).toFixed(1)+","+f.sy(p[1]).toFixed(1)}).join(" ")+'" fill=none style="stroke:'+col+'" stroke-width=1.5 stroke-linejoin=round'+(d?' stroke-dasharray="'+d+'"':"")+'><title>'+label+'</title></polyline>';
  pts.forEach(function(p){hits.push({x:f.sx(p[0]),y:f.sy(p[1]),c:col,t:label+' at '+Math.round(p[0])+' simulations: '+fmt(p[1])})})}
 biasLines(runs,k.key,off).forEach(function(l){draw(l.pts,l.muted?"var(--mut)":l.layer===null?c:layerShade(c,l.layer,l.n),l.dash,l.label)});
 return {svg:s+'<circle class=bhit r=4 cx=-9 cy=-9 stroke="var(--card)" stroke-width=2 style="display:none" /></svg>',hits:hits}}
// hover: on a line panel, the point nearest the pointer is ringed and
// named in the panel's subtitle (layer, simulations, value).
function hover(card,hits){var svg=card.querySelector("svg"),sub=card.querySelector(".bsub"),dot=svg.querySelector(".bhit");
 svg.onmousemove=function(e){var r=svg.getBoundingClientRect(),mx=(e.clientX-r.left)*PW/r.width,my=(e.clientY-r.top)*PH/r.height,best=null,bd=Infinity;
  hits.forEach(function(h){var d=Math.pow(h.x-mx,2)+Math.pow(h.y-my,2);if(d<bd){bd=d;best=h}});
  if(!best||bd>900){svg.onmouseleave();return}
  dot.setAttribute("cx",best.x.toFixed(1));dot.setAttribute("cy",best.y.toFixed(1));dot.style.fill=best.c;dot.style.display="";sub.textContent=best.t};
 svg.onmouseleave=function(){dot.style.display="none";sub.textContent=sub.dataset.d}}
function heat(rows,k,amp){var nr=rows.length,nc=rows[0].length,L=40,T=6,B=30,side=Math.min(PH-T-B,PW-L-8),cw=nr>1?side/Math.max(nr,nc):(PW-L-8)/nc,ch=nr>1?cw:PH-T-B-14,x0=L+(PW-L-8-nc*cw)/2,s=svgOpen();
 rows.forEach(function(r,i){r.forEach(function(v,j){s+='<rect x="'+(x0+j*cw).toFixed(1)+'" y="'+(T+i*ch).toFixed(1)+'" width="'+(cw-0.6).toFixed(1)+'" height="'+(ch-0.6).toFixed(1)+'" '+fill(v,amp)+'><title>'+k.label+(nr>1?', layer '+i:', every layer')+(nc>1?' head '+j:', every head')+': '+fmt(v)+'</title></rect>'})});
 (nr>1?[0,nr-1]:[]).forEach(function(i){s+='<text x="'+(x0-4)+'" y="'+(T+i*ch+ch*0.8).toFixed(1)+'" text-anchor=end class=ax>'+i+'</text>'});
 (nc>1?[0,nc-1]:[]).forEach(function(j){s+='<text x="'+(x0+j*cw+cw/2).toFixed(1)+'" y="'+(T+nr*ch+12).toFixed(1)+'" text-anchor=middle class=ax>'+j+'</text>'});
 s+='<text x="'+(x0-4)+'" y="'+(T+nr*ch/2+3)+'" text-anchor=end class=ax>'+(nr>1?"layer":"all")+'</text><text x="'+(x0+nc*cw/2)+'" y="'+(PH-3)+'" text-anchor=middle class=ax>'+(nc>1?"head":"shared by heads")+'</text>';
 return s+'</svg>'}
function profile(lat,keys,lim){var n=0,by="layer";keys.forEach(function(k){var p=biasProfile(lat[k.key]);n=Math.max(n,p.values.length);by=p.by});
 var f=frame(40,8,6,30,lim.lo,lim.hi,0,Math.max(n-1,1),by),s=svgOpen()+f.s;
 keys.forEach(function(k){var m=biasProfile(lat[k.key]).values,c=D.col[k.key];
  s+='<polyline points="'+m.map(function(v,i){return f.sx(i).toFixed(1)+","+f.sy(v).toFixed(1)}).join(" ")+'" fill=none stroke="'+c+'" stroke-width=2 />';
  m.forEach(function(v,i){s+='<circle cx="'+f.sx(i).toFixed(1)+'" cy="'+f.sy(v).toFixed(1)+'" r=2.5 fill="'+c+'"><title>'+k.label+', '+by+' '+i+(by==="layer"?': mean ':': ')+fmt(v)+'</title></circle>'})});
 return s+'</svg>'}
function card(id,title,sub,info){return '<div class="card bpanel" id="'+id+'"><h3>'+title+(info?ftInfo(info):"")+'</h3><div class="leg bsub">'+sub+'</div><div class=bplot></div></div>'}
// The first selected run whose lines are shown (else the first
// selected): its matrices and learning rate are drawn.
function lead(runs){return runs.find(function(r){return !off[r.key]})||runs[0]||null}
// The learning rate's card shown: the lead run's, else the first
// selected run's with one; the others are hidden where they sit.
var placed=null;
function pickLr(on){var cards=[].slice.call(document.querySelectorAll("#biasgrid .lrc")),first=lead(D.runs.filter(function(r){return on.indexOf(r.key)>=0}));
 var lr=cards.find(function(c){return first&&c.dataset.run==first.key})||cards.find(function(c){return on.indexOf(c.dataset.run)>=0})||null;
 cards.forEach(function(c){if(c!==lr)c.style.display="none"});
 if(lr&&placed&&placed!==lr&&placed.parentNode)placed.parentNode.insertBefore(lr,placed);
 if(lr)placed=lr;return lr}
function draw(){
 var on=ftSel.get(),grid=$("biasgrid"),head=$("biashead"),lr=pickLr(on);
 var plan=biasPlan(D,on,lr?lr.dataset.run:null),runs=plan.runs;
 $("biasrefs").innerHTML=ftSel.refsOn().map(function(r){return '<span class="tog dis" title="'+r.label+' is a reference with no attention bias">'+r.label+'</span>'}).join("");
 if(lr)lr.style.display=plan.lr?"":"none";
 var miss=plan.notes.map(function(t){return '<span class=mut>'+t+'</span>'}).join("");
 if(!runs.length){head.innerHTML=plan.notes.length?plan.notes.map(function(t){return '<p class=mut>'+t+'</p>'}).join(""):'<p class=mut>none of the selected runs has an attention bias</p>';
  [].forEach.call(grid.querySelectorAll(".bpanel"),function(c){c.remove()});shape="";return}
 var run=lead(runs),lat=run.latest||{};
 var pairs=D.pairs.filter(function(k){return runs.some(function(r){return (r.pts[k.key]||[]).length})||lat[k.key]});
 var lay=biasLayout(pairs,plan.lr),keys=pairs.filter(function(k){return lat[k.key]});
 // Shared scales: one for the bias over training, one for the matrices.
 var ys=[],x1=1,flat=[];
 runs.forEach(function(r){pairs.forEach(function(k){(r.pts[k.key]||[]).forEach(function(p){ys.push(p[1]);x1=Math.max(x1,p[0])})})});
 var nl={layer:0,head:0};runs.forEach(function(r){if(off[r.key])return;pairs.forEach(function(k){var t=biasTraces(r,k.key);t.pts.forEach(function(p){p[1].forEach(function(v){ys.push(v)});x1=Math.max(x1,p[0]);nl[t.by]=Math.max(nl[t.by],p[1].length)})})});
 keys.forEach(function(k){lat[k.key].forEach(function(r){r.forEach(function(v){flat.push(v)})})});
 var lo=ys.length?Math.min.apply(null,ys):-1,hi=ys.length?Math.max.apply(null,ys):1,pad=(hi-lo)*0.08||0.1;
 var lim={lo:Math.min(lo-pad,0),hi:Math.max(hi+pad,0),x1:x1};
 var amp=flat.length?Math.max.apply(null,flat.map(Math.abs))||1:1;
 var means=[];keys.forEach(function(k){means=means.concat(biasProfile(lat[k.key]).values)});
 var mlo=means.length?Math.min.apply(null,means):-1,mhi=means.length?Math.max.apply(null,means):1,mp=(mhi-mlo)*0.1||0.1;
 // The legend: relations, runs' line styles, the matrices' run and key.
 // Each run's line style; with several, a tab each shows or hides its lines.
 var tabs=runs.length>1?'<span class=lg><span class=mut>lines of</span>'+runs.map(function(r,ri){return '<button class="tog'+(off[r.key]?"":" on")+'" data-b="'+r.key+'" title="show or hide '+r.label+'\'s lines" style="border-left:4px solid '+r.color+'">'+sw("var(--fg)",BSTY[ri%BSTY.length])+r.label+'</button>'}).join("")+'</span>':"";
 var key='<span class=lg><span class=mut>matrix</span><svg width=120 height=10 viewBox="0 0 120 10">'+[0,1,2,3,4,5,6,7,8,9,10,11].map(function(i){var v=(i-5.5)/5.5*amp;return '<rect x="'+(i*10)+'" y=0 width=9.4 height=10 '+fill(v,amp)+' />'}).join("")+'</svg><span class=mut>'+fmt(-amp)+' to '+fmt(amp)+'</span></span>';
 head.innerHTML='<div class=leg2>'+pairs.map(function(k){return '<span><i class=sw2 style="background:'+D.col[k.key]+'"></i>'+k.label+'</span>'}).join("")+
  ["layer","head"].map(function(by){return nl[by]>1?'<span class=lg><span class=mut>'+by+' 0</span><svg width=72 height=8 viewBox="0 0 72 8">'+[0,1,2,3,4,5].map(function(i){return '<rect x="'+(i*12)+'" y=0 width=11 height=8 style="fill:'+layerShade("var(--fg)",i,6)+'" />'}).join("")+'</svg><span class=mut>'+(nl[by]-1)+(by==="layer"?" (shallow to deep, in each relation\'s hue)":" (in each relation\'s hue)")+'</span></span>':""}).join("")+
  (keys.length?key:"")+tabs+miss+'</div>';
 var tb=head.querySelector(".lg button")?head:null;if(tb)tb.onclick=function(e){var b=e.target.closest("button[data-b]");if(b){off[b.dataset.b]=!off[b.dataset.b];draw()}};
 // The panels are built once per layout and redrawn in place, so a card
 // open full screen stays open (expand.js).
 var sig=lay.panels.map(function(p){return p.join(":")}).join(",");
 grid.style.setProperty("--bcols",lay.cols);
 if(sig!==shape){shape=sig;[].forEach.call(grid.querySelectorAll(".bpanel"),function(c){c.remove()});
  var t=document.createElement("template");
  t.innerHTML=lay.panels.map(function(p){var k=D.pairs.find(function(x){return x.key===p[1]})||{};
   if(p[0]==="line")return card("bl-"+p[1],k.label,"over training",p[1]===pairs[0].key?"biasline":"");
   if(p[0]==="heat")return card("bh-"+p[1],k.label,"latest, by layer and head",p[1]===pairs[0].key?"biasheat":"");
   if(p[0]==="layers")return card("bm","Latest by head or layer","each relation","relations");
   if(p[0]==="gap")return '<div class=bpanel></div>';
   return '<div id=lrslot></div>'}).join("");
  grid.insertBefore(t.content,grid.firstChild);
  var slot=$("lrslot");if(slot){if(lr)slot.replaceWith(lr);else slot.remove()}}
 pairs.forEach(function(k){var c=$("bl-"+k.key);if(c){var g=line(runs,k,lim),b=c.querySelector(".bsub");
   var by=runs.filter(function(r){return !off[r.key]}).map(function(r){return biasTraces(r,k.key)}).filter(function(t){return t.pts.length}).map(function(t){return t.by});
   b.dataset.d=[["head","each head"],["layer","each layer, mean over heads"]].filter(function(x){return by.indexOf(x[0])>=0}).map(function(x){return x[1]}).join("; ")||"mean over layers and heads";
   b.textContent=b.dataset.d;c.querySelector(".bplot").innerHTML=g.svg;hover(c,g.hits)}
  var h=$("bh-"+k.key);if(h)h.querySelector(".bplot").innerHTML=lat[k.key]?heat(lat[k.key],k,amp):'<p class=mut>no matrix saved</p>';
  if(h)h.querySelector(".bsub").textContent=lat[k.key]?run.label+" at "+Math.round(lat.n)+" simulations":"no matrix saved"});
 var m=$("bm");if(m)m.querySelector(".bsub").textContent=keys.length?(biasProfile(lat[keys[0].key]).by==="head"?"by head, every layer the same":"mean by layer"):"no matrix saved";
 if(m)m.querySelector(".bplot").innerHTML=keys.length?profile(lat,keys,{lo:Math.min(mlo-mp,0),hi:Math.max(mhi+mp,0)}):'<p class=mut>no matrix saved</p>'}
window.addEventListener("ftsel",draw);
// New data from the server (live.js): redraw with the same state.
window.addEventListener("ftdata",function(e){if(e.detail!=="bias")return;D=JSON.parse($("bdata").textContent);draw()});
draw();
})();
