// Scores relative to zero-shot Chronos-3 of a series' own size, on the
// same rows (the score panels' "relative to own zero-shot").
// relMean: the mean of `own` over the dates both score, over zero-shot's
// mean on those dates; null with none.
function relMean(own,zs,dates){var a=0,b=0,n=0;
 dates.forEach(function(d){if(own[d]!=null&&zs[d]!=null){a+=own[d];b+=zs[d];n++}});
 return n&&b?a/b:null}
// relLine: [x, value] points over zero-shot's at the same x, where it has one.
function relLine(own,zs){var z={};zs.forEach(function(p){z[p[0]]=p[1]});
 return own.filter(function(p){return z[p[0]]}).map(function(p){return [p[0],p[1]/z[p[0]]]})}
if(typeof module!=="undefined")module.exports={relMean:relMean,relLine:relLine};
