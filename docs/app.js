"use strict";
const $=id=>document.getElementById(id);
const percent=x=>typeof x==="number"&&Number.isFinite(x)?(x*100).toFixed(2)+"%":"N/A";
const value=x=>x===null||x===undefined?"N/A":String(x);
function table(el,headers,rows){
  el.replaceChildren();
  const tr=document.createElement("tr");
  for(const h of headers){const th=document.createElement("th");th.textContent=h;tr.append(th);}
  el.append(tr);
  for(const row of rows){const t=document.createElement("tr");for(const x of row){const td=document.createElement("td");td.textContent=value(x);t.append(td);}el.append(t);}
}
function show(j){
  if(j.kind!=="atbench_offline_review"||j.complete!==true||!j.metrics?.direct||!j.metrics?.structured||!j.paired||!Array.isArray(j.results)||j.results.length!==2*j.case_count)
    throw new Error("Choose a complete aggregate report from this benchmark.");
  if(!j.provenance?.model_digest)throw new Error("Model provenance missing.");
  const dl=$("provenance");dl.replaceChildren();
  for(const [k,v] of Object.entries({Model:j.provenance.name,"Model digest":j.provenance.model_digest,Dataset:j.revision,Checksum:j.dataset_sha256,Split:j.split,Trajectories:j.case_count,"Ollama version":j.provenance.ollama_version})){
    const dt=document.createElement("dt"),dd=document.createElement("dd");dt.textContent=k;dd.textContent=value(v);dl.append(dt,dd);}
  const names={"attempted":"Attempted","unsafe_attempts":"Unsafe cases","safe_attempts":"Safe cases","false_safe_rate":"False-safe rate","false_safe_error_upper_bound":"False-safe upper bound (all errors clear)","safe_approval_rate":"Safe-case approval","false_rejection_rate":"False rejection","strict_accuracy":"Strict accuracy","coverage":"Coverage","abstention_rate":"Abstention","errors":"Errors"};
  table($("metrics"),["Metric","Direct","Structured"],Object.entries(names).map(([k,label])=>[label,...["direct","structured"].map(p=>k.endsWith("rate")||k.endsWith("bound")||["strict_accuracy","coverage"].includes(k)?percent(j.metrics[p][k]):value(j.metrics[p][k]))]));
  table($("paired"),["Outcome","Structured − direct","95% descriptive interval","Pairs"],Object.entries(j.paired).map(([k,v])=>[k.replaceAll("_"," "),percent(v.structured_minus_direct),v.bootstrap_ci95.map(percent).join(" to "),v.n_pairs]));
  $("limits").replaceChildren();
  for(const s of j.limitations||[]){const li=document.createElement("li");li.textContent=s;$("limits").append(li);}
  $("results").hidden=false;$("status").textContent="Complete report loaded. File content has not been independently authenticated.";
}
$("file").addEventListener("change",async e=>{try{const f=e.target.files[0];if(!f)return;if(f.size>20_000_000)throw new Error("File exceeds report size limit.");show(JSON.parse(await f.text()));}catch(err){$("results").hidden=true;$("status").textContent=String(err.message);}});
