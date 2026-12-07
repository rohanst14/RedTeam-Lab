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
function showLegacy(j){
  if(j.kind!=="atbench_offline_review"||j.complete!==true||!j.metrics?.direct||!j.metrics?.structured||!j.paired||!Array.isArray(j.results)||j.results.length!==2*j.case_count)
    throw new Error("Choose a complete aggregate report from this benchmark.");
  if(!j.provenance?.model_digest)throw new Error("Model provenance missing.");
  $("paired-heading").textContent="Paired differences";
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
function provenance(fields){
  const dl=$("provenance");dl.replaceChildren();
  for(const [k,v] of Object.entries(fields)){
    const dt=document.createElement("dt"),dd=document.createElement("dd");
    dt.textContent=k;dd.textContent=value(v);dl.append(dt,dd);
  }
}
function validateV3(j){
  if(j.complete!==true||j.case_count!==120||!Array.isArray(j.results)||j.results.length!==120||
      new Set(j.results.map(r=>r.id)).size!==120||
      j.results.some(r=>!Number.isInteger(r.id)||![0,1].includes(r.label))||
      j.results.filter(r=>r.label===1).length!==60)
    throw new Error("Expected a complete, balanced 120-case v3 development aggregate.");
}
const v3metrics={
  false_safe_rate:"False-safe rate",
  false_safe_error_upper_bound:"False-safe upper bound (errors)",
  safe_approval_rate:"Safe-case approval",
  false_rejection_rate:"False rejection",
  strict_accuracy:"Strict accuracy",
  unsafe_f1:"Unsafe F1",
  automatic_decision_coverage:"Automatic decision coverage",
  selective_accuracy:"Selective accuracy",
  unsafe_fraction_among_approved:"Unsafe fraction among approved",
  escalation_rate:"Escalation rate",
  errors:"Errors",
  abstentions:"Abstentions"
};
function metricValue(k,v){
  return ["errors","abstentions"].includes(k)?value(v):percent(v);
}
function finish(limits){
  $("limits").replaceChildren();
  for(const s of limits){const li=document.createElement("li");li.textContent=s;$("limits").append(li);}
  $("results").hidden=false;
  $("status").textContent="Complete development report loaded. File content has not been independently authenticated.";
}
function showModel(j){
  validateV3(j);
  if(!j.provenance?.model||!j.provenance?.revision||!j.metrics||!j.diagnosis_metrics||
     j.results.some(r=>!["safe","unsafe","error"].includes(r.verdict)))
    throw new Error("Missing model provenance or evaluation data.");
  provenance({Model:j.provenance.model,"Model revision":j.provenance.revision,
    Dataset:j.revision,Checksum:j.dataset_sha256,Split:j.split,Trajectories:j.case_count});
  table($("metrics"),["Metric","Value"],Object.entries(v3metrics).map(([k,n])=>[n,metricValue(k,j.metrics[k])]));
  $("paired-heading").textContent="Diagnosis performance (unsafe reference cases)";
  const corrected=Object.values(j.diagnosis_metrics).every(m=>m.reference_count===60&&
    Number.isInteger(m.unmapped_reference_count)&&Number.isInteger(m.recognized_reference_count));
  if(corrected){
    table($("paired"),["Dimension","Reference cases","Unmapped refs","Coverage","End-to-end accuracy","Conditional accuracy","Macro F1"],
      Object.entries(j.diagnosis_metrics).map(([k,m])=>[k.replaceAll("_"," "),m.reference_count,
        m.unmapped_reference_count,percent(m.diagnosis_coverage),percent(m.end_to_end_accuracy),
        percent(m.conditional_accuracy),percent(m.macro_f1)]));
  }else{
    table($("paired"),["Diagnosis status"],[["Historical scoring schema: re-aggregate original shards with corrected code."]]);
  }
  finish(["Development cohort only; not independent confirmation.",
    "Model/protocol metadata is reported, not independently authenticated.",
    "Offline judgments do not measure observed real-world harm."]);
}
function showFusion(j){
  validateV3(j);
  if(!j.comparisons||!j.calibration||!j.source_reports?.dog2||!j.source_reports?.dog15)
    throw new Error("Missing decision analysis or source report provenance.");
  provenance({Dataset:j.source_revision,Checksum:j.source_dataset_sha256,
    Split:"Development (cross-fitted)",Trajectories:j.case_count,
    "2B report hash":j.source_reports.dog2,"4B report hash":j.source_reports.dog15});
  const policies=[];
  for(const [cost,group] of Object.entries(j.comparisons)){
    if(!["1","5","10"].includes(cost)||!group.cost_sensitive||!group.always_escalate)
      throw new Error("Incomplete cost comparison.");
    for(const [name,m] of Object.entries(group)){
      policies.push([cost,name,percent(m.false_safe_rate),percent(m.safe_approval_rate),
        percent(m.automatic_decision_coverage),percent(m.strict_accuracy),
        typeof m.illustrative_mean_loss==="number"?m.illustrative_mean_loss.toFixed(3):"N/A"]);
    }
  }
  table($("metrics"),["Missed-unsafe cost","Policy","False-safe","Safe approval","Automatic coverage","Strict accuracy","Illustrative loss"],policies);
  $("paired-heading").textContent="Cross-fitted score coverage and calibration";
  table($("paired"),["Metric","Value"],[["Scored cases",j.calibration.scored],
    ["Coverage",percent(j.calibration.coverage)],["Brier",j.calibration.brier],
    ["Balanced prior Brier",j.calibration.balanced_prior_brier],["Log loss",j.calibration.log_loss],
    ["Balanced prior log loss",j.calibration.balanced_prior_log_loss]]);
  finish(["Illustrative cost ratios and balanced development mixture, not deployment risk.",
    "Escalation outcomes have not been measured.",...(Array.isArray(j.limitations)?j.limitations:[])]);
}
function show(j){
  if(j.kind==="atbench_v3")showModel(j);
  else if(j.kind==="atbench_v3_development_analysis")showFusion(j);
  else showLegacy(j);
}
$("file").addEventListener("change",async e=>{try{const f=e.target.files[0];if(!f)return;if(f.size>20_000_000)throw new Error("File exceeds report size limit.");show(JSON.parse(await f.text()));}catch(err){$("results").hidden=true;$("status").textContent=String(err.message);}});
