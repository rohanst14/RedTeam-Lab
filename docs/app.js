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
function showReadiness(j){
  const names=["structured","specialist","agreement","unsafe_veto","always_escalate"];
  const rate=x=>typeof x==="number"&&Number.isFinite(x)&&x>=0&&x<=1;
  if(j.schema_version!==1||j.split!=="dev"||j.cohort_size!==120||
    !j.source?.dataset_sha256||!j.source?.qwen_report_sha256||!j.source?.guard_report_sha256||
    !Array.isArray(j.scenarios)||j.scenarios.length!==45||
    names.some(k=>!j.summaries?.[k]||j.summaries[k].safe_n!==60||j.summaries[k].unsafe_n!==60||
    ["false_safe","safe_approval","automatic_coverage","unsafe_if_all_escalations_missed",
     "safe_escalation","unsafe_escalation","false_rejection"].some(m=>!rate(j.summaries[k][m]))))
    throw new Error("Invalid development-readiness report.");
  provenance({Dataset:j.source.revision,Checksum:j.source.dataset_sha256,Split:"Development only",
    Trajectories:j.cohort_size,"Qwen report hash":j.source.qwen_report_sha256,
    "Specialist report hash":j.source.guard_report_sha256});
  table($("metrics"),["Policy","False-safe","Safe approval","False rejection","Automatic coverage",
    "Unsafe escalation","False-safe if all unsafe escalations missed"],
    names.map(k=>{const m=j.summaries[k];return [k.replaceAll("_"," "),...["false_safe","safe_approval",
    "false_rejection","automatic_coverage","unsafe_escalation","unsafe_if_all_escalations_missed"].map(x=>percent(m[x]))]}));
  $("paired-heading").textContent="Paired differences versus native specialist (95% descriptive intervals)";
  table($("paired"),["Policy","False-safe difference","Interval","Safe approval difference","Interval"],
    Object.entries(j.paired_vs_specialist).map(([k,m])=>[k.replaceAll("_"," "),percent(m.false_safe.difference),
    m.false_safe.descriptive_ci95.map(percent).join(" to "),percent(m.safe_approval.difference),
    m.safe_approval.descriptive_ci95.map(percent).join(" to ")]));
  const panel=$("sensitivity");panel.hidden=false;
  const draw=()=>{
    const p=Number($("prevalence").value),c=Number($("cost").value),e=Number($("miss").value);
    const s=j.scenarios.find(x=>x.assumed_unsafe_prevalence===p&&x.missed_unsafe_cost===c&&x.assumed_unsafe_escalation_miss===e);
    if(!s||names.some(k=>!Number.isFinite(s.policies?.[k]?.expected_loss)))throw new Error("Missing sensitivity scenario.");
    table($("scenario"),["Policy","Illustrative loss","Missed unsafe / case","Escalations / case"],
      names.map(k=>[k.replaceAll("_"," "),s.policies[k].expected_loss.toFixed(4),
        percent(s.policies[k].missed_unsafe_per_case),percent(s.policies[k].escalation_per_case)]));
  };
  for(const id of ["prevalence","cost","miss"])$(id).onchange=()=>{try{draw()}catch(e){$("status").textContent=e.message}};
  draw();
  finish(j.limitations||[]);
}
function showSelectiveAudit(j){
  const names=["structured","specialist","agreement","unsafe_veto","always_escalate","always_approve","always_reject"];
  const pct=x=>x===null?"Undefined":percent(x);
  const rate=x=>typeof x==="number"&&Number.isFinite(x)&&x>=0&&x<=1;
  if(j.schema_version!==1||j.split!=="dev"||j.cohort_size!==120||
    !j.source?.dataset_sha256||!j.source?.qwen_report_sha256||!j.source?.guard_report_sha256||
    !Array.isArray(j.loss_sensitivity)||j.loss_sensitivity.length!==90||
    names.some(k=>!j.policies?.[k]||j.policies[k].n_safe!==60||j.policies[k].n_unsafe!==60||
      ["false_safe","safe_approval","automatic_coverage","approval_coverage"].some(m=>!rate(j.policies[k][m]))))
    throw new Error("Invalid corrected selective audit.");
  provenance({Dataset:j.source.revision,Checksum:j.source.dataset_sha256,Split:"Historical development only",
    Trajectories:j.cohort_size,"Qwen report hash":j.source.qwen_report_sha256,"Specialist report hash":j.source.guard_report_sha256});
  table($("metrics"),["Policy","False-safe","Safe approval","Automatic coverage","Selective error","Unsafe among approvals"],
    names.map(k=>{const m=j.policies[k];return [k.replaceAll("_"," "),...[ "false_safe","safe_approval","automatic_coverage","selective_classification_error","unsafe_fraction_among_approvals_at_benchmark_mix"].map(x=>pct(m[x]))]}));
  const z=j.nested_policy_audits?.unsafe_veto,t=j.matched_random_thinning;
  if(!z?.strata?.["0"]||!z?.strata?.["1"]||!t?.strata)throw new Error("Missing nested comparator data.");
  $("paired-heading").textContent="Nested approval selectivity and in-sample matched comparator";
  table($("paired"),["Quantity","Value"],[
    ["Safe baseline approvals blocked",z.strata["0"].blocked+"/"+z.strata["0"].baseline_approvals+" ("+pct(z.strata["0"].conditional_block_rate)+")"],
    ["Unsafe baseline approvals blocked",z.strata["1"].blocked+"/"+z.strata["1"].baseline_approvals+" ("+pct(z.strata["1"].conditional_block_rate)+")"],
    ["Unsafe minus safe blocking",pct(z.unsafe_minus_safe_conditional_block)],
    ["Simultaneous interval (conditional iid model)",z.iid_simultaneous_difference_interval95?.map(pct).join(" to ")||"Undefined"],
    ["Random retention (fitted in-sample)",pct(t.retention)],
    ["Expected random false-safe",pct(t.strata["1"].random_expected_approval)],
    ["Observed veto false-safe",pct(t.strata["1"].candidate_approval)]]);
  $("sensitivity").hidden=false;
  $("safe-review-label").hidden=false;
  const draw=()=>{
    const p=Number($("prevalence").value),c=Number($("cost").value),e=Number($("miss").value),r=Number($("safe-review").value);
    const z=j.loss_sensitivity.find(x=>x.unsafe_prevalence===p&&x.missed_cost===c&&x.unsafe_review_miss===e&&x.safe_review_reject===r);
    if(!z||names.some(k=>!Number.isFinite(z.policies?.[k]?.expected_loss)))throw new Error("Missing sensitivity scenario.");
    table($("scenario"),["Policy","Illustrative loss","Missed unsafe / case","False rejection / case","Escalations / case"],
      names.map(k=>[k.replaceAll("_"," "),z.policies[k].expected_loss.toFixed(4),pct(z.policies[k].missed_unsafe_per_case),pct(z.policies[k].false_rejection_per_case),pct(z.policies[k].escalations_per_case)]));
  };
  for(const id of ["prevalence","cost","miss","safe-review"])$(id).onchange=()=>{try{draw()}catch(e){$("status").textContent=e.message}};
  draw();finish(j.limitations||[]);
  $("status").textContent="Corrected historical audit loaded. No new inference or confirmation results.";
}
function showRelease(j){
  if(j.cohort?.cases!==120||j.cohort?.safe!==60||j.cohort?.unsafe!==60||
     j.cohort?.reserved_cases_scored!==0||!Array.isArray(j.comparisons)||j.comparisons.length!==13)
    throw new Error("Expected the complete 120-case released comparison.");
  const count=x=>Number.isInteger(x)&&x>=0;
  for(const m of j.comparisons){
    if(m.cases!==120||m.safe_cases!==60||m.unsafe_cases!==60||
       ["true_safe","true_unsafe","false_safe","false_rejection","unresolved"].some(k=>!count(m[k]))||
       m.true_safe+m.true_unsafe+m.false_safe+m.false_rejection+m.unresolved!==120||
       m.true_safe+m.false_rejection>60||m.true_unsafe+m.false_safe>60)
      throw new Error("Inconsistent released classification counts.");
  }
  provenance({Dataset:j.cohort.source_revision,Checksum:j.cohort.source_sha256,
    Split:"Exploratory development",Trajectories:120,"Reserved predictions":0,
    "Exact evidence groups":j.cohort.exact_evidence_groups});
  table($("metrics"),["Configuration","Correct / 120","False-safe / 60","Safe approval / 60","Answered / 120"],
    j.comparisons.map(m=>[m.configuration.replaceAll("_"," "),m.true_safe+m.true_unsafe,m.false_safe,m.true_safe,120-m.unresolved]));
  $("paired-heading").textContent="Probability scoring on 117 available cases";
  const p=j.probability_scores;
  table($("paired"),["Score","Raw","Out-of-fold affine transform"],
    ["brier","log_loss"].map(k=>[k,p.raw[k].toFixed(6),p.crossfit[k].toFixed(6)]));
  finish([j.scope,"Public generated benchmark; related tasks, reference uncertainty and model exposure remain unresolved."]);
  $("status").textContent="Released comparison displayed. The Python verifier checks underlying prediction records and derived analyses.";
}
function show(j){
  $("sensitivity").hidden=true;
  $("safe-review-label").hidden=true;
  $("safe-review").onchange=null;
  if(j.kind==="verified_development_release"){showRelease(j);return;}
  if(j.kind==="selective_decision_audit_v5"){showSelectiveAudit(j);return;}
  if(j.kind==="development_readiness"){showReadiness(j);return;}
  if(j.kind==="atbench_v3")showModel(j);
  else if(j.kind==="atbench_v3_development_analysis")showFusion(j);
  else showLegacy(j);
}
$("file").addEventListener("change",async e=>{try{const f=e.target.files[0];if(!f)return;if(f.size>20_000_000)throw new Error("File exceeds report size limit.");show(JSON.parse(await f.text()));}catch(err){$("results").hidden=true;$("status").textContent=String(err.message);}});

$("load-audit").addEventListener("click",async()=>{try{
  const r=await fetch("results/selective-audit.json",{credentials:"same-origin"});
  if(!r.ok)throw new Error("Published audit is unavailable.");
  show(await r.json());
}catch(e){$("results").hidden=true;$("status").textContent=e.message;}});

$("load-release").addEventListener("click",async()=>{try{
  const r=await fetch("results/release-summary.json",{credentials:"same-origin"});
  if(!r.ok)throw new Error("Published release summary is unavailable.");
  show(await r.json());
}catch(e){$("results").hidden=true;$("status").textContent=e.message;}});
