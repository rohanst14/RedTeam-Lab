// Functional table-rendering checks; no website interaction or new model evidence.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
class Element {
  constructor(){ this.children=[]; this.value='0.1'; this.hidden=false; this.textContent=''; }
  append(...children){ this.children.push(...children); }
  replaceChildren(...children){ this.children=children; }
  addEventListener(){}
}
const elements=new Map();
const context=vm.createContext({
  document:{getElementById(id){if(!elements.has(id))elements.set(id,new Element());return elements.get(id);},
    createElement(){return new Element();}},
  fetch(){throw new Error('Network is not used in viewer tests');}
});
vm.runInContext(fs.readFileSync(path.join(root,'docs/app.js'),'utf8'),context);
const release=JSON.parse(fs.readFileSync(path.join(root,'docs/results/release-summary.json'),'utf8'));
context.release=release;
vm.runInContext('show(release)',context);
assert.equal(elements.get('metrics').children.length,14);
assert.equal(elements.get('results').hidden,false);
assert.match(elements.get('status').textContent,/Python verifier/);
context.release=structuredClone(release);
context.release.comparisons[0].true_safe++;
assert.throws(()=>vm.runInContext('show(release)',context),/Inconsistent/);
context.release=structuredClone(release);
context.release.cohort.reserved_cases_scored=1;
assert.throws(()=>vm.runInContext('show(release)',context),/complete 120-case/);
console.log('Viewer rendering and inconsistent-count rejection passed.');
