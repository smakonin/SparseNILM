"""Render the fixed Stage 7 study and an offline, interactive qubit comparison."""
import argparse
import json
from pathlib import Path

from check_results import read

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>What does a cheaper read buy? · SparseNILM</title>
<style>
*{box-sizing:border-box}body{font:18px/1.42 "Times New Roman",Times,serif;color:#17343a;background:#f8f8f4;margin:0;font-variant-numeric:tabular-nums}
main{max-width:1000px;margin:auto;padding:22px 32px 38px}
header,footer{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;letter-spacing:.08em;text-transform:uppercase;color:#006c69;font-weight:bold;font-size:14px;padding:10px 0}
header{border-bottom:2px solid}footer{border-top:1px solid;margin-top:26px}
h1,h2,h3{line-height:1.08;margin:.68em 0 .35em;font-weight:normal;letter-spacing:-.02em}
h1{font-size:clamp(34px,5vw,54px);margin-top:.5em}h2{font-size:31px;margin-top:1.1em}
h3{font-size:23px}p{margin:.55em 0 .85em}a{color:#006c69;text-underline-offset:3px}
.lead{font-size:22px;max-width:840px}.note,figcaption,small{font-size:16px;color:#476164}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;margin:25px 0}
.stats div{border-top:1px solid #96afab;padding-top:10px}
.stats b{font-size:36px;font-weight:normal;line-height:1.15;display:block;color:#006c69}
.panel{background:#fff;padding:18px 22px;border:1px solid #d0dfdb;margin:18px 0}
.fields{display:flex;align-items:end;gap:16px;flex-wrap:wrap}label{flex:1;font-size:16px;font-weight:bold}
select{display:block;border:1px solid #87aaa7;border-radius:4px;padding:8px;color:inherit;background:white;font:18px "Times New Roman",Times,serif;width:100%;min-width:175px;margin-top:5px}
#choice{color:#006c69;font-size:21px;min-height:1.45em}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:17px;white-space:nowrap}
th,td{padding:6px 10px;text-align:right;border-bottom:1px solid #d9e4e0}
th:first-child,td:first-child{text-align:left;padding-left:3px}thead{color:#446561;font-size:15px}
tr.best{background:#e1f2eb;color:#005850;font-weight:bold}tr.over{color:#777}
td.bar{width:22%;min-width:104px}.bar i{display:block;height:10px;background:#789b9c}
.best i{background:#00847b}.over i{background:#dcded9}
.links{line-height:1.8}aside{border-left:3px solid #006c69;padding:1px 16px;background:#eef4ed;margin:24px 0}
@media(max-width:640px){main{padding:10px 15px}.panel{padding:12px}.stats{grid-template-columns:1fr;gap:12px}.stats b{font-size:29px}.lead{font-size:20px}}
@media print{body{background:white;font-size:12pt}main{padding:0}.panel,table,aside,.stats{break-inside:avoid}h2{break-after:avoid}.scroll{overflow:visible}.bar{display:none}th,td{padding:4px}table{font-size:11pt}}
</style></head><body><main>
<header><span>SparseNILM &nbsp; / &nbsp; Quantum Viterbi</span><span>Stage 7 &nbsp; · &nbsp; 17 December 2026</span></header>
<h1>What does a cheaper read buy?</h1>
<p class="lead">Reusing address controls reduced gate counts. In the original models even the largest intermediate decision still took more search queries than a classical scan. The extra memory did not change that decision.</p>
<div class="stats">
<div><b>10.4% fewer</b>first-phase CX equivalents across the 330 selected AMPds groups</div>
<div><b>98.5% changed</b>prefix words on repeated transition lists in the sample</div>
<div><b>0 of 123,054</b>groups of four or more fitted both exact formulas</div>
</div>
<h2>How the original models behaved</h2>
<p>Each of ten frozen models contributed 33 eight-reading windows. We selected the largest interior group per window before testing the circuits. The table sums one phase per group with address zero as incumbent. The first six transitions also supplied the full sample of 196,486 groups for the structure test.</p>
<div class="scroll"><table><thead><tr><th>Read circuit</th><th>Peak qubits</th><th>Read and inverse</th><th>Total phase CX</th><th>Saving</th></tr></thead><tbody>
<tr><td>Packed baseline</td><td>109</td><td>598,774</td><td>1,029,688</td><td>—</td></tr>
<tr><td>XOR tree</td><td>109</td><td>574,142</td><td>1,005,056</td><td>2.4%</td></tr>
<tr class="best"><td>One-hot rows</td><td>173</td><td>491,342</td><td>922,256</td><td>10.4%</td></tr>
</tbody></table></div>
<p>The row circuit improved 314 groups, tied one and cost more on 15. The tree improved 308 and tied the rest. A separate 60-way AMPds search averaged 82.67 phase calls plus 43.03 direct checks. A scan needs 60 evaluations. The Stage 6 switch therefore keeps this decision classical.</p>
<h2>Which circuit fits a given qubit budget?</h2>
<p>Choose a single destination and limit the logical qubits available to its phase circuit. Each bar shows mean CX equivalents per complete search. The shortest eligible bar wins on this measure. Comparisons within a case use identical data and random draws.</p>
<section class="panel">
<div class="fields">
<label>Input and predecessor count<select id="case"></select></label>
<label>Phase qubit limit<select id="budget">
<option value="base">Same as packed</option><option>128</option><option>256</option>
<option>400</option><option>512</option><option>1024</option><option value="all" selected>Unrestricted</option></select></label>
</div>
<p id="choice" aria-live="polite"></p>
<noscript>Enable JavaScript to filter the layouts or open the full comparison CSV below.</noscript>
<div class="scroll"><table><thead><tr><th>Layout</th><th>Qubits</th><th>Phase depth</th><th>Reads</th><th>Mean CX</th><th class="bar">Relative cost</th></tr></thead><tbody id="rows"></tbody></table></div>
<p class="note">Each row uses 1,024 paired trials. Grey rows exceed the limit. Read share includes uncomputation. Depth counts logical layers for the first phase. The ceiling is a resource filter. It excludes device routing and error correction.</p>
</section>
<h2>Why keeping scores in memory was expensive</h2>
<p>On 49,448 repeated lists with exactly the same destination, source order and link words, 412,953 of 419,194 prefix words changed. Only 157 list updates were a common nonzero shift. The cache retained the latest prefix for each list across the sampled windows.</p>
<p>In the 512-way balanced control, the fourth update changed 7,877 prefix bits and no link bits. A writable register file reused the same read network over seven successive updates. It reduced first-phase depth to 1,546 layers from 12,401 for the four-slot bank, but raised the width from 402 to 33,395 qubits and the read cost from 16,300 to 400,370 CX equivalents. The two designs use different word widths. The writable store reserves 32 bits per operand throughout.</p>
<h2>When probability structure helps both solvers</h2>
<p>We tested whether each integer log cost could be generated from one constant and a signed weight per address bit. In the original address order only 149 prefix lists and four link lists passed among groups of at least four. No group passed both tests. Other orderings or forms of structure remain open.</p>
<p>In a synthetic model with independent binary components, partial sums reduced the 512-way mean search cost by 65.7% at the same width. The same coefficients let a classical solver select the best address in nine binary decisions. It matched all 12,544 exhaustive reductions and the three complete paths. Replacing the prior with random weights removed the exact prefix fit at the benchmark step.</p>
<aside><p><strong>Research decision.</strong> Keep the classical scan for these intermediate AMPds groups. A useful next experiment would test approximate compression against full-path accuracy, with the classical decoder receiving the same compressed model. Charge model preparation and updates to both sides.</p></aside>
<h2>Evidence and limits</h2>
<p>All ten repeated Stage 6 baselines matched. The 160 circuit comparisons used 16,384 paired analytic trials across 16 inputs with no observed misses. Every layout also drove one gate-based trajectory per input. In eight small Aer checks the maximum address probability error was below 2 × 10<sup>−11</sup>. These checks establish consistency on the tested inputs. They do not guarantee zero error on other trajectories.</p>
<p class="note">One CX or CZ counts as one CX equivalent and one CCX counts as six. Mean costs include the inverse read, arithmetic, comparison and diffusion. Host preprocessing, direct checks, individual single-qubit gates, feedback and physical implementation are outside the CX count. No physical processor was used. The original windows reuse recordings across model sizes.</p>
<p class="links"><a href="window_totals.csv">Window totals</a> · <a href="windows.csv">Individual windows</a> · <a href="coverage.csv">Exact fits and reuse</a> · <a href="layouts.csv">All layouts</a> · <a href="lowest_cx.csv">Lowest costs</a> · <a href="refresh.csv">Score refreshes</a> · <a href="resident.csv">Writable memory</a> · <a href="paths.csv">Paths</a> · <a href="checks.json">Cross-checks</a> · <a href="aer.json">Aer results</a></p>
<footer><span>AMPds Release 1 &nbsp; / &nbsp; Synthetic controls</span><span>Logical circuit simulation</span></footer>
</main>
<script>
const data=DATASET;
const families={paper_15:'AMPds · 15 loads',balanced:'Balanced',independent:'Independent bits',mixed:'Random prior'};
const names={packed:'Packed',block4:'Stage 4 block',tree:'XOR tree',row:'One-hot rows',bank2:'2 slots',bank4:'4 slots',bank8:'8 slots',bank16:'16 slots',structured:'Bit additions',partials:'Partial sums'};
const input=document.getElementById('case'), budget=document.getElementById('budget');
const fmt=x=>Math.round(x).toLocaleString('en-US'), pct=x=>(x*100).toFixed(1)+'%';
const key=r=>r.sample+'-'+r.n;
for(const r of data.filter(x=>x.layout==='packed'))input.add(new Option(families[r.sample]+' · '+fmt(r.n),key(r)));
input.value='balanced-512';
function render(){
  const rows=data.filter(r=>key(r)===input.value);
  const baseline=rows.find(r=>r.layout==='packed');
  const limit=budget.value==='base'?+baseline.qubits:budget.value==='all'?Infinity:+budget.value;
  rows.sort((a,b)=>a.mean_cx-b.mean_cx);
  const best=rows.find(r=>+r.qubits<=limit);
  const high=+rows[rows.length-1].mean_cx;
  document.getElementById('choice').textContent='Best layout · '+names[best.layout]+' · '+fmt(best.qubits)+' qubits · '+pct(+best.saving)+' saving against packed.';
  document.getElementById('rows').innerHTML=rows.map(r=>
    '<tr class="'+(r===best?'best':+r.qubits>limit?'over':'')+'"><td>'+names[r.layout]+'</td><td>'+fmt(r.qubits)+'</td><td>'+fmt(r.depth)+'</td><td>'+pct(+r.read_fraction)+'</td><td>'+fmt(r.mean_cx)+'</td><td class="bar"><i style="width:'+(100*r.mean_cx/high)+'%"></i></td></tr>').join('');
}
input.onchange=budget.onchange=render;
render();
</script></body></html>
"""


def write(folder):
    # Narrative and comparison tables refer to the frozen experiment.
    checks = json.loads((folder/'checks.json').read_text())
    if checks['coverage']['eligible']!=123054 or checks['misses'] or checks['trajectory_misses']:
        raise ValueError('Revisit the interpretation before rendering')
    if checks.get('aer_cases')!=8 or checks['matched_stage6_rows']!=10:
        raise ValueError('Run the optional Aer and Stage 6 checks first')
    keys = ('sample','n','layout','mean_cx','read_fraction','depth','qubits','saving')
    data = [{k:r[k] for k in keys} for r in read(folder/'layouts.csv')]
    (folder/'report.html').write_text(PAGE.replace('DATASET',json.dumps(data)),encoding='utf-8')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    write(ap.parse_args().out)
