# RescueWay — Revision Changes

Every drawback raised in the review PDF, what was done about it, and
where the evidence lives. Nothing below is a rewording: every claim in
the revised paper traces to a JSON file in `backend/research/results/`
produced by a script in `backend/research/`, and the tables and macros in
the paper are generated from those files by `render_tables.py` and
`make_macros.py` — a number that appears in the paper but not in a result
file is impossible by construction.

## The discovery that reframed everything

While rebuilding the evaluation, a **benchmark-invalidating bug** was
found in `backend/sumo/sumo_adapter.py`: the zone-to-traffic-light-link
mapping had approaches 1 and 2 swapped relative to the network that
`netconvert` actually produced. Every command to serve Zone 1 turned Zone
2's approach green, and vice versa. TraCI accepts any correctly sized
phase string, so nothing ever raised an error, and the failure pattern
(roughly half of emergencies mishandled) is indistinguishable from an
under-trained policy. The diagnostic was the perfect-information oracle
recording 100% "accuracy" alongside **108.8 s** of ambulance delay — an
oracle cannot be both perfectly correct and ineffective.

The mapping is fixed, and `SUMOAdapter._verify_link_mapping()` now
asserts it against `getControlledLinks` on every construction, so the
fault cannot silently return. **Every SUMO-native number in the original
draft was measured on the broken mapping and is superseded.** The revised
paper reports this openly as a contribution (Section IV); silently
replacing the numbers would have been indefensible.

## Drawback-by-drawback

| # | Review drawback | Resolution | Evidence |
|---|---|---|---|
| 1 | **Safety shield overrides RL, makes it irrelevant** (critical) | Measured, not argued. The same shield was run over six wrapped policies (Random → DQN), 30 seeds. Emergency outcomes are equalised *exactly* (all pairwise differences 0, all n.s.); congestion outcomes belong entirely to the policy (DQN+Shield vs Random+Shield: queue d=1.48, reward d=4.19, p<0.001, power 1.00). Override rate falls 53.0% → 0.0% from Random to DQN: a converged policy earns the guarantee unaided. | `study3_shield.json`, paper §V-B, Table II, Fig. 2 |
| 2 | **Environment gap: 84.6% SUMO vs 35.0% simplified** (critical) | The gap was an artifact of the link bug. Full 2-agents × 3-training-regimes × 2-eval-environments transfer matrix: no configuration shows a significant gap (largest \|Δ\| 8.1 pp, all p>0.06). The simplified-trained agents transfer *into* SUMO at 92–98%. | `study2_domain_gap.json`, paper §V-F |
| 3 | **Reward ablation counter-intuitive, unresolved, underpowered** (critical) | Re-run at 30 paired seeds with held-out evaluation seeds. The counter-intuitive delay effect does **not** replicate (p_Holm=0.058); what replicates is the mechanism: the delay-shaping term suppresses switching (d=−0.73), lengthens queues (d=1.99), and lowers reward (d=−3.49), all significant at power ≥0.97. Resolved: the term does not achieve its purpose and costs congestion performance. | `study4_ablation.json`, paper §V-D |
| 4 | **Underpowered stats: n=5 for Dueling+PER, Levene p=0.10–0.40** (major) | Re-run at 30 training seeds per architecture. Emergency-accuracy cross-seed σ falls 2.4 → 0.7 (variance ratio 13.2, Levene p=0.029, Bartlett p<0.001); reward variance unchanged (Levene p=0.987). Central tendency indistinguishable. The variance-reduction claim is now confirmed on one metric and honestly bounded on the other. | `study5_architecture.json`, paper §V-E, Fig. 4 |
| 5 | **No external baseline** (major) | Two published methods implemented from their published rule sets: SOTL (Cools, Gershenson & D'Hooghe 2013) and a Webster (1958) fixed-time plan with demand-derived cycle and splits; Max-Pressure (Varaiya 2013) retained. All evaluated through the same runner over the same 30 seeds. | `research/baselines.py`, `study1_flagship.json`, Table I |
| 6 | **Tabular 4320 states → severe perceptual aliasing** (major) | Measured instead of asserted: 7.28% of decisions fall in cells where the continuous-state DQN acts differently; 19.3% of visited cells contain conflicting actions; only **6.0%** of the 4320 states are ever visited — the real problem is over-provisioning, not aliasing. | `study6_aliasing.json`, paper §V-H |
| 7 | **Arduino firmware never compiled or run** (major) | Real avr-gcc cross-compile for ATmega328P against the official Arduino AVR core, `-Wall -Wextra -Werror`, 0 warnings, linked to a flashable hex: 6318 B flash (19.3%), 377 B SRAM (18.4%). Build is scripted and reproducible. Still not hardware-in-the-loop, and the paper says so. | `research/study7_firmware.sh`, `study7_firmware.json`, paper §V-H |
| 8 | **Synthetic noise not calibrated** (moderate) | GPS zone-misclassification probability now *derived geometrically* from published urban GNSS horizontal-error scales (1.6 m light-urban fusion; 47.9 m RMS low-cost single-frequency deep-canyon) and the corridor geometry: P=0.000 / 0.317 / 0.867. Headline finding: the shield's guarantee is about control, not perception — shielded accuracy collapses to 13.7% in the deep-canyon regime, identically to the unshielded policy. | `study10_noise.json`, paper §V-C, Fig. 3 |
| 9 | **Single intersection, no generalization claim** (moderate) | Within-scope generalisation now measured: the field evaluated, unretrained, across low / high / asymmetric `rush_hour` demand (held out of training). DQN holds 98.8–100% raw across all three. Cross-network generalisation remains honestly out of scope (paper §VI). | `study11_demand.json`, paper §V-G, Fig. 5 |
| 10 | **Explainability not evaluated for faithfulness** (moderate) | Deletion-curve test plus exact single-feature ablation ground truth: Spearman ρ=0.467 (p=0.044), deletion area 0.140 above random. Reported as "better than chance, not a faithful account" — the dashboard framing the review asked for. | `study8_explainability.json`, paper §V-H, Fig. 6 |
| 11 | **Composite weights arbitrary** (moderate) | 10,000 Dirichlet-sampled weightings over the metric simplex: top-ranked controller stable in 90.1% of draws, full ordering survives only 26.4%. Paper therefore reports per-metric results and treats only the top-rank claim as weight-robust. | `study9_composite.json`, paper §V-H |
| 12 | **Inconsistent delay data, mixed environments in one table** (minor) | Structurally impossible now: one episode runner (`research/harness.py`), one metric definition set, one environment per study. SUMO ambulance delay is the measured TraCI waiting time for every controller in every table. | `research/harness.py`, paper §III-D |
| 13 | **Overly long abstract** (minor) | Rewritten: one paragraph, leads with the three central results. | paper abstract |
| 14 | **Defensive framing, honesty over results** (minor) | The revised paper has results to report, so the honesty is load-bearing rather than apologetic: the bug, the shield decomposition, and the perception-conditionality of the guarantee are the contributions. | throughout |

## Additional fixes made along the way

- `rl/environment.py`: ambulance trips still in flight at the episode
  boundary were silently dropped from the delay metric; now recorded at
  their boundary state.
- `research/baselines.py` (Webster): first implementation computed green
  times in seconds and used them as decision steps — a 5× inflation that
  made the baseline a strawman. Units are now explicit and
  per-environment.
- `evaluation/statistical_analysis.py`: identical paired vectors
  (all-zero differences) produced a NaN t-statistic that propagated to a
  spurious "significant, p=0.0" verdict; now handled as an exact-tie
  case. All affected families recomputed from stored raw seeds
  (`research/restat.py`) without re-running simulations.
- `research/harness.py`: under zone noise, the shield initially still
  read the *true* ambulance zone — ground truth the deployed pipeline
  would not have. The reported zone now feeds both the policy and the
  shield; correctness is scored against the true zone.

## Honest limitations that remain (and are stated in the paper)

- SUMO-native training arms run at 3 seeds × 150 episodes (SUMO training
  costs ~1500× more per episode than the simplified environment); they
  are reported as 3-seed results and never pooled with 30-seed studies.
- One synthetic intersection; demand not calibrated to measured counts.
- Single ambulance per episode with reliable detection makes the
  emergency sub-problem easy — the clean-condition 100% is evidence the
  task is tractable, not that the controller is deployable.
- Firmware compiled, never run on hardware.
- All techniques are established methods applied; the contribution is
  the evaluation, not an algorithm.

## Reproducing everything

```bash
cd backend
export SUMO_HOME=<sumo install>; export PATH=$SUMO_HOME/bin:$PATH
export PYTHONPATH=.
python3 research/train_all.py          # trains all checkpoints (~40 min)
bash    research/run_studies.sh        # studies 1,3,10,2,6,8,9,4,5
bash    research/study7_firmware.sh    # firmware cross-compile
python3 research/study11_demand.py     # demand generalisation
python3 research/restat.py             # recompute stat families
python3 research/make_macros.py        # LaTeX macros from JSON
python3 research/render_tables.py      # LaTeX table bodies from JSON
cd research/tables && python3 build.py # compile paper_build.pdf
python3 make_docx.py                   # Word export
```
