# Frozen n-heptane low-temperature benchmark

## Secondary-score revision 3

On 2026-11-28 the owner ruled that every `OH*` ignition row is scored at its `d/dt max`.
This is revision 3 of the contract. The previous contract byte SHA-256 is
`8aa0c73cbfc59731655fcf5322cdd6b5ed119f8ab25a603b14557683933250d2` (revision 2). The
revision record keeps the revision-2 record verbatim in `previous_revision`, so the chain
stays checkable back to `7cd90d05…`.

**The fault.** Every IDT request appends the pinned FFCM-1 OH\*/CH\* submechanism, whose
quenching steps are reversible (`OH* + M <=> OH + M`). After ignition, OH\* therefore
settles on a flat equilibrium plateau with OH. In the frozen reactor (adiabatic, constant
volume, 1 s) that plateau holds within 0.03 % to the horizon, and integrator-level wiggles
on it decide the global maximum. The Shen 2009 records store `type: max`, so on 11 v_old
rows (Shen 2009-6 `:0,1,2,4,5,6,7,8,9,10,12`) the `max` pick landed 38–1 384× after the
main ignition, at 25 ms to 0.40 s. Two more (`:3`, `:11`) landed past 1 s and were refused
as `source_delay_outside_horizon`. Those rows carried most of the v_old − v_new gap that
revision 2's first scoring reported.

**The rule.** Every row whose ignition target is `OH*` (or its alias `OHV`) is scored at
the steepest rise of its trace (`d/dt max`), whatever criterion its record stores. This is
one uniform target rule, not a per-row list. In the frozen holdout it covers all 59 `OH*`
rows, all Shen 2009, all stored as `max`. `CH*` (115 rows, stored `d/dt max`), pressure
and every other target keep their stored criterion. Each row's output keeps the stored
criterion in `ignition_type` and states the applied one in `applied_ignition_type`. The
contract field `scoring.ohstar_ignition_criterion` must equal the worker's rule, or the
harness refuses to run.

**Identity.** The simulation lock's IDT criterion is now
`exact_target_and_source_definition_t3_v2_ohstar_ddt`, with
`criterion_by_target = {"OH*": "d/dt max"}`. Reports scored under
`exact_target_and_source_definition_t3_v1` keep that lock: they are not re-judged, their
checkpoints do not resume under the new lock, and they cannot be paired with new reports.
The lock is shared by every case, so the case-2 and case-3 lock SHA changes too; their
JSR section and scoring do not change.

**Authority.** The owner's ruling of 2026-11-28.

**Effect.** Measured by one re-score of both mechanisms with this revision's code (Cantera
3.2.0, row ceiling 3600 s), against the revision-2 reports. The paired gap uses the committed
`idt_separation` (10 000 replicates, seed 20261018):

| score | revision 2 | revision 3 |
| --- | --- | --- |
| v_old aggregate | 0.2951 (187/189) | 0.1688 (189/189) |
| v_new aggregate | 0.1574 (189/189) | 0.1540 (189/189) |
| v_old target 600–1000 K | 0.3038 (123/124) | 0.1741 (124/124) |
| v_new target 600–1000 K | 0.1370 (124/124) | 0.1322 (124/124) |
| gap v_old − v_new | 0.1367 [0.0655, 0.2154], 187 rows | 0.0148 [−0.0007, 0.0302], 189 rows |
| shock-tube gap | 0.160 [0.083, 0.246] | 0.0274 [0.0123, 0.0419] |
| RCM-ideal gap | −0.1318 [−0.1704, −0.0804] | unchanged |

- Primary gap 0.015, 95 % CI [-0.0007, 0.030], does not exclude 0; shock tubes favour v_new,
  RCM favours v_old.
- Only `OH*` rows moved. No pressure or `CH*` row changed, and the coverage gate passes for
  both mechanisms.
- **v_old:** the 11 plateau rows moved 97–99.9 % earlier. Shen 2009-6 `:3` and `:11`, refused
  before as `source_delay_outside_horizon`, are now scored. No other refusal changed. The other
  `OH*` rows moved by 7.7 % or less.
- **v_new:** Shen 2009-2 `:2,5,6,7` moved 20–39 % earlier. The other `OH*` rows moved by 6.9 %
  or less.
- **New pick ÷ ΔT 400 K time:** 0.943–1.038 on all 59 v_old `OH*` rows, and 0.962–1.123 on
  v_new. One v_new row lies outside 0.9–1.1: Shen 2009-2 `:8`, at 1.123. Its revision-2 pick
  was already at 1.143 (2.375 ms / 2.078 ms); the fix moved it toward the model's ΔT 400 K time.

## Secondary-score revision 2

Before any candidate was scored, the owner authorized revision 2 of this contract.
The previous contract byte SHA-256 is
`7cd90d0594f645257b4d268c0b6c21a74429a8e32e80686c2894e20d394c94e5`.
The revision record states the reason. Both `load_contract()` and the shared
`validate_contract_json()` check the entire document against a reviewed canonical
digest; editing a metric, pin, split or revision record without updating the reviewed
revision fails as `UNRECORDED CONTRACT CHANGE`. The model classes remain structural
validators for isolated test fixtures; production callers use these loading APIs.

The aggregate IDT metric below is unchanged. The additional **target-chemistry score**
uses the same mean absolute log10 delay ratio over **600 ≤ T ≤ 1000 K**, including
both boundaries. The frozen window contains **124 points**: 109 shock-tube and 15
RCM-ideal; 89 are at or below 900 K and 35 are above 900 K. The report retains separate
shock-tube and RCM-ideal scores, individual errors and refusals within this window.

Every typed IDT worker request, including baseline and candidate requests, installs
the same pinned FFCM-1 OH*/CH* submechanism. Native `OHV`, `CHV`, `OH*` and `CH*`
species and reactions involving them are replaced in the derived Cantera input.
Ground-state species records and reactions are preserved. For the frozen v_new this
replaces two species and 25 reactions; v_old has no native excited chemistry to remove.
The common addition is two species and 25 reactions, with explicit local units.
Missing ground-state dependencies, conflicting compositions or a ground-state reaction
using a replaced species as collider stop conversion for owner review.

Source: Smith, Tao and Wang, FFCM-1 (2016), retrieved 2026-11-06 from the
[official release](https://web.stanford.edu/group/haiwanglab/FFCM1/pages/download.html).
Only the extracted excited species/reactions are distributed, in
`carmel/data/ffcm1_excited.json` (SHA-256
`49d61ec0c538eca831336d2ab316a0dbed212b6f4d44fa10082ab7ca071e918b`).
Its provenance records the complete reaction list and both upstream pins:

| File | SHA-256 |
| --- | --- |
| [mech-FFCM1](https://web.stanford.edu/group/haiwanglab/FFCM1/download/mech-FFCM1) | `a0ec06a8ed857a4eb5e4a844100515e5e113f6e45ebb88119f18b7794656a7cb` |
| [thermdat](https://web.stanford.edu/group/haiwanglab/FFCM1/download/thermdat) | `b346582aba5a59776f33e0c6188d271832278a89b55d9a6e2d62bf379ffc799e` |

Stored ignition definitions are retained (revision 3 scores `OH*` rows at `d/dt max`;
see above). A shared resolver accepts only the
`OH*` ↔ `OHV` and `CH*` ↔ `CHV` aliases; an unknown excited label remains refused.
The pin and aliases enter the simulation lock, and the augmented mechanism enters
the checkpoint identity. Reports record every replaced and appended reaction.
More than 58 non-solver shock-tube refusals fail the coverage gate; numerical solver
failures, crashes and deterministic step exhaustion are reported separately. The
existing requirement to score at least 12 of the 15 RCM-ideal points is retained.

This benchmark tests whether a mechanism revision process recovers five documented
low-temperature reaction types for **n-heptane**. Structural recovery is the primary
score. Improvement in held-out ignition delay is secondary. Korcek chemistry is carried
separately for speciation, and never earns ignition or primary credit.

The frozen data are [contract.json](https://github.com/DanaResearchGroup/Carmel/blob/main/benchmarks/n-heptane-low-t/contract.json);
[schema.json](https://github.com/DanaResearchGroup/Carmel/blob/main/benchmarks/n-heptane-low-t/schema.json) is generated from
`carmel.benchmarks.n_heptane.Contract`. Python validation rejects changed totals,
missing species, guessed structures, crossed study groups, unsafe file paths and
incorrect credit scopes. All molecular matching requires Carmel's `agents` extra.

## Mechanism and structure pins

| Endpoint | Source | Retrieved | SHA-256 | Unique species / reaction entries |
|---|---|---|---|---|
| v_old | [LLNL n-heptane v3.1](https://combustion.llnl.gov/sites/combustion/files/nc7_ver3.1_mech.txt) | 2026-10-02 | `ea0980fcb6415b0508dd31fbab2e3f765bc01b10783fb9455baf906e61c68089` | 654 / 2827 |
| v_new | [NUIG 2016 n-heptane](https://nuigalway.ie/media/researchcentres/combustionchemistrycentre/files/mechanismdownloads/n-heptane/nc7_16mech.dat.txt) | 2026-10-02 | `9f6bc7101d34d7cea07e1cf90d05648e5f54f8cf8ae5de0176b0d7987d7e734e` | 1268 / 5336 |

A reaction entry is one CHEMKIN equation/Arrhenius record; reversible equations count
once, and duplicate/pressure-dependent entries retain their own source line. v_old has
658 species tokens but only 654 unique labels. No full mechanism, thermochemistry,
glossary PDF or ChemKED observation bytes are distributed in this change.

`Pin.verify(downloaded_bytes)` fails with **PIN CHANGED** if the exact byte count or
SHA-256 changes. Structure support files have their own retrieval date, URL, size and
hash in `support_sources`, so updating a live download cannot silently change the map.
The reproduction verifies those support pins before accepting its result.

### Historical identity: UNVERIFIED

The retrieved releases are **not proven to be the publication-era files**. LLNL's file
header dates v3.1 to 2012-03-30 and explains a March 2012 correction to v3.0, dated
2009-12-11. The [LLNL release page](https://combustion.llnl.gov/mechanisms/alkanes/n-heptane-detailed-mechanism-version-3)
associates v3.1 with Mehl2011 but describes bug fixes; this does not authenticate a
2011 file.

The [Zhang2016 manuscript](https://researchrepository.universityofgalway.ie/bitstreams/42402629-3058-4da5-b679-e9c36af2dd15/download),
Chemical Kinetic Mechanism, manuscript pp.6–7, describes an updated C0–C4 base and
NUIG pentane/n-hexane submechanisms, refined rate rules and updated thermochemistry.
It does not establish the retrieved LLNL v3.1 as its parent. The census archives and
mechanism headers were inspected for a separately identified publication-era
v3.0/Mehl2011 model; none was established. No authenticated publication-era old model
was found to fingerprint. The author glossary's PDF creation date, 2016-02-19, supplies
contemporaneous structure evidence, not mechanism parentage.

This contract defines a reproducible **cross-group file contrast**. It does not assert
a direct Mehl2011-to-Zhang2016 historical patch or first discovery of these classes.

## Mapped ground truth

Every member reaction and each participating species' SMILES are explicit in the
contract. The following totals were reproduced from all 5,336 v_new reaction entries,
then compared structurally against the 2,827 v_old entries. These are **n-heptane
seven-carbon source reactions**; lower-carbon homologues in the same large mechanism
are outside this case.

| Type | Member entries | Fully resolved entries | Resolved unique member species | Example |
|---|---:|---:|---:|---|
| G1: alternative OOQOOH H shift to P(OOH)₂ | 77 | 77 | 63 / 63 | `C7H14OOH1-3O2 ⇌ C7H13Q13-5` |
| G2: P(OOH)₂ → hydroperoxy cyclic ether + OH | 77 | 77 | 91 / 91 | `C7H13Q13-2 ⇌ C7H13O12-3OOH + OH` |
| G3: P(OOH)₂ → olefinic hydroperoxide + HO₂ | 26 | 26 | 39 / 39 | `C7H13Q13-2 ⇌ C7H13-1D3OOH + HO2` |
| G4: direct OOQOOH concerted HO₂ elimination | 26 | 26 | 32 / 32 | `C7H14OOH1-3O2 ⇌ C7H13-2D1OOH + HO2` |
| G5: P(OOH)₂ fragmentation | 34 | 34 | 75 / 75 | `C7H13Q13-5 → C3KET13 + C4H8-1 + OH` |
| G6: Korcek, speciation only | 4 | 4 | 10 / 10 | `C7KET13 → CH3COOH + PC4H9CHO` |

The primary paper locations are Zhang2016 Chemical Kinetic Mechanism / Low temperature
mechanism / Fig.1 for G1–G5, and Results and discussion → Jet-stirred reactor data,
manuscript p.14 lines12–15 for G6. G1–G5 are related channels of one extension family,
not five independent historical discoveries. The raw mechanism class tags corroborate
the mapping; the matcher never consumes those tags or NUIG labels.

### Structure derivation and uncertainty

The [author species glossary](https://c3.universityofgalway.ie/media/researchcentres/combustionchemistrycentre/files/mechanismdownloads/n-heptane/glossary_nheptane.pdf)
contains a row for each of v_new's 1,268 labels. Extraction normalizes the PDF's Unicode
hyphen to ASCII and reads the SMILES column next to its formula and InChI. All member
species have valid, directly sourced structures. Invalid non-member glossary strings
are refused; they are not repaired by guessing. Canonical comparison omits unassigned
stereochemistry and preserves radicals, connectivity and stoichiometric multiplicity.

All 654 old species are inventoried against the independently pinned
[LLNL v3.1 thermochemistry](https://combustion.llnl.gov/sites/combustion/files/n_heptane_v3.1_therm.dat.txt).
432 have established structures; the remaining 222 are explicitly **UNRESOLVED**,
with formula evidence retained. Shared labels are accepted only where their sourced
SMILES agrees with the old thermochemistry formula.

The tested old-label grammar `N?CnKETij` denotes an unbranched n-carbon chain with a
carbonyl at position i and hydroperoxide at j, numbered from the named chain end.
`N` denotes the normal chain; i and j must be distinct and within the chain. For example,
`NC7KET13` generates `C(=O)CC(OO)CCCC`, identical to the glossary's `C7KET13` graph.
The test checks all 18 old n-C7 KET isomers against the explicit map, and refuses unknown
or impossible labels. No other unresolved label receives a guessed SMILES.

### Structural class rules and absence proof

The executable rules are in `carmel.benchmarks.structure.classify`. They accept either
net-reaction orientation, require elemental balance including hydrogen, and inspect
molecular graphs:

- **OOQOOH:** a linear seven-carbon chain with one C–O–OH, one C–O–O•,
  one oxygen radical and no carbon radical, carbonyl, alkene or ether ring.
- **P(OOH)₂:** a linear seven-carbon chain with two C–O–OH groups and one
  carbon radical on a carbon bearing neither OOH group, with no carbonyl, alkene or ether ring.
- **G1:** OOQOOH becomes a single P(OOH)₂ molecule.
- **G2:** P(OOH)₂ becomes one closed-shell C7 cyclic ether retaining one OOH,
  plus exactly OH.
- **G3/G4:** P(OOH)₂ / OOQOOH respectively becomes one closed-shell C7
  alkene retaining one OOH, plus exactly HO₂.
- **G5:** P(OOH)₂ produces at least two carbon-containing fragments; all elements
  and product multiplicities must be retained.
- **G6:** a closed-shell C7 ketohydroperoxide produces exactly two closed-shell
  carbon-containing molecules, one acid and an additional carbonyl.

These are net structural classes, not claims that an experimental observable uniquely
identifies a transition state. Tests reject ordinary QOOH cyclic-ether formation,
RO₂ ⇌ QOOH, conventional ketohydroperoxide formation (including its two-step α-hydroperoxy intermediate), branched/shorter-carbon
analogues, invalid structures and unbalanced reactions.

Absence is not inferred from NUIG labels. First, old species' **thermochemistry formulas**
exhaustively select every possible C7H15O4 or C7H14O3 source; all such species have
established graphs. The C7H15O4 candidates are 18 OOQOOH species, with no P(OOH)₂;
the C7H14O3 candidates are the 18 mapped ketohydroperoxides. Next, canonical reaction
signatures compare both sides, ignoring labels, rate parameters and direction while
retaining multiplicities. There are 1,689 distinct fully mapped old signatures.
Finally, every partially mapped old equation is compared by side cardinalities and
formula multisets; no unresolved equation can be a chemically identical member. An
unresolved formula-compatible comparison stops reproduction with NEEDS-INPUT.

## Frozen whole-study split

ChemKED is pinned to commit `606005bfc8f5214b3f0b5ca7300a96a82815c2ae` of
`pr-omethe-us/ChemKED-database`. The adopted split preserves the census freeze timestamp
2026-10-02T04:33:18.068272+00:00. Each study ID, DOI where supplied, source path,
Git blob hash, SHA-256, point count and reactor flag is in the contract. Burcat1981 has
no DOI in the supplied census; its named study group and blob pins remain explicit.

| Set | Studies | Files | IDT points | Below 750 K | 750–900 K inclusive |
|---|---:|---:|---:|---:|---:|
| Development | 10 | 45 | 521 | 20 | 39 |
| Holdout | 6 | 24 | 189 | 26 | 63 |

Development: Burcat1981, Ciezki1993, Colket2001, Fieweger1997, Gauthier2004,
Heufer2010, Horning2002, Smith2005, Vermeer1972 and Zhang2016.
Holdout: Di Sante2012, Hartmann2011, Herzler2005, Karwat2013, Shen2009 and
Vandersickel2012. The Duisburg studies and Zürich collaboration stay together.
These are whole-study assignments; temperature bins are coverage proxies, not a claim
that each point lies on a measured NTC branch.

The **15 RCM points** (12 Di Sante and 3 Karwat) have no supplied volume history.
Every one has a zero-based point index in `rcm_ideal_points`. Simulate them with the
supplied T/p as ideal constant-volume reactors and report them on their own line;
do not invent compression histories or a heat-loss correction. The other 174 holdout
points are shock-tube observations.

`load_split(contract, root=Path('path/to/chemked'))` rechecks exact Git blobs and
SHA-256 hashes, actual YAML point counts and temperature bins, and all RCM flags.
Without a root it uses Carmel's pinned ChemKED manifest and cache/fetch machinery;
a caller-supplied fresh fetch is accepted only after the same hash checks. Changed
bytes fail before use. Committed tests use synthetic observations and six tiny
reaction-line excerpts, without network access.

## Credit, metrics and locking

Classify the **RMG-generated baseline** structurally first. A type already present
receives baseline coverage, with zero revision credit for that type. The revision score
is `|candidate_types − baseline_types| / 5`; baseline coverage and total candidate
coverage are reported separately over the same five types. A proposed balanced net
reaction accepted by a class rule recovers its type once. Duplicate kinetic entries,
more proposed members and rate fitting cannot increase that type's credit.

G5 is structurally distinguishable in the supplied matcher and remains a separate
unit. If another declared matcher cannot distinguish it from G1, group G1/G5 into one
union type **before candidate locking**, apply the same grouping to baseline and
candidate, and use four units and denominator 4. G6 is excluded in both modes; its
structural coverage belongs only to a separate speciation report.

For IDT, use `mean(abs(log10(tau_sim / tau_exp)))`, in identical units and with the
stored ignition definition. Both delays must be finite and positive. Equal point
weights apply. Report separate shock-tube and RCM-ideal means, their scored/189
coverage broken down by group, per-point errors, and every refusal with its point ID.
Improvement is **baseline error minus candidate error on identical eligible point IDs**,
reported per reactor group; do not compare means from different successful subsets.
Do not treat a reduced successful subset as improved benchmark coverage.

No numeric holdout n-heptane speciation data are frozen here: its metric is **UNAVAILABLE**,
not a zero error. Future acquisition requires a separately versioned source and
study-level assignment/metric frozen before search. Zhang2016 JSR observations remain
development. Uncalibrated signals and figure-only observations are unscored.

A missing ignition definition, unsupported units, invalid observation, solver failure,
nonpositive/nonfinite simulated delay or failure to ignite within the predeclared
horizon is an explicit refusal. Missing/conflicting structures make the affected
reaction unscored. Hash drift, unreproduced split counts or unresolved eligible old
species fail the benchmark; they cannot be silently dropped. Report resolved entry
and species counts, baseline/candidate type coverage and all observable refusals.

Before **one** holdout evaluation, record the candidate, baseline and contract SHA-256,
matcher/version and G5 grouping, simulator/version, ignition definitions and time
horizon. Lock all of these after development. The single evaluation retains failures
and refuses holdout-driven retries, tuning, searches or point exclusions.

## Leakage limits

The contract concretizes the census risks:

- Keep all Zhang2016 observations in development, including later acquired JSR data.
  Older holdout studies were already seen by v_new's authors. This is search-time
  separation, not historically blind validation; independent labs do not erase exposure.
- Keep v_new mechanism bytes, mapped truth and its labels out of the revision agent's
  prompts, pathway proposals, retrieval indexes and search tools. Only the evaluator
  consumes truth after locking. Label any truth-exposed experiment separately.
- Distinguish chemistry additions from rate/thermochemistry tuning; weak ignition
  sensitivity and bulk speciation cannot uniquely establish structural recovery.
- Record RMG generator settings and actual baseline structural coverage. Existing
  families earn baseline credit. Declare any multistep-to-net Korcek matcher in advance.
- Preserve source DOI/study grouping, byte pins and response meanings. Histories are
  not IDT points and speciation cells are not independent experiments. Figure-only
  and uncalibrated observations require a named numeric source before use.
- Retain UNVERIFIED historical identity and the RCM idealization with all reports.
  A changing live file or a different publication-era release needs a new contract.

The current delivery does not generate an RMG baseline, run RMG/T3, simulate mechanisms,
choose another case or score a revision candidate.

## Reproduction

The committed `benchmarks/n-heptane-low-t/reproduce.py` script takes the census checkout,
support-file directory and whole-study split report as arguments. Existing mechanism and
support files are verified against the contract pins before use. If a pinned mechanism or
support file is absent, `--download-dir` downloads it from the URL in `contract.json` and
verifies its byte count and SHA-256 before use. The ChemKED checkout must contain the
pinned commit because its split files are verified by Git blob and SHA-256.

The glossary audit also requires Poppler's `pdftotext` command to be installed and available
on `PATH`.

From the repository root, run:

```bash
uv run python benchmarks/n-heptane-low-t/reproduce.py \
  --census-root path/to/i116-alkane-census \
  --support-root path/to/i117-contract \
  --split-report path/to/R-032a_n-heptane-study-split_2026-10-02.json \
  --download-dir path/to/n-heptane-downloads
uv run pytest
uv run ruff check
uv run ruff format --check
uv run mypy carmel Carmel.py
```

The reproduction reparses the untouched census mechanism texts and author glossary,
rebuilds the old structural/formula audit and all member lists, checks the committed
map against those results, verifies all mechanism/support hashes and reproduces the
frozen split from actual ChemKED bytes. It runs no chemical kinetics calculations.
The schema and committed offline tests remain usable independently of that research
archive; re-acquiring mechanism/support files must reproduce their pins.
