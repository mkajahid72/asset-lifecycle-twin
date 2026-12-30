# asset-lifecycle-twin

**A lightweight digital-twin style asset register with condition forecasting
and lifecycle-cost planning for infrastructure assets.**

`assettwin` keeps a simple register of infrastructure assets (pavement
sections, bridges, utility mains in an industrial park or along a highway
corridor), forecasts how their condition deteriorates, and works out what
maintenance strategy and annual work program give the lowest lifecycle cost
within a budget.

## The problem it addresses

Owners of industrial parks, economic zones and road corridors hold assets
whose upkeep is funded year by year. Money is typically spent on whatever is
in the worst condition ("worst-first"), which is rarely the cheapest strategy
over the life of the assets: timely preventive work on assets in fair
condition often avoids much more expensive reconstruction later. To argue for
a different strategy the owner needs numbers:

- how will condition develop if nothing is done, and how long until assets fail?
- what does each maintenance strategy cost over 20 years, in present value,
  including the cost borne by users of deteriorated assets?
- with this year's budget, which treatments should be done first?

`assettwin` produces those numbers from a CSV inventory and a JSON parameter file.

## Background

The package implements, in a deliberately small and transparent form, asset
management ideas discussed in the author's article *"Role of Digital Twins and
BIM in U.S. Highway Infrastructure Enhancing Economic Efficiency and Safety
Outcomes through Intelligent Asset Management"* (American Journal of Advanced
Technology and Engineering Solutions, 2023): keeping a digital record of each
asset's state and using it to forecast condition and plan interventions.

It is a **planning model**. It is *not* a BIM or IoT integration: it does not
read BIM models, sensor feeds or geometry, and the "twin" is a condition state
per asset that the user updates from inspections.

Related work by the author: *"Artificial Intelligence and Digital Twins in
Smart Real Estate Asset Management: A Framework for Sustainable Urban
Development"* (American Journal of Data Science and Analytics, 2026).

## What it computes

Condition is recorded on a five-state scale: 1 = as new, 2 = good, 3 = fair,
4 = poor, 5 = failed. All formulas below are implemented in `src/assettwin/`
and covered by tests.

### 1. Markov deterioration forecast

Each asset type has an annual transition matrix `P` (`P[i][j]` = probability
of moving from state *i* to state *j* in one year without treatment). With
`x_0` the current state distribution of an asset:

```
x_t = x_0 P^t
```

Network and per-type distributions are averages of the asset distributions
weighted by replacement cost. The **condition index** of a distribution is

```
CI = 100 * (5 - E[state]) / 4        (100 = all as new, 0 = all failed)
```

### 2. Expected remaining service life

Treating the failed state as absorbing, let `Q` be `P` restricted to the other
states. The fundamental matrix and the expected number of years until failure
from each state are

```
N = (I - Q)^-1,      t = N 1
```

(If failure is not certain from some state the result is infinite and shown
as "never".)

### 3. Estimating a transition matrix from inspections

From pairs of inspections of the same asset one year apart, with `n_ij` the
number of observed moves from state *i* to state *j*, the maximum-likelihood
estimate is

```
p_ij = n_ij / sum_k n_ik
```

Pairs in which condition improved are excluded by default (the asset is
assumed to have been treated). A state with no observations gets the row
"stay in state" and a warning.

### 4. Lifecycle cost of a policy

Each year `t = 0 .. H-1`: the asset is in state `s`; an action `a` (nothing,
or an applicable treatment) is taken at cost `c(a)` and moves it to state
`s'`; the annual cost of state `s'` is incurred; the asset then deteriorates
according to row `s'` of `P`. For an asset with quantity `q`, replacement
cost `R` and criticality weight `w`:

```
c(a)        = unit_cost_a * q + cost_fraction_a * R
g(s)        = q * (agency_cost[s] + w * user_cost[s])           annual cost in state s
terminal(s) = terminal_cost_fraction[s] * R                      liability at the horizon

NPV = sum_{t=0}^{H-1} E[ c(a_t) + g(s'_t) ] / (1 + r)^t  +  E[ terminal(s_H) ] / (1 + r)^H
```

Four policies are compared:

| Policy | Rule |
| --- | --- |
| `do-nothing` | Never treat. |
| `worst-first` | Treat assets in state >= `worst_first_min_state` with the most restorative applicable treatment; worst condition first. |
| `threshold` | The state -> treatment mapping given per type in `threshold_policy`. |
| `optimal` | The dynamic-programming optimum below. |

### 5. Optimal policy by dynamic programming

For each asset, backward induction over years and states with `beta = 1 / (1 + r)`:

```
V_H(s)    = terminal(s)
Q_t(s, a) = c(a) + g(s') + beta * sum_k P[s'][k] * V_{t+1}(k),     s' = state after action a
V_t(s)    = min_a Q_t(s, a)
```

`V_0(current state)` is the minimum expected lifecycle cost; it is a lower
bound on the cost of every other policy in the same model.

### 6. Budget-constrained work program

The optimum above ignores the budget. For the coming year, every asset whose
optimal action in its current state is a treatment `a*` becomes a candidate with

```
benefit = Q_0(s, none) - Q_0(s, a*)      expected NPV saved by treating now instead of
                                         waiting a year (net of the treatment cost)
BCR     = benefit / c(a*)
```

Candidates are ranked by BCR and funded in that order while they fit in the
annual budget (an item that does not fit is skipped and cheaper ones further
down may still be funded). The total never exceeds the budget.

### 7. Policy comparison under the budget

Because the budget couples the assets, the four policies are compared by a
seeded Monte Carlo simulation of the whole network: each year the policy
nominates treatments, they are funded in the policy's priority order until
the budget is used, and each asset then deteriorates by a random draw from its
transition matrix. Reported per policy: mean NPV, mean annual spend, mean
annual **backlog** (cost of nominated treatments that could not be funded),
and the network condition index by year.

## Install

Requires Python 3.10+ and NumPy.

```
git clone https://github.com/mkajahid72/asset-lifecycle-twin.git
cd asset-lifecycle-twin
pip install -e .
```

## Quickstart

All files in `examples/` are **synthetic and illustrative**: an invented
register of 28 assets for a fictional industrial park, invented transition
probabilities and costs, and inspection records that are random draws from
those invented matrices (`examples/generate_inspections.py` regenerates them).
None of it is real project, agency or inspection data, and the numbers below
say nothing about any real network.

The outputs below were produced by running the commands as
`python -m assettwin.cli ...`.

### Forecast

```
assettwin forecast examples/assets.csv --config examples/config.json
```

```
============================================================================================
ASSET CONDITION FORECAST - no intervention (Markov deterioration)
============================================================================================
Note    : SYNTHETIC, ILLUSTRATIVE PARAMETERS ONLY. Transition probabilities, costs and treatments are invented to demonstrate the tool; they are not calibrated to any real network or inspection data.
Network : 28 assets, 3 types, replacement value 28,905,000
States  : 1 = as new, 2 = good, 3 = fair, 4 = poor, 5 = failed

1. NETWORK CONDITION BY YEAR (share of replacement value in each state)
--------------------------------------------------------------------------------------------
Year      S1      S2      S3      S4      S5  Poor+failed  Condition index
   0    9.0%   31.9%   33.5%   19.3%    6.2%        25.5%             54.5
   1    7.8%   28.5%   32.2%   21.2%   10.2%        31.4%             50.6
   2    6.8%   25.5%   30.6%   22.4%   14.7%        37.1%             46.8
   3    6.0%   22.8%   28.9%   22.9%   19.5%        42.4%             43.2
   4    5.3%   20.4%   27.1%   22.9%   24.4%        47.3%             39.8
   5    4.6%   18.2%   25.2%   22.6%   29.3%        51.9%             36.6
  10    2.6%   10.7%   17.1%   18.2%   51.4%        69.6%             23.7
  15    1.5%    6.4%   11.3%   13.2%   67.5%        80.7%             15.3
  20    0.9%    4.0%    7.5%    9.3%   78.3%        87.6%             10.0

2. CONDITION INDEX BY ASSET TYPE (100 = as new, 0 = failed)
--------------------------------------------------------------------------------------------
Year        pavement          bridge      water_main
   0            51.7            57.1            54.6
   1            46.3            54.1            51.4
   2            41.1            51.3            48.1
   3            36.3            48.6            44.9
   4            31.8            46.0            41.8
   5            27.6            43.4            38.8
  10            12.9            32.2            26.1
  15             5.5            23.3            17.1
  20             2.2            16.5            11.0

3. EXPECTED YEARS UNTIL FAILED STATE, BY STARTING STATE
--------------------------------------------------------------------------------------------
Type               from S1   from S2   from S3   from S4   from S5
pavement              16.9      11.9       7.3       3.3       0.0
bridge                37.5      25.0      15.0       6.7       0.0
water_main            30.0      20.0      11.7       5.0       0.0

4. ASSETS CLOSEST TO FAILURE (expected remaining service life, years)
--------------------------------------------------------------------------------------------
Asset   Name                              Type           State   Age  Remaining
PV-06   Access corridor - km 2 to 3       pavement           5    19        0.0
WM-07   Effluent rising main              water_main         5    33        0.0
PV-03   Main spine road - section 3       pavement           4    14        3.3
PV-10   Internal road D                   pavement           4    15        3.3
PV-13   Service road east                 pavement           4    16        3.3
WM-03   Distribution loop A               water_main         4    26        5.0
BR-03   Corridor overpass south           bridge             4    31        6.7
PV-02   Main spine road - section 2       pavement           3     9        7.3
PV-04   Access corridor - km 0 to 1       pavement           3    10        7.3
PV-09   Internal road C                   pavement           3    11        7.3
... 18 more assets in the JSON export
```

### Plan

```
assettwin plan examples/assets.csv --config examples/config.json --budget 2000000 --csv program.csv
```

```
============================================================================================
LIFECYCLE COST PLAN - policy comparison and work program
============================================================================================
Note    : SYNTHETIC, ILLUSTRATIVE PARAMETERS ONLY. Transition probabilities, costs and treatments are invented to demonstrate the tool; they are not calibrated to any real network or inspection data.
Network : 28 assets, 3 types, replacement value 28,905,000
Settings: horizon 20 years, discount rate 4.0%, treatment budget 2,000,000 per year

1. EXPECTED LIFECYCLE COST WITHOUT A BUDGET LIMIT (exact, discounted NPV)
--------------------------------------------------------------------------------------------
Policy               Total NPV   of which treatments   vs do-nothing
do-nothing          39,919,793                     0            0.0%
worst-first         24,718,945            19,421,909          -38.1%
threshold           18,096,075            11,716,323          -54.7%
optimal              8,928,899             8,042,486          -77.6%
  optimal = per-asset finite-horizon dynamic programme; it is a lower bound for the others.

2. WITH THE ANNUAL BUDGET (Monte Carlo, 200 runs, seed 1)
--------------------------------------------------------------------------------------------
Policy                Mean NPV      Std dev   Avg spend/yr  Avg backlog/yr  Final CI  Final poor
do-nothing          40,026,125    2,313,852              0               0       9.8       87.8%
worst-first         25,010,743    2,031,475        856,335       5,397,631      55.6       28.6%
threshold           19,094,213    1,625,609        773,263         607,855      63.9        8.0%
optimal              9,778,569    1,035,064        458,012         538,552      95.6        1.2%
  backlog = cost of treatments the policy called for but the budget could not fund;
  CI = value-weighted condition index (100 = as new); poor = value share in states 4-5.

3. NETWORK CONDITION INDEX BY YEAR UNDER EACH POLICY (with the annual budget)
--------------------------------------------------------------------------------------------
Year    do-nothing   worst-first     threshold       optimal
   0          54.5          54.5          54.5          54.5
   1          50.5          57.8          57.8          73.6
   2          46.8          61.7          63.5          82.6
   3          43.2          62.8          66.9          94.3
   4          39.7          62.9          67.3          95.3
   5          36.6          62.7          67.2          95.8
  10          23.6          59.8          65.5          95.6
  15          15.2          57.8          64.7          95.8
  20           9.8          55.6          63.9          95.6

4. RECOMMENDED YEAR-1 WORK PROGRAM (optimal policy, ranked by benefit-cost ratio)
--------------------------------------------------------------------------------------------
Rank Asset   Name                          State  Treatment               Cost      Benefit    BCR  Funded
   1 BR-01   Canal crossing bridge             3  preventive            54,000       96,841   1.79  yes
   2 BR-04   Drainage channel bridge A         3  preventive            21,000       34,890   1.66  yes
   3 WM-08   Raw water intake line             3  preventive            33,000       40,690   1.23  yes
   4 WM-06   Fire main ring                    3  preventive            45,000       54,299   1.21  yes
   5 WM-02   Trunk water main south            3  preventive            39,000       45,516   1.17  yes
   6 PV-04   Access corridor - km 0 to 1       3  preventive            96,000       75,018   0.78  yes
   7 PV-02   Main spine road - section 2       3  preventive            81,000       57,263   0.71  yes
   8 PV-11   Logistics yard apron              3  preventive            54,000       35,762   0.66  yes
   9 PV-09   Internal road C                   3  preventive            45,000       28,461   0.63  yes
  10 PV-03   Main spine road - section 3       4  rehabilitation       358,400      213,465   0.60  yes
  11 PV-10   Internal road D                   4  rehabilitation       179,200       98,732   0.55  yes
  12 PV-13   Service road east                 4  rehabilitation       156,800       80,791   0.52  yes
  13 WM-03   Distribution loop A               4  relining             216,000      103,754   0.48  yes
  14 BR-03   Corridor overpass south           4  rehabilitation     1,050,000      302,598   0.29  no
  15 PV-06   Access corridor - km 2 to 3       5  reconstruction     1,200,000      180,185   0.15  no
  16 PV-05   Access corridor - km 1 to 2       2  preventive            96,000       13,893   0.14  yes
  17 PV-12   Gate complex pavement             2  preventive            25,200        3,327   0.13  yes
  18 WM-07   Effluent rising main              5  replacement          600,000       68,510   0.11  no
  19 PV-01   Main spine road - section 1       2  preventive            84,000        9,493   0.11  yes
  20 BR-02   Corridor overpass north           2  preventive            72,000        6,434   0.09  yes
  21 PV-08   Internal road B                   2  preventive            40,800        3,317   0.08  yes
  22 WM-01   Trunk water main north            2  preventive            36,000        2,609   0.07  yes
  23 BR-06   Rail siding underpass             2  preventive            36,000        2,553   0.07  yes
  24 WM-04   Distribution loop B               2  preventive            26,250        1,408   0.05  yes

Funded: 21 treatments, 1,794,650 of 2,000,000 budget.  Deferred (backlog): 3 treatments, 2,850,000.
  benefit = expected NPV saved by treating now rather than a year later, net of its cost.

Work program written to program.csv
```

`program.csv` holds the same work program with one row per candidate
(`rank, asset_id, name, type, condition_state, treatment, cost, benefit,
benefit_cost_ratio, funded`).

### Estimate transition matrices

```
assettwin estimate examples/inspections.csv
```

```
============================================================================================
TRANSITION MATRIX ESTIMATION - count-based maximum likelihood
============================================================================================

Type: pavement   (415 one-year inspection pairs used, 5 improving pairs excluded as treated)
  from/to      S1      S2      S3      S4      S5    pairs
       S1   0.750   0.250   0.000   0.000   0.000       72
       S2   0.000   0.784   0.216   0.000   0.000      102
       S3   0.000   0.000   0.741   0.259   0.000      135
       S4   0.000   0.000   0.000   0.590   0.410       61
       S5   0.000   0.000   0.000   0.000   1.000       45

Type: bridge   (415 one-year inspection pairs used, 5 improving pairs excluded as treated)
  from/to      S1      S2      S3      S4      S5    pairs
       S1   0.909   0.091   0.000   0.000   0.000      132
       S2   0.000   0.904   0.096   0.000   0.000      114
       S3   0.000   0.000   0.876   0.124   0.000      121
       S4   0.000   0.000   0.000   0.838   0.162       37
       S5   0.000   0.000   0.000   0.000   1.000       11

Type: water_main   (414 one-year inspection pairs used, 6 improving pairs excluded as treated)
  from/to      S1      S2      S3      S4      S5    pairs
       S1   0.921   0.079   0.000   0.000   0.000      140
       S2   0.000   0.866   0.134   0.000   0.000       67
       S3   0.000   0.000   0.838   0.162   0.000      130
       S4   0.000   0.000   0.000   0.788   0.212       52
       S5   0.000   0.000   0.000   0.000   1.000       25
```

The estimates differ from the matrices in `examples/config.json` that
generated the data only by sampling error (between 11 and 140 pairs per row).

### Command-line options

```
assettwin forecast ASSETS.csv --config CONFIG.json [--years N] [--json FILE]
assettwin plan     ASSETS.csv --config CONFIG.json [--budget AMOUNT] [--runs N] [--seed N]
                                                   [--csv FILE] [--json FILE]
assettwin estimate INSPECTIONS.csv [--keep-improvements] [--json FILE]
```

### Use as a library

```python
from assettwin import load_assets, load_config, forecast_network, plan_network
from assettwin import expected_remaining_life, estimate_transition_matrix

config = load_config("examples/config.json")
assets = load_assets("examples/assets.csv", config)

forecast = forecast_network(assets, config)
print(forecast.condition_index)                 # network condition index by year

plan = plan_network(assets, config, budget=2_000_000, runs=200, seed=1)
print(plan.unconstrained_npv["optimal"], plan.outcomes["optimal"].npv_mean)
for item in plan.funded:
    print(item.asset_id, item.treatment, item.cost)

print(expected_remaining_life(config.asset_types["bridge"].transition_matrix))
print(estimate_transition_matrix([(1, 1), (1, 2), (2, 2), (2, 3)]).matrix)
```

## Input reference

### Asset inventory (CSV)

Lines starting with `#` are comments.

| Column | Required | Meaning |
| --- | --- | --- |
| `asset_id` | yes | Unique identifier. |
| `type` | yes | Must match a key of `asset_types` in the configuration. |
| `quantity` | yes | Size in the type's unit (area, length, ...); unit costs are multiplied by it. |
| `condition_state` | yes | Current state, integer 1-5. |
| `age_years` | yes | Age; shown in reports (see limitations). |
| `replacement_cost` | yes | Full replacement cost of the asset; also the weight in network averages. |
| `criticality_weight` | yes | Multiplier on user costs (traffic volume, importance). |
| `name`, `unit` | no | Description and unit label. |

### Configuration (JSON)

| Field | Meaning |
| --- | --- |
| `note` | Free text printed in reports. |
| `discount_rate` | Annual real discount rate, e.g. `0.04`. |
| `horizon_years` | Planning horizon `H` (default 20). |
| `annual_budget` | Annual treatment budget; omit for unlimited. |
| `worst_first_min_state` | State from which the worst-first policy acts (default 4). |
| `asset_types` | Object keyed by type name; each value has the fields below. |

Per asset type:

| Field | Meaning |
| --- | --- |
| `unit` | Label of the quantity unit. |
| `transition_matrix` | 5x5 annual matrix; every row must sum to 1. |
| `agency_cost_per_unit` | Five numbers: owner's routine cost per unit per year in each state. |
| `user_cost_per_unit` | Five numbers: cost to users per unit per year in each state (multiplied by `criticality_weight`). |
| `terminal_cost_fraction` | Five numbers: fraction of replacement cost charged at the horizon for ending in each state (default zeros). |
| `treatments` | List of `{name, applicable_states, resulting_state` or `state_improvement, unit_cost` and/or `cost_fraction}`. `resulting_state` sets the state after treatment; `state_improvement` moves it up by that many states. `cost_fraction` is a fraction of the asset's replacement cost. |
| `threshold_policy` | Object mapping a state (`"4"`) to a treatment name. |

### Inspection records (CSV) for `estimate`

| Column | Required | Meaning |
| --- | --- | --- |
| `state_from`, `state_to` | yes | Condition (1-5) at two consecutive annual inspections of the same asset. |
| `type` | no | Asset type; one matrix is estimated per type (default: a single group `all`). |
| `year_from`, `year_to` | no | If present, pairs not exactly one year apart are skipped. |

Invalid input (rows that do not sum to 1, unknown types or treatments,
treatments that do not improve condition, malformed CSV rows, and so on) is
rejected with a message naming the file, line or field.

## Limitations and assumptions

- **A planning model, not a BIM/IoT digital twin.** The "twin" is a register
  with one condition state per asset. There is no geometry, no sensor data and
  no connection to BIM software.
- **Stationary first-order Markov deterioration.** Next year's condition
  depends only on this year's state and the asset type. Age, traffic growth,
  climate and treatment history do not change the probabilities; `age_years`
  is carried in the register and shown in reports but not used in the model.
- **Five discrete states, annual steps.** Treatments take effect immediately
  and assets then deteriorate like any other asset in the new state.
- **Parameters are the user's.** Transition probabilities, treatment effects
  and especially user costs drive the results; the bundled values are invented
  and uncalibrated.
- **The optimum is per asset.** The dynamic programme ignores the budget and
  any economies from combining works. Under a budget, ranking by benefit-cost
  ratio is a common heuristic, not a guaranteed network optimum, and the
  remaining-year values it uses assume the budget does not bind later.
- **Estimation needs data in every state.** Rows with few observations are
  noisy; the tool reports the number of pairs per row but gives no confidence
  intervals.
- **Budget covers treatments only**; routine agency costs and user costs are
  counted in the NPV but not charged to the budget. Costs are in constant
  prices.
- **End-of-horizon effects.** With a finite horizon, late treatments are worth
  only what the `terminal_cost_fraction` values say; results are sensitive to
  them.

## Development

```
pip install -e ".[test]"
python -m pytest -q
```

The tests check, among other things: forecasts against matrix powers; expected
time to failure for three-state chains solved by hand; estimated rows summing
to 1; a one-year dynamic programme computed by hand; that the dynamic
programme's cost never exceeds that of any fixed policy; that the work program
and every simulated year stay within budget; and that the simulation
reproduces the exact results when the budget is not binding.

## Licence

MIT - see [LICENSE](LICENSE). Copyright (c) 2026 MKA Shahinoor Rahman Jahid.
