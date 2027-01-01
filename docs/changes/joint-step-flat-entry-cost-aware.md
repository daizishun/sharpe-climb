# Joint step, all the way, priced from a flat entry

The joint step weighs one book against three drift readings and moves towards
it, held back by a price on distance from the book before it, and the refine
stage then adjusts that answer against its own predictions. The joint step's
trades are charged against the weights it last chose — but for the first book
that counts there are no last weights: that book is traded from flat, while
the step charges it as if the book before it were already held and entry were
free. The first target is therefore chosen too large, and because the trade
charge has a kink at the weights held, that first choice keeps anchoring the
book long after. Fixing that anchor is the core of this change; the rest is
smaller pricing and reading improvements around it. The refine stage is
unchanged.

In `strategy/joint-step.js`:

- charges the first book's trades from zero weights, the flat entry it
  actually pays, instead of from the book before it;
- goes all the way (`LEAN` 0.75 to 1) and aims at a wider mean distance
  (`PACE` 0.0955 to 0.118, counted over 48 hours instead of 200), with the
  distance price cut (`AWAY` 0.000227 to 0.0001063), and pays more for risk
  while doing so (`AVERSION` 190 to 220, `DEPARTURE` 40 to 50), so the extra
  distance is spread across symbols rather than concentrated;
- scales the distance price by `clip((market variance / 5.59e-5)^0.25, 0.85,
  1.6)`, so distance is spent in calm hours and conserved in restless ones,
  and by the hour's geometric-mean trade cost against 0.0065, bending a
  little against each symbol's own cost (`(cost / mean)^-0.2`), so distance
  is spent where trading is cheap;
- leaves a symbol where it was when its answer would move by less than
  0.0026, rather than paying the full unit cost for a change the next hour
  is as likely to undo;
- adds two readings none of the three drift readers use: the market's own
  drift (the beta-weighted move inside the hour, remembered over a day,
  weight 0.09 per unit of beta — the book before carries almost none of the
  market part) and a fast calm (a symbol's candle width against the others,
  3h against 24h, coefficient 0.00013); and scales the drift readings down
  by 5.5% per deviation in hours when the symbols' own moves are unusually
  spread out, when they overstate what the next hour pays;
- reweights the readings slightly towards the own drifts (`TIDE` 0.32 to
  0.31, `OWN` 0.30 to 0.32) and shortens the cost horizon (`HOLD` 15.4
  to 15).

In `strategy/descent.js`, the distance price may be one price or one per
symbol (`away[i] ?? away`); callers passing a single price are unchanged.

In `strategy/reconcile.js`, the reconciliation stage now prices departure
from the reference more cheaply (`RATE` 0.00157 to 0.00105) and pulls less
hard back towards it (`TRACKING` 102 to 50): with the reference itself
improved, the old prices spent the distance budget defending a book that no
longer needs defending, and the mean distance from the head sat well under
what the rule allows.

On the 32 public samples against the current head: Sharpe 20.13 to 20.81,
delta +0.675 (SE 0.150), move 0.093, gross 0.703, turnover 1.01x, +0.387
with costs doubled. Halves: +0.719 / +0.583, even/odd +0.740 / +0.616.
In-sample only; the settings were chosen on these samples, so the gain
there flatters the change.
