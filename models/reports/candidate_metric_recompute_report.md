# Candidate metric recomputation

## Recomputed metrics
- samples: 76613 (train=49032, val=12258, test=15323)
- payout: 0.89
- thresholds: up=0.800, down=0.715
- side disablement from saved metadata: down_enabled=False
- validation long: trades=98, wr=0.551020408163, ev_per_trade=0.041428571429, ev_per_day=0.095389133627
- validation short: trades=367, wr=0.547683923706, ev_per_trade=0.035122615804, ev_per_day=0.302848751836
- test long: trades=130, wr=0.584615384615, ev_per_trade=0.104923076923, ev_per_day=0.256367552046
- test short: trades=577, wr=0.571923743501, ev_per_trade=0.080935875217, ev_per_day=0.877739346081
- validation combined threshold book: long=98, short=367, overall=465, overall_wr=0.5483870967741935
- test combined threshold book: long=130, short=577, overall=707, overall_wr=0.5742574257425742

## Gate outcomes
- current helper: promotable=True, down_enabled=False
- reconstructed saved behavior: action=retain_candidate_do_not_promote, promotable=False, reason=downside_gate_wr_below_minimum
- up gate failed checks: []
- down gate failed checks: ['wr']

## Ambiguities
- saved metadata does not expose a populated top-level up_test_metrics block, although deployment_gate.up contains concrete UP test gate figures.
- saved metadata uses a stricter final decision than the current helper: UP passes by itself under the current helper, but the saved candidate stayed non-promotable because DOWN failed its WR gate.
- overall long+short win rates are reconstructed from threshold masks because they were not stored explicitly in metadata.
