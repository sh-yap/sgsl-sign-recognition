"""A configurable reject option for the demo, without changing trained weights.

These are provisional UI acceptance checks, not a calibrated OOD detector.
Raw model scores remain available for research; only decision.label is accepted.
"""
from dataclasses import asdict, dataclass
import math
import os


@dataclass(frozen=True)
class AcceptancePolicy:
    min_score: float = .50
    min_margin: float = .20
    stable_updates: int = 3

    def __post_init__(self):
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in (self.min_score, self.min_margin)):
            raise ValueError('Acceptance score and margin must be finite values between 0 and 1.')
        if type(self.stable_updates) is not int or not 1 <= self.stable_updates <= 10:
            raise ValueError('Stable updates must be an integer between 1 and 10.')

    @classmethod
    def from_env(cls, language):
        prefix = language.upper()
        defaults = cls()
        return cls(float(os.environ.get(f'{prefix}_ACCEPT_SCORE', defaults.min_score)),
                   float(os.environ.get(f'{prefix}_ACCEPT_MARGIN', defaults.min_margin)),
                   int(os.environ.get(f'{prefix}_STABLE_UPDATES', defaults.stable_updates)))

    def metadata(self):
        return {**asdict(self), 'enabled': True, 'calibrated': False, 'method': 'score_margin_stability'}

    def apply(self, result):
        # Each completed manual capture is one independent decision.
        return RecognitionGate(self, live=False).apply(result)


class RecognitionGate:
    def __init__(self, policy, live=True):
        self.policy = policy
        self.required = policy.stable_updates if live else 1
        self.reset()

    def reset(self):
        self.candidate = None
        self.count = 0
        self.last_update = None

    def apply(self, result, timestamp_ms=None):
        if (timestamp_ms is not None and self.last_update is not None
                and timestamp_ms - self.last_update > 2500):
            self.reset()
        decision = {'state': 'unknown', 'label': None, 'reason': 'invalid_scores',
                    'stable_count': 0, 'required_updates': self.required}
        if result.get('status') != 'ok':
            decision.update(state='tracking', reason='insufficient_tracking')
        else:
            scores = result.get('top3', [])
            if (len(scores) >= 2 and isinstance(scores[0].get('label'), str)
                    and scores[0]['label'] and scores[0]['label'] != scores[1].get('label')
                    and all(type(item.get('score')) in (int, float) and math.isfinite(item['score'])
                            and 0 <= item['score'] <= 1 for item in scores[:2])
                    and sum(item['score'] for item in scores[:2]) <= 1 + 1e-6
                    and scores[0]['score'] >= scores[1]['score']):
                score, margin = scores[0]['score'], scores[0]['score'] - scores[1]['score']
                decision.update(score=score, margin=margin)
                if score + 1e-12 < self.policy.min_score:
                    decision['reason'] = 'low_score'
                elif margin + 1e-12 < self.policy.min_margin:
                    decision['reason'] = 'ambiguous'
                else:
                    label = scores[0]['label']
                    self.count = min(self.count + 1, self.required) if label == self.candidate else 1
                    self.candidate = label
                    self.last_update = timestamp_ms
                    accepted = self.count >= self.required
                    decision.update(state='accepted' if accepted else 'stabilizing',
                                    label=label if accepted else None,
                                    reason='accepted' if accepted else 'stabilizing', stable_count=self.count)
        if decision['state'] not in ('accepted', 'stabilizing'):
            self.reset()
        return {**result, 'decision': decision}
