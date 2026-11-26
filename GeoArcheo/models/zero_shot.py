# models/zero_shot.py
#
# PURPOSE:
#   Combine neural + symbolic reasoning into one final zero-shot decision.
#
# DECISION FLOW:
#   1. Get neural similarity score + predicted class from PrototypeMatcher
#      (compares embedding against the 6 site-type prototypes)
#   2. Hand neural_score + spatial inputs to ScallopReasoner.decide()
#      → symbolic rules run first internally; if they fail, REJECTED
#        regardless of how high neural_score is
#      → if rules pass, compares neural_score against confirmed/candidate
#        thresholds from config
#
# CALLED BY:
#   pipeline/evaluate.py
#   pipeline/infer.py

import torch

from utils.config import load_config
from models.adapter import PrototypeMatcher
from models.symbolic import ScallopReasoner

cfg = load_config()


class ZeroShotDetector:
    """
    Combines:
      - PrototypeMatcher: cosine similarity vs 6 known site-type prototypes
      - ScallopReasoner:  hard spatial rules + confirmed/candidate thresholds

    OUTPUT per image (dict):
      decision:         "CONFIRMED" | "CANDIDATE" | "REJECTED"
      predicted_class:  str or None   (None if rules failed before matching mattered)
      neural_score:     float
      rules:            dict of individual rule pass/fail
      reason:           human-readable explanation string
      all_scores:       dict of all 6 site-type similarities
    """

    def __init__(self):
        self.matcher = PrototypeMatcher()
        self.reasoner = ScallopReasoner()

    def predict(self, embedding: torch.Tensor,
                water_dist_m: float, elevation_m: float, slope_deg: float):

        # 1. Neural prototype match
        predicted_class, neural_score, all_scores = self.matcher.match(embedding)

        # 2. Symbolic rules + threshold decision (ScallopReasoner handles both)
        decision, rules, reason = self.reasoner.decide(
            neural_score=neural_score,
            water_dist_m=water_dist_m,
            elevation_m=elevation_m,
            slope_deg=slope_deg,
        )

        return {
            "decision": decision,
            "predicted_class": predicted_class if decision != "REJECTED" else None,
            "matched_class": max(all_scores, key=all_scores.get),
            "neural_score": neural_score,
            "rules": rules,
            "reason": reason,
            "all_scores": all_scores,
        }


# ── TEST ─────────────────────────────────────────────────────
if __name__ == "__main__":
    detector = ZeroShotDetector()

    fake_embedding = torch.randn(cfg['model']['embedding_dim'])

    result = detector.predict(
        embedding=fake_embedding,
        water_dist_m=300,
        elevation_m=120,
        slope_deg=5,
    )

    print(result)