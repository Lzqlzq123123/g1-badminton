import torch

from supermimic.badminton.power_lookahead import pending_athlete_crossing


def test_pending_feed_does_not_subtract_the_first_athlete_reply():
  court = torch.zeros(4, 11)
  court[:, 6] = torch.tensor([1, 1, 1, 0])
  court[:, 9] = torch.tensor([-1, 0, 1, 1])
  torch.testing.assert_close(
    pending_athlete_crossing(court, 0), torch.tensor([0.0, 1.0, 0.0, 0.0])
  )
  torch.testing.assert_close(
    pending_athlete_crossing(court, 1), torch.tensor([0.0, 0.0, 1.0, 0.0])
  )
