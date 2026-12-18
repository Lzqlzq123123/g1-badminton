

def test_signature_treats_missing_passage_as_disabled_and_distinguishes_active():
    from supermimic.badminton.g1_scorebench import signature
    row = dict(config={}, service=dict(server=0,score=1,stations=[],release=[]),hits=[])
    original = signature(row)
    row['config']['foot_passage'] = 0.
    assert signature(row) == original
    row['config']['foot_passage'] = 1.
    assert signature(row) != original
    row['config'] = {'other_setting':0.}
    assert signature(row) != original
