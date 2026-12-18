"""Identity ranges and exclusion of the whole 2010 fixture from motor learning."""
import pytest


def test_translate_service_and_jump_without_mistaking_a_return_for_an_opening():
    from supermimic.badminton.g1_challenge import groups
    rows=[dict(start=5+i*21,end=25+i*21,label=l,location=('下半区','上半区')[i%2])
          for i,l in enumerate(['发平高球','接发球勾球','中场腾空抽杀球','发小球','长杀'])]
    v=groups(rows)
    assert [len(x) for x in v]==[3,2]
    assert v[0][0]['label']=='Flat Serve'
    assert v[0][1]['row']==1 and v[0][1]['location']=='Upper Half'
    assert v[0][2]['label']=='Jump Smash' and v[0][2]['source_label']=='中场腾空抽杀球'
    assert v[1][0]['row']==3 and rows[2]['label']=='中场腾空抽杀球'
    with pytest.raises(ValueError):
        groups([dict(rows[0],location='?')])


def test_disallow_unverified_changes_of_end_and_test_leakage():
    from supermimic.badminton.g1_challenge import sides
    from supermimic.badminton.g1_corpus import split
    assert sides([0,516])==('lee_chong_wei','lin_dan')
    assert sides([517,865])==('lin_dan','lee_chong_wei')
    assert sides([510,517]) is None and sides([866]) is None
    assert split(dict(index=60021,fixture=6,split='test'))=='test'
    with pytest.raises(ValueError):
        split(dict(index=60021,fixture=6,split='train'))
