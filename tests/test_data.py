from collections import Counter

from tlvision.data import stratified_split


def test_stratified_split_is_disjoint_complete_and_balanced():
    labels = [c for c in range(4) for _ in range(20)]
    train, val = stratified_split(labels, 0.25, seed=1)
    assert set(train).isdisjoint(val)
    assert sorted(train + val) == list(range(len(labels)))
    assert Counter(labels[i] for i in val) == {0: 5, 1: 5, 2: 5, 3: 5}


def test_stratified_split_depends_only_on_the_seed():
    labels = [i % 3 for i in range(30)]
    assert stratified_split(labels, 0.2, seed=3) == stratified_split(labels, 0.2, seed=3)
    assert stratified_split(labels, 0.2, seed=3) != stratified_split(labels, 0.2, seed=4)
