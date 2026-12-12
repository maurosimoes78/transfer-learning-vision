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


def test_image_file_dataset_reads_rgb_and_label(tmp_path):
    from PIL import Image

    from tlvision.data import ImageFileDataset

    path = tmp_path / "Maine_Coon_1.jpg"
    Image.new("L", (40, 30), 128).save(path)
    dataset = ImageFileDataset([(path, 3)])
    image, label = dataset[0]
    assert (image.mode, image.size, label) == ("RGB", (40, 30), 3)
    assert dataset.labels == [3]


def test_breed_name_formatting():
    from tlvision.data import _breed_name

    assert _breed_name("american_pit_bull_terrier_12") == "American Pit Bull Terrier"
    assert _breed_name("Maine_Coon_204") == "Maine Coon"
