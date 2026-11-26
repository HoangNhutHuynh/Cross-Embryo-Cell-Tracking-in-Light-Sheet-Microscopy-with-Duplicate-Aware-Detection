# Author: Hoang Nhut Huynh
import json

from divot.splits import build_folds, write_split_files

MOVIES = {"44b6": [f"44b6_{i:03d}" for i in range(71)], "6bba": [f"6bba_{i:03d}" for i in range(128)]}


def test_cross_embryo_folds_are_disjoint():
    folds = build_folds(MOVIES)
    for f in folds[:2]:
        train_emb = {n.split("_")[0] for n in f["train"] + f["val"]}
        eval_emb = {n.split("_")[0] for n in f["eval"]}
        assert len(train_emb) == 1 and len(eval_emb) == 1
        assert train_emb.isdisjoint(eval_emb)
        assert set(f["train"]).isdisjoint(f["val"])
    assert len(folds[0]["eval"]) == 128 and len(folds[1]["eval"]) == 71


def test_iid_fold_has_no_overlap_and_covers_all():
    f = build_folds(MOVIES)[2]
    sets = [set(f["train"]), set(f["val"]), set(f["eval"])]
    assert sum(map(len, sets)) == 199
    assert set.union(*sets) == {n for v in MOVIES.values() for n in v}


def test_deterministic():
    assert build_folds(MOVIES, seed=0) == build_folds(MOVIES, seed=0)


def test_host_format(tmp_path):
    folds = build_folds(MOVIES)
    tr, ev, _ = write_split_files(folds, tmp_path)
    train_json, eval_json = json.loads(tr.read_text()), json.loads(ev.read_text())
    for k in range(3):
        assert set(train_json[k]) == {"split", "train", "test"}
        assert train_json[k]["test"] == folds[k]["val"]   # host selects checkpoints on VAL
        assert eval_json[k]["test"] == folds[k]["eval"]   # host predicts on EVAL
