"""T1.B1 CheXbert loader (R11, R21) with a tiny invented checkpoint and a stand-in for transformers.

The real weights are not used here: the loader stays NOT VERIFIED until the Kaggle check.
"""

import socket
import sys
import types
from pathlib import Path

import pytest
import yaml

import cxr.shared.reports_n1 as n1
from tests.synthetic_n1 import ATE, CON, EFF, HEART, NOD, OED, OPA, PTX

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
WORDS = ["[PAD]", "[CLS]", "[SEP]", "effusion", "edema", "lesion", "heart", "pneumonia", "clear", "maybe", "no"]
N_HEADS, HIDDEN = 14, len(WORDS)


class FakeConfig:
    hidden_size = HIDDEN

    @classmethod
    def from_pretrained(cls, path, local_files_only=False):
        assert local_files_only and Path(path).is_dir()
        return cls()


class FakeBert(torch.nn.Module):
    """Returns, at the first position, which words occur in the text (padding excluded by the mask)."""

    def __init__(self, config):
        super().__init__()
        self.embeddings = torch.nn.Embedding(HIDDEN, HIDDEN)

    def forward(self, input_ids, attention_mask):
        x = self.embeddings(input_ids) * attention_mask.unsqueeze(-1)
        return (x.sum(1, keepdim=True).expand(-1, input_ids.shape[1], -1),)


class FakeTokenizer:
    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0
    seen: list = []

    @classmethod
    def from_pretrained(cls, path, local_files_only=False):
        assert local_files_only
        return cls()

    def tokenize(self, text):
        FakeTokenizer.seen.append(text)
        return [w for w in text.lower().replace(".", "").split() if w in WORDS]

    def convert_tokens_to_ids(self, tokens):
        return [WORDS.index(t) for t in tokens]


def weights():
    """Invented weights: each head answers from the words in the text."""
    emb = torch.eye(HIDDEN)
    w = {"module.bert.embeddings.weight": emb}
    word_of = {1: "heart", 3: "lesion", 4: "edema", 6: "pneumonia", 9: "effusion"}      # head index -> word
    for h in range(N_HEADS):
        n = 4 if h < 13 else 2
        weight, bias = torch.zeros(n, HIDDEN), torch.zeros(n)
        bias[0] = 0.5                                                                    # blank by default
        if h in word_of:
            weight[1, WORDS.index(word_of[h])] = 1.0                                     # word -> positive
            weight[2, WORDS.index(word_of[h])] = 0.9
            weight[2, WORDS.index("no")] = 0.4                                           # "no" + word -> negative
            weight[3, WORDS.index(word_of[h])] = 0.9
            weight[3, WORDS.index("maybe")] = 0.4                                        # "maybe" + word -> uncertain
        if h == 13:
            weight[1, WORDS.index("clear")] = 9.0                                        # "No Finding"
        w[f"module.linear_heads.{h}.weight"], w[f"module.linear_heads.{h}.bias"] = weight, bias
    return w


@pytest.fixture
def setup(tmp_path, monkeypatch):
    fake = types.ModuleType("transformers")
    fake.BertConfig, fake.BertModel, fake.BertTokenizer = FakeConfig, FakeBert, FakeTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake)
    FakeTokenizer.seen = []

    def no_network(*a, **k):
        raise AssertionError("a socket was opened")

    monkeypatch.setattr(socket, "socket", no_network)
    (tmp_path / "bert").mkdir()

    def use(payload=None, zipped=True, **chexbert):
        ck = tmp_path / "w.pt"
        if payload is not None:
            torch.save(payload, ck, _use_new_zipfile_serialization=zipped)
        cfg = yaml.safe_load((ROOT / "configs/shared/n1.yaml").read_text())["settings"]
        cfg["chexbert"].update(checkpoint=str(ck), bert_dir=str(tmp_path / "bert"), **chexbert)
        (tmp_path / "c.yaml").write_text(yaml.safe_dump({"settings": cfg}))
        n1.configure(tmp_path / "c.yaml")
        return n1.backend()

    yield use
    n1.configure(ROOT / "configs/shared/n1_synthetic.yaml")


def _states(text):
    return {f: s for f, s in n1.label_sentence(text).items() if s != "UNM"}


def test_loads_and_maps_conditions_and_classes(setup):
    b = setup({"model_state_dict": weights()})
    assert _states("effusion.") == {EFF: "POS"}
    assert _states("no effusion.") == {EFF: "NEG"}
    assert _states("maybe effusion.") == {EFF: "UNC"}
    assert _states("edema lesion heart.") == {OED: "POS", NOD: "POS", HEART: "POS"}
    assert _states("clear.") == {}                                  # "No Finding" never makes a NEG
    assert _states("pneumonia.") == {}                              # not one of the 8 findings
    assert b.name == "chexbert" and b.status == "NOT VERIFIED"


def test_condition_order_and_map():
    lex = yaml.safe_load((ROOT / "configs/shared/zones.yaml").read_text())
    names = list(lex["chexbert_conditions"])
    assert names == ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema",
                     "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
                     "Fracture", "Support Devices", "No Finding"]
    assert sorted(v for v in lex["chexbert_conditions"].values() if v) == sorted(
        [EFF, CON, ATE, OPA, OED, PTX, NOD, HEART])
    assert lex["chexbert_classes"] == ["UNM", "POS", "NEG", "UNC"]


def test_batches_give_the_same_labels_as_single_texts(setup):
    texts = ["effusion.", "no edema.", "clear clear clear clear.", "maybe lesion heart.", "no effusion."]
    setup({"model_state_dict": weights()}, batch_size=2)
    batched = n1.label_clauses(texts)
    n1.clear_cache()
    assert [n1.label_clauses([t])[0] for t in texts] == batched


def test_long_texts_are_cut(setup):
    b = setup({"model_state_dict": weights()}, max_tokens=5)
    assert b.encode("clear clear clear effusion") == [1, 8, 8, 8, 2]


def test_pneumonia_without_a_lung_finding_is_counted(setup):
    setup({"model_state_dict": weights()})
    assert n1.read_study("syn:s1", "FINDINGS: Pneumonia.").counts["condition_alone"] == 1
    assert n1.read_study("syn:s1", "FINDINGS: Effusion.").counts["condition_alone"] == 0


def test_weights_without_the_module_prefix_also_load(setup):
    setup({"model_state_dict": {k.removeprefix("module."): v for k, v in weights().items()}})
    assert _states("effusion.") == {EFF: "POS"}


def test_missing_files_raise_and_never_fall_back(setup):
    with pytest.raises(FileNotFoundError, match="CheXbert"):
        setup(None)
        n1.label_sentence("effusion.")


def test_missing_and_unexpected_weight_names_are_errors(setup):
    w = weights()
    w.pop("module.linear_heads.3.bias")
    with pytest.raises(ValueError, match="linear_heads.3.bias"):
        setup({"model_state_dict": w})
    with pytest.raises(ValueError, match="extra.weight"):
        setup({"model_state_dict": {**weights(), "module.extra.weight": torch.zeros(1)}})


class Evil:
    ran = False

    def __reduce__(self):
        return (setattr, (Evil, "ran", True))


def test_checkpoints_with_code_or_in_the_old_format_are_refused(setup):
    with pytest.raises(Exception, match="(?i)weights.?only"):
        setup({"model_state_dict": weights(), "x": Evil()})
    assert Evil.ran is False
    with pytest.raises(Exception, match="(?i)zip|weights.?only"):
        setup({"model_state_dict": weights()}, zipped=False)


# --- G3: device and batches ----------------------------------------------------------------------------------------

def test_device_auto_and_cpu(setup, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for device in ("auto", "cpu"):
        b = setup({"model_state_dict": weights()}, device=device)
        assert b.device == "cpu" and {p.device.type for p in b.model.parameters()} == {"cpu"}
        assert _states("no effusion.") == {EFF: "NEG"}


def test_auto_takes_the_gpu_and_cpu_stays_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert [n1.pick_device(d, torch) for d in ("auto", "cuda", "cpu")] == ["cuda", "cuda", "cpu"]


def test_cuda_without_a_gpu_is_an_error(setup, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="no GPU"):
        setup({"model_state_dict": weights()}, device="cuda")
    with pytest.raises(ValueError, match="device"):
        setup({"model_state_dict": weights()}, device="tpu")


def test_similar_lengths_share_a_batch_and_the_order_is_kept(setup, monkeypatch):
    shapes, devices, real = [], set(), FakeBert.forward

    def forward(self, input_ids, attention_mask):
        shapes.append(tuple(input_ids.shape))
        devices.update({input_ids.device.type, attention_mask.device.type, self.embeddings.weight.device.type})
        return real(self, input_ids, attention_mask)

    monkeypatch.setattr(FakeBert, "forward", forward)
    long, longer = "clear " * 20, "clear " * 21
    texts = [long + "effusion.", "edema.", longer + "no edema.", "no effusion.", "maybe lesion.", "effusion."]
    b = setup({"model_state_dict": weights()}, batch_size=2)
    assert b.label(texts) == [{EFF: "POS"}, {OED: "POS"}, {OED: "NEG"}, {EFF: "NEG"}, {NOD: "UNC"}, {EFF: "POS"}]
    assert shapes == [(2, 3), (2, 4), (2, 25)] and devices == {b.device}
    assert b.label([]) == []
