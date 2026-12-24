"""The engine's adapter rules, without a GPU, Unsloth or vLLM.

FakeVLLM copies the two behaviours of vLLM that matter here: it keeps the first adapter it
sees under an id, and it reads the weights only when text is generated.
`scripts/engine_sync_test.py` checks the same with the real libraries.
"""
import sys
import types
from types import SimpleNamespace

import pytest
import torch


class FakeVLLM:
    def __init__(self):
        self.loaded = {}
        self.token_ids, self.finish_reason = [7], "length"
        self.llm_engine = self

    def list_loras(self):
        return set(self.loaded)

    def remove_lora(self, number):
        return self.loaded.pop(number, None) is not None

    def generate(self, prompts, sampling_params, lora_request=None):
        weight = 0.0
        if lora_request is not None:
            number = lora_request.lora_int_id
            if number not in self.loaded:
                self.loaded[number] = lora_request.lora_tensors["lora_A"].clone()
            weight = self.loaded[number].item()
        output = SimpleNamespace(text=str(weight), token_ids=self.token_ids, finish_reason=self.finish_reason,
                                 logprobs=[{t: SimpleNamespace(logprob=-0.5)} for t in self.token_ids])
        return [SimpleNamespace(outputs=[output]) for _ in prompts]


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.zeros(1))
        self.vllm_engine = FakeVLLM()
        self.fast_generate = self.vllm_engine.generate
        self.requests = 0

    def load_lora(self, folder, load_tensors):
        assert load_tensors
        self.requests += 1
        return SimpleNamespace(lora_int_id=self.requests, lora_tensors=dict(self.state_dict()))


class Batch(SimpleNamespace):
    def to(self, device):
        return self


class CharTokenizer:
    """One token per character. "ab" is one token, like a merge in a real tokenizer."""
    pad_token = eos_token = "$"
    eos_token_id = ord("$")

    def __call__(self, text, add_special_tokens, return_tensors=None, **_):
        if return_tensors:
            rows = [torch.tensor([ord(c) for c in t]) for t in text]
            pad = torch.nn.utils.rnn.pad_sequence
            return Batch(input_ids=pad(rows, batch_first=True),
                         attention_mask=pad([torch.ones_like(r) for r in rows], batch_first=True))
        return SimpleNamespace(input_ids=[ord(c) for c in text.replace("ab", "\x01")])


@pytest.fixture
def engine(monkeypatch):
    class FastLanguageModel:
        from_pretrained = staticmethod(lambda **_: (FakeModel(), CharTokenizer()))
        get_peft_model = staticmethod(lambda model, **_: model)
        for_inference = for_training = staticmethod(lambda model: None)

    unsloth, vllm = types.ModuleType("unsloth"), types.ModuleType("vllm")
    unsloth.FastLanguageModel = FastLanguageModel
    vllm.SamplingParams = SimpleNamespace
    monkeypatch.setitem(sys.modules, "unsloth", unsloth)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.delitem(sys.modules, "src.engine", raising=False)
    from src.config import EngineConfig, LoraConfig, ModelConfig, PrintConfig
    from src.engine import UnifiedPolicyEngine
    yield UnifiedPolicyEngine(EngineConfig(ModelConfig(), LoraConfig(), lr=0.1), PrintConfig())
    sys.modules.pop("src.engine", None)


def update(engine):
    engine.model.lora_A.grad = torch.ones(1)
    engine.step_training_engine()


def test_every_update_reaches_the_rollouts_and_old_adapters_are_removed(engine):
    ids = []
    for _ in range(3):
        update(engine)
        response = engine.generate_responses(["p"])[0]
        assert float(response.text) == engine.model.lora_A.item() != 0
        ids.append(engine.adapter.lora_int_id)
        assert engine.model.vllm_engine.list_loras() == {ids[-1]}
    assert len(set(ids)) == 3


def test_rollout_before_the_first_update_uses_an_adapter(engine):
    engine.generate_responses(["p"])
    assert engine.model.vllm_engine.list_loras() == {engine.adapter.lora_int_id}


def test_rollout_is_refused_when_an_update_was_not_handed_over(engine):
    engine.model.lora_A.grad = torch.ones(1)
    engine.optimizer.step()
    with pytest.raises(RuntimeError, match="publish_adapter"):
        engine.generate_responses(["p"])
    engine.publish_adapter()
    assert float(engine.generate_responses(["p"])[0].text) == engine.model.lora_A.item()


def test_rollout_is_refused_when_handing_over_failed(engine):
    engine.model.load_lora = lambda *_, **__: 1 / 0
    with pytest.raises(ZeroDivisionError):
        update(engine)
    with pytest.raises(RuntimeError, match="publish_adapter"):
        engine.generate_responses(["p"])


def test_published_weights_do_not_change_with_the_model(engine):
    with torch.no_grad():
        engine.model.lora_A.fill_(5)
    assert engine.adapter.lora_tensors["lora_A"].item() == 0


def test_base_model_only_on_request(engine):
    update(engine)
    assert float(engine.generate_responses(["p"], use_base_model=True)[0].text) == 0


def trajectory(text, token_ids, vllm_log_probs, trainer_log_probs):
    """The trainer's row has the prompt in front, the end token behind and then padding."""
    from src.engine import SampledResponse
    row = [0.0] + trainer_log_probs + [0.0]
    return {"prompt": "xy", "sampled": SampledResponse(text, token_ids, vllm_log_probs, True, False),
            "token_log_probs_old": torch.tensor(row),
            "response_mask": torch.tensor([0.0] + [1.0] * len(trainer_log_probs) + [0.0])}


def test_gap_between_trainer_and_vllm(engine):
    # the trainer also scores the end token (-9.0), for which there is no vLLM value here
    gap = engine.compare_log_probs([trajectory("cd", [ord("c"), ord("d")], [-1.0, -2.0], [-1.0, -2.5, -9.0])])
    assert gap == {"mean": 0.25, "max": 0.5, "compared": 100}


def test_gap_stops_where_the_text_is_tokenized_differently(engine):
    # vLLM sampled "c", "a", "b"; the trainer reads "c", "ab"
    gap = engine.compare_log_probs([
        trajectory("cab", [ord(c) for c in "cab"], [-1.0, -7.0, -7.0], [-1.5, -0.1, -9.0])])
    assert gap["mean"] == 0.5 and gap["compared"] == pytest.approx(100 / 3)


@pytest.mark.parametrize("token_ids, reason, finished, cut_off", [
    ([7, ord("$")], "stop", True, False),
    ([7, 8], "length", False, True),
    ([7, 9], "stop", False, False),  # another stop token: the trainer must not swap in its own
])
def test_responses_know_how_they_ended(engine, token_ids, reason, finished, cut_off):
    vllm = engine.model.vllm_engine
    vllm.token_ids, vllm.finish_reason = token_ids, reason
    response = engine.generate_responses(["p"])[0]
    assert (response.finished, response.cut_off) == (finished, cut_off)


def test_only_finished_responses_are_trained_on_an_end_token(engine):
    seen = []

    def forward(input_ids, **_):
        seen.append(input_ids)
        return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 128))

    engine.device, engine.model.forward = "cpu", forward
    _, mask = engine.generate_log_probs(["xy", "xy"], ["cd", "cd"], finished=[True, False])
    trained = [seen[0][i, 1:][mask[i].bool()].tolist() for i in range(2)]
    assert trained == [[ord("c"), ord("d"), ord("$")], [ord("c"), ord("d")]]


def test_metrics_row_matches_the_header(tmp_path):
    import inspect
    from src import metrics_util
    path = tmp_path / "metrics.csv"
    names = list(inspect.signature(metrics_util.write_metrics_csv).parameters)
    values = {name: 0 for name in names} | {"csv_path": path, "gap": {"mean": 1, "max": 2, "compared": 3}}
    metrics_util.write_metrics_csv(**values)
    trainer = (metrics_util.os.path.dirname(metrics_util.__file__) + "/trainer.py")
    header = next(line for line in open(trainer) if '"epoch, step' in line)
    assert header.count(",") == path.read_text().count(",")
