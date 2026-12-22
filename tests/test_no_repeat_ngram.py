"""用真实采样器和固定的 MinerU Q8_0 词表优先级验证输出 n-gram 抑制。"""

import asyncio

import pytest

from mineru_llama_cpp import Engine, SamplingParams


class _PreferABC(SamplingParams):
    def to_json_fields(self) -> dict:
        """让 A、B、C 依次优先，禁止某个候选后可直接观察下一选择。"""
        fields = super().to_json_fields()
        fields["logit_bias"] = {"32": 1000.0, "33": 800.0, "34": 600.0}
        return fields


_MESSAGES = [{"role": "user", "content": "A"}]


@pytest.mark.parametrize("size", [-1, 2**31, True, 1.5])
def test_invalid_ngram_size(size: object) -> None:
    """防止 JSON 数值在原生层隐式截断或溢出。"""
    with pytest.raises(ValueError, match="no_repeat_ngram_size"):
        SamplingParams(no_repeat_ngram_size=size).to_json_fields()


@pytest.mark.parametrize("size, expected", [(None, "AAAAA"), (0, "AAAAA"), (1, "ABC"), (2, "AABAC"), (3, "AAABAAC")])
def test_ngram_greedy_and_stream(engine: Engine, size: int | None, expected: str) -> None:
    """提示词里的 A 不参与抑制，重叠前缀的所有历史后继都要在 top-k 前屏蔽。"""
    params = _PreferABC(temperature=0.0, top_k=1, n_predict=len(expected), no_repeat_ngram_size=size)
    assert engine.generate(_MESSAGES, params).content == expected
    assert "".join(c.delta for c in engine.stream(_MESSAGES, params)) == expected


async def test_ngram_history_is_per_output(engine: Engine) -> None:
    """跨过默认惩罚窗口，验证并行请求与槽位复用互不影响。"""
    params = _PreferABC(temperature=0.0, top_k=1, n_predict=101, no_repeat_ngram_size=100)
    results = await asyncio.gather(*(engine.agenerate(_MESSAGES, params) for _ in range(5)))
    assert all(r.content == "A" * 100 + "B" for r in results)


def test_ngram_mask_survives_grammar_resampling(engine: Engine) -> None:
    """强制优先生成语法不允许的 D，确保重采样的 logits 仍有屏蔽。"""

    class _PreferD(_PreferABC):
        def to_json_fields(self) -> dict:
            """把 D 的优先级设得比 A 更高，同时只允许 A、B、C。"""
            fields = super().to_json_fields()
            fields["logit_bias"]["35"] = 1200.0
            fields["grammar"] = "root ::= [ABC]+"
            return fields

    params = _PreferD(temperature=0.0, top_k=1, n_predict=5, no_repeat_ngram_size=2)
    assert engine.generate(_MESSAGES, params).content == "AABAC"
