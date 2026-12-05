"""holon_backend: Most jako lokalny backend LLM Holona — bez wag z runs/ (mały losowy model)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import _labroot  # noqa: F401

import torch

from holon_backend import MostChat, register_with_holon
from lm_tiny import MostKnobs, TinyLM, TinyLMConfig


def _fake_run(tmp: Path, attn: str = "most") -> Path:
    cfg = TinyLMConfig.preset("tiny")
    torch.manual_seed(0)
    model = TinyLM(cfg, attn=attn)
    torch.save(model.state_dict(), tmp / f"{attn}_seed0.pt")
    (tmp / "hparams.json").write_text(
        json.dumps({"preset": "tiny", "cfg": {"most": asdict(MostKnobs())}}), encoding="utf-8"
    )
    return tmp


def test_chat_completion_is_deterministic_and_sized(tmp_path: Path) -> None:
    run = _fake_run(tmp_path)
    chat = MostChat(run, "most_seed0.pt", n_bytes=40, seed=3)
    msgs = [{"role": "system", "content": "x"}, {"role": "user", "content": 'pytanie z "cytatem" i ż'}]
    a = chat.chat_completion(msgs)
    assert a == chat.chat_completion(msgs)  # stały seed
    # vocab tiny = 128 → bajty ASCII, więc znak = bajt
    assert len(a) == 40
    assert chat.attn == "most" and "most:" in chat.model


def test_max_tokens_caps_bytes_and_empty_prompt(tmp_path: Path) -> None:
    chat = MostChat(_fake_run(tmp_path), "most_seed0.pt", n_bytes=400)
    assert len(chat.chat_completion([], max_tokens=5)) == 20  # 5 × 4 bajty
    assert len(chat.chat_completion([{"role": "user", "content": ""}], max_tokens=2)) == 8


def test_softmax_twin_by_file_name(tmp_path: Path) -> None:
    chat = MostChat(_fake_run(tmp_path, "softmax"), "softmax_seed0.pt", n_bytes=8)
    assert chat.attn == "softmax"
    assert len(chat.generate("abc")) == 8


def test_register_with_holon_uses_local_factory(tmp_path: Path) -> None:
    run = _fake_run(tmp_path)

    class FakeHolon:
        factory = None

        @classmethod
        def register_local_model_factory(cls, f):
            cls.factory = f

    register_with_holon(FakeHolon, run_dir=run, ckpt="most_seed0.pt", n_bytes=4)
    client = FakeHolon.factory(model="local", base_url=None, api_key="local", timeout_s=1.0)
    assert isinstance(client, MostChat)
    assert len(client.chat_completion([{"role": "user", "content": "hej"}])) == 4
