"""
Most jako lokalny backend LLM Holona (Karmin_Ae) — model językowy z `lm_tiny`.

`MostChat` wczytuje przebieg LM z `runs/` (`hparams.json` + `most_seed*.pt` albo
`softmax_seed*.pt`) i ma interfejs `ChatClient` z `holon_llm`:
`chat_completion(messages, temperature, max_tokens) -> str`. Model jest bajtowy:
dopisuje ciąg dalszy ostatniej wiadomości użytkownika (nie jest uczony na
instrukcjach — przebieg WikiText-2 pisze tekst w stylu Wikipedii).

Pierwsze użycie poza testami: szyna agenta KarmazynOs (`agent pytaj` na płycie →
Karmin_DB → `karmazyn_listener` → Most → odpowiedź na płycie), 2026-12-05.

Użycie:
  python holon_backend.py "tekst"                 # generacja w terminalu
  python holon_backend.py --listen --port 7777    # listener Karmin_Ae z Mostem
  from holon_backend import register_with_holon; register_with_holon()

Env: PHIMOST_LM_RUN (katalog przebiegu), PHIMOST_LM_CKPT (plik .pt),
     PHIMOST_LM_BYTES (ile bajtów), PHIMOST_LM_SEED, KARMIN_AE (repo Karmin_Ae).
Wagi (`runs/`, `*.pt`) nie są w repo — przebieg musi być lokalnie.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

from lm_tiny import MostKnobs, TinyLM, TinyLMConfig, with_most_knobs

ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / "runs" / "20261006_080933_lm_medium_wikitext_holdout"
DEFAULT_CKPT = "most_seed0.pt"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


class MostChat:
    """Klient czatu nad `TinyLM` z przebiegu LM (Most albo bliźniak softmax)."""

    def __init__(
        self,
        run_dir: str | Path | None = None,
        ckpt: str | None = None,
        *,
        n_bytes: int | None = None,
        seed: int | None = None,
    ) -> None:
        self.run_dir = Path(run_dir or os.environ.get("PHIMOST_LM_RUN") or DEFAULT_RUN)
        self.ckpt = ckpt or os.environ.get("PHIMOST_LM_CKPT") or DEFAULT_CKPT
        self.n_bytes = n_bytes if n_bytes is not None else _env_int("PHIMOST_LM_BYTES", 400)
        self.seed = seed if seed is not None else _env_int("PHIMOST_LM_SEED", 7)

        hp = json.loads((self.run_dir / "hparams.json").read_text(encoding="utf-8"))
        cfg = TinyLMConfig.preset(hp.get("preset", "medium"))
        most = (hp.get("cfg") or {}).get("most")
        if most:
            cfg = with_most_knobs(cfg, MostKnobs(**most))
        attn = "softmax" if Path(self.ckpt).name.startswith("softmax") else "most"
        self.cfg = cfg
        self.attn = attn
        self.model_net = TinyLM(cfg, attn=attn)
        state = torch.load(self.run_dir / self.ckpt, map_location="cpu", weights_only=True)
        self.model_net.load_state_dict(state, strict=True)
        self.model_net.eval()
        n_param = sum(p.numel() for p in self.model_net.parameters())
        # `model` czyta listener i Holon do logów
        self.model = f"{attn}:{self.run_dir.name}/{self.ckpt} ({n_param} param)"

    def generate(self, prompt: str, *, n_bytes: int | None = None, temperature: float = 0.7) -> str:
        """Ciąg dalszy `prompt`: `n_bytes` bajtów, próbkowanie z temperaturą, stały seed."""
        v = self.cfg.vocab_size
        ids = [min(b, v - 1) for b in prompt.encode("utf-8")][-(self.cfg.max_seq // 2):] or [32]
        gen: list[int] = []
        g = torch.Generator().manual_seed(self.seed)
        t = max(float(temperature), 1e-3)
        with torch.no_grad():
            for _ in range(self.n_bytes if n_bytes is None else n_bytes):
                ctx = (ids + gen)[-self.cfg.max_seq:]
                logits = self.model_net(torch.tensor([ctx]))[0, -1] / t
                gen.append(int(torch.multinomial(torch.softmax(logits, -1), 1, generator=g)))
        return bytes(gen).decode("utf-8", errors="replace")

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> str:
        prompt = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
        # max_tokens liczone jak tokeny ~4 bajty; model i tak jest bajtowy
        return self.generate(prompt, n_bytes=min(self.n_bytes, max_tokens * 4), temperature=temperature)


def register_with_holon(holon_llm: Any = None, **kw: Any) -> None:
    """Zarejestruj Most jako lokalną fabrykę `holon_llm` (backend `local` / `auto`)."""
    if holon_llm is None:
        import holon_llm  # noqa: PLC0415 — Karmin_Ae na sys.path
    holon_llm.register_local_model_factory(lambda **_: MostChat(**kw))


def _karmin_ae() -> Path:
    return Path(os.environ.get("KARMIN_AE") or r"C:\Users\drwis\Karmin_Ae")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Most (lm_tiny) jako backend LLM Holona")
    ap.add_argument("prompt", nargs="?", default="", help="tekst do dopisania (bez --listen)")
    ap.add_argument("--run", default=None, help="katalog przebiegu LM (runs/…)")
    ap.add_argument("--ckpt", default=None, help="plik .pt (most_seed0.pt, softmax_seed1.pt, …)")
    ap.add_argument("--bytes", type=int, default=None, help="ile bajtów generować")
    ap.add_argument("--listen", action="store_true", help="uruchom karmazyn_listener z Mostem")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7777)
    a = ap.parse_args(argv)
    kw = {"run_dir": a.run, "ckpt": a.ckpt, "n_bytes": a.bytes}
    if a.listen:
        ae = _karmin_ae()
        sys.path.insert(0, str(ae))
        os.chdir(ae)
        import holon_llm  # noqa: PLC0415

        register_with_holon(holon_llm, **kw)
        os.environ["HOLON_LLM_BACKEND"] = "local"
        import karmazyn_listener  # noqa: PLC0415

        karmazyn_listener.run(a.host, a.port)
        return 0
    chat = MostChat(**kw)
    print(f"[{chat.model}]", file=sys.stderr)
    print(chat.generate(a.prompt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
