"""
Teste do robô nº 48 SEM chave nenhuma: troca o modelo de IA por respostas falsas
e confere que o robô e o teste de perguntas resolvidas rodam sem erro.
Roda no GitHub (aba Actions -> "Conferir codigo") a cada mudança no código.
"""
import asyncio
import os
import sys
import tempfile
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OPENROUTER_API_KEY", "falso")
os.environ.setdefault("METACULUS_TOKEN", "falso")

from forecasting_tools import BinaryPrediction, BinaryQuestion, GeneralLlm  # noqa: E402

import backtest  # noqa: E402
import jacob_bot  # noqa: E402
import main  # noqa: E402

RESPOSTAS = iter(["analise...\nProbability: 30%", "critica...\nProbability: 50%"] * 100)


async def invoke_falso(self, prompt):
    return next(RESPOSTAS)


async def so_falso(text, typ, **k):
    return BinaryPrediction(prediction_in_decimal=0.3)


GeneralLlm.invoke = invoke_falso
jacob_bot.structure_output = so_falso
main.structure_output = so_falso


def pergunta(i, res):
    return BinaryQuestion(
        question_text=f"Pergunta {i}?", id_of_question=i, page_url=f"https://www.metaculus.com/questions/{i}",
        resolution_string=res, open_time=datetime(2026, 9, 1, tzinfo=timezone.utc),
        resolution_criteria="c", fine_print="", background_info="b",
    )


async def rodar():
    perguntas = [pergunta(1, "no"), pergunta(2, "yes"), pergunta(3, "no")]
    backtest.PAUSA_S = 0
    r1 = await backtest.rodar("modelo_oficial", jacob_bot.TemplateComData, 1, perguntas)
    r2 = await backtest.rodar("robo_48", jacob_bot.JacobBot, 1, perguntas)
    for r in (r1, r2):
        print(r["robo"], "respondidas", r["respondidas"], "falhas", r["falhas"], "brier", r["brier_medio"])
        assert r["falhas"] == 0 and r["respondidas"] == 3, r
    assert jacob_bot.ler_probabilidade("x Probability: **37.5%**") == 0.375
    assert jacob_bot.ler_probabilidade("nada") is None
    print("OK: 0 falha")


if __name__ == "__main__":
    os.chdir(tempfile.mkdtemp())
    backtest.PROGRESSO = backtest.Path("resultados/progresso.json")
    asyncio.run(rodar())
