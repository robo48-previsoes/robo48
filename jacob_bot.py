"""
Robô nº 48 (Mesa de Ideias) — variação do robô oficial da Metaculus.

Diferenças em relação ao modelo oficial (FallTemplateBot2026), só nas perguntas sim/não:
1. Data "de hoje" configurável (as_of). No teste com perguntas antigas o robô
   acha que está no dia em que a pergunta abriu, e não em 2026-12-07.
2. Começa pela taxa-base ("quantas vezes coisas assim acontecem").
3. Um passo de crítico: outro chamado lê o raciocínio e propõe um número.
   Resposta final = média do primeiro número e do número do crítico.
   (Ideia inspirada no relato público do 1º lugar do verão de 2026, que usou
   um laço de debate; aqui é a versão barata, com 1 rodada.)
4. Limita a resposta entre 2% e 98% (erro grande custa muito na pontuação).

Tudo o mais (perguntas numéricas, de múltipla escolha, envio, comentários)
fica igual ao modelo oficial.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime

from forecasting_tools import (
    BinaryPrediction,
    BinaryQuestion,
    ReasonedPrediction,
    clean_indents,
    structure_output,
)

from main import FallTemplateBot2026

logger = logging.getLogger(__name__)

_PROB = re.compile(r"Probability:\s*\**\s*(\d{1,3}(?:[.,]\d+)?)\s*%", re.IGNORECASE)


def ler_probabilidade(texto: str) -> float | None:
    """Lê 'Probability: ZZ%' sem gastar chamada de modelo. None se não achar."""
    achados = _PROB.findall(texto or "")
    if not achados:
        return None
    v = float(achados[-1].replace(",", ".")) / 100
    return v if 0 <= v <= 1 else None


class TemplateComData(FallTemplateBot2026):
    """Modelo oficial, igualzinho, mas com a data de 'hoje' configurável (para o teste)."""

    as_of: datetime | None = None

    def _hoje(self) -> str:
        return (self.as_of or datetime.now()).strftime("%Y-%m-%d")

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {self._hoje()}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        p = ler_probabilidade(reasoning)
        if p is None:  # não achou o número: usa o leitor do modelo oficial
            return await super()._binary_prompt_to_forecast(question, prompt)
        p = max(0.01, min(0.99, p))
        return ReasonedPrediction(prediction_value=p, reasoning=reasoning)


class JacobBot(TemplateComData):
    """Versão do robô nº 48: taxa-base + 1 rodada de crítico."""

    async def _parse_prob(self, text: str) -> float:
        rapido = ler_probabilidade(text)
        if rapido is not None:
            return rapido
        pred: BinaryPrediction = await structure_output(
            text,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions="Extract the final probability the text gives for the binary question.",
        )
        return pred.prediction_in_decimal

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        hoje = self._hoje()
        pergunta = clean_indents(
            f"""
            Question: {question.question_text}

            Background: {question.background_info}

            Resolution criteria (not yet satisfied): {question.resolution_criteria}

            Fine print: {question.fine_print}

            Research notes: {research or "(none)"}

            Today is {hoje}. The question closes on {question.close_time} and is scheduled to resolve on {question.scheduled_resolution_time}.
            """
        )
        prompt1 = clean_indents(
            f"""
            You are an experienced, well-calibrated superforecaster.

            {pergunta}

            Work in this order:
            1. Reference class: name 1-2 reference classes and estimate the base rate for events like this in a window of this length.
            2. Status quo: what happens if nothing changes before the deadline? How much time is left?
            3. Specifics: list the strongest evidence that should move you away from the base rate, in each direction.
            4. Resolution traps: any wording in the criteria that makes Yes or No easier than it looks?
            5. Final number. Avoid overconfidence, but do not hedge to 50% without reason.

            The last thing you write is: "Probability: ZZ%", 0-100
            """
        )
        raciocinio1 = await self.get_llm("default", "llm").invoke(prompt1)
        p1 = await self._parse_prob(raciocinio1)

        prompt2 = clean_indents(
            f"""
            You are a skeptical reviewer of forecasts. Another forecaster wrote the analysis below.
            Find its biggest mistakes (wrong base rate, ignored status quo, misread resolution criteria,
            overconfidence or underconfidence) and give your own probability.

            {pergunta}

            Their analysis:
            ```
            {raciocinio1}
            ```

            Be brief. The last thing you write is: "Probability: ZZ%", 0-100
            """
        )
        raciocinio2 = await self.get_llm("default", "llm").invoke(prompt2)
        p2 = await self._parse_prob(raciocinio2)

        final = max(0.02, min(0.98, (p1 + p2) / 2))
        texto = clean_indents(
            f"""
            Forecast (first pass): {p1:.0%}. Critic's forecast: {p2:.0%}. Final (average, clipped 2-98%): {final:.0%}.

            ## First pass
            {raciocinio1}

            ## Critic
            {raciocinio2}
            """
        )
        logger.info(f"JacobBot {question.page_url}: p1={p1:.3f} p2={p2:.3f} final={final:.3f}")
        return ReasonedPrediction(prediction_value=final, reasoning=texto)
