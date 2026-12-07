"""
Teste com perguntas já resolvidas (meta da semana 1 do robô nº 48).

O que faz:
- Busca N perguntas sim/não da Metaculus que já foram resolvidas DEPOIS da
  data de corte do modelo (DATA_CORTE), para o modelo não "saber" a resposta.
- Roda o modelo oficial (TemplateComData) e o robô nº 48 (JacobBot) nas
  mesmas perguntas, SEM publicar nada e SEM pesquisa na internet (pesquisa
  hoje traria a resposta pronta e o teste viraria cola).
- Mede: falhas, custo por pergunta (US$) e erro (Brier: quanto menor, melhor).
- Grava resultados/backtest-AAAAMMDD-HHMM.json e .md.

Variáveis de ambiente:
  METACULUS_TOKEN  (obrigatória)   OPENROUTER_API_KEY ou outra chave de modelo
  N_PERGUNTAS (padrão 60)          DATA_CORTE (padrão 2026-08-01)
  TETO_USD (padrão 30)             MODELO (opcional, ex.: openrouter/anthropic/...)
  SO_JACOB=1 para rodar só o robô nº 48 (metade do custo)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path

import dotenv

from bot_helpers import silence_noisy_dependencies

silence_noisy_dependencies()

from forecasting_tools import GeneralLlm, MetaculusClient  # noqa: E402
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (  # noqa: E402
    MonetaryCostManager,
)
from forecasting_tools.helpers.metaculus_client import ApiFilter  # noqa: E402

from jacob_bot import JacobBot, TemplateComData  # noqa: E402

dotenv.load_dotenv()
logger = logging.getLogger("backtest")

N = int(os.getenv("N_PERGUNTAS", "60"))
CORTE = datetime.fromisoformat(os.getenv("DATA_CORTE", "2026-08-01")).replace(tzinfo=timezone.utc)
TETO = float(os.getenv("TETO_USD", "30"))
# Padrão: modelo grátis do OpenRouter (lista de 07/12/2026). Troque por variável MODELO.
MODELO = os.getenv("MODELO", "").strip() or "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"
PAUSA_S = float(os.getenv("PAUSA_S", "8"))  # modelo grátis: 20 pedidos/min, 50/dia sem crédito
MAX_PERGUNTAS_HOJE = int(os.getenv("MAX_PERGUNTAS_HOJE", "20"))
PROGRESSO = Path("resultados/progresso.json")
SO_JACOB = os.getenv("SO_JACOB", "") == "1"


def ler_progresso() -> dict:
    return json.loads(PROGRESSO.read_text()) if PROGRESSO.exists() else {}


def gravar_progresso(prog: dict) -> None:
    PROGRESSO.parent.mkdir(exist_ok=True)
    PROGRESSO.write_text(json.dumps(prog, ensure_ascii=False, indent=1))


async def buscar_perguntas() -> list:
    """Na 1ª vez escolhe as N perguntas e grava a lista; nos outros dias usa a mesma lista."""
    client = MetaculusClient()
    prog = ler_progresso()
    if prog.get("_posts"):
        return [client.get_question_by_post_id(pid) for pid in prog["_posts"]]
    filtro = ApiFilter(
        allowed_types=["binary"],
        allowed_statuses=["resolved"],
        scheduled_resolve_time_gt=CORTE,
        num_forecasters_gte=5,
        order_by="-published_time",
    )
    brutas = await client.get_questions_matching_filter(
        filtro, num_questions=N * 3, randomly_sample=False, error_if_question_target_missed=False
    )
    boas = []
    for q in brutas:
        if q.resolution_string not in ("yes", "no"):
            continue
        if q.open_time is None or q.open_time < CORTE:
            continue  # abriu antes do corte: o modelo pode ter lido sobre ela
        boas.append(q)
        if len(boas) >= N:
            break
    prog["_posts"] = [int(q.page_url.rstrip("/").split("/")[-1]) for q in boas]
    gravar_progresso(prog)
    return boas


def montar_bot(cls, previsoes_por_relatorio: int):
    llms = {
        "researcher": "no_research",
        "default": GeneralLlm(model=MODELO, temperature=0.3, timeout=180, allowed_tries=3),
        "parser": GeneralLlm(model=MODELO, temperature=0, timeout=120, allowed_tries=2),
        "summarizer": GeneralLlm(model=MODELO, temperature=0, timeout=120, allowed_tries=2),
    }
    return cls(
        research_reports_per_question=1,
        predictions_per_research_report=previsoes_por_relatorio,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=False,  # NUNCA publica no teste
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        llms=llms,
    )


async def rodar(nome: str, cls, previsoes: int, perguntas: list) -> dict:
    """Continua de onde parou (o modelo grátis só deixa ~50 pedidos por dia)."""
    prog = ler_progresso()
    feitas = prog.setdefault(nome, {})
    novas = 0
    gasto = 0.0
    with MonetaryCostManager(TETO) as custo:
        for q in perguntas:
            if str(q.id_of_question) in feitas and "brier" in feitas[str(q.id_of_question)]:
                continue
            if novas >= MAX_PERGUNTAS_HOJE:
                break
            novas += 1
            await asyncio.sleep(PAUSA_S)
            bot = montar_bot(cls, previsoes)
            bot.as_of = q.open_time
            try:
                rep = (await bot.forecast_questions([q], return_exceptions=True))[0]
                if isinstance(rep, BaseException):
                    raise rep
                p = float(rep.prediction)
                y = 1.0 if q.resolution_string == "yes" else 0.0
                feitas[str(q.id_of_question)] = {"url": q.page_url, "p": round(p, 4), "resultado": int(y), "brier": round((p - y) ** 2, 4)}
            except Exception as e:  # conta como falha
                feitas[str(q.id_of_question)] = {"url": q.page_url, "erro": repr(e)[:300]}
                logger.error(f"{nome} falhou em {q.page_url}: {e!r}")
            gravar_progresso(prog)
        gasto = custo.current_usage
    prog.setdefault("_custo_usd", {})
    prog["_custo_usd"][nome] = round(prog["_custo_usd"].get(nome, 0) + gasto, 4)
    gravar_progresso(prog)
    ids = {str(q.id_of_question) for q in perguntas}
    linhas = [dict(id=int(k), **v) for k, v in feitas.items() if k in ids]
    ok = [l["brier"] for l in linhas if "brier" in l]
    falhas = sum(1 for l in linhas if "erro" in l)
    gasto = prog["_custo_usd"][nome]
    return {
        "robo": nome,
        "perguntas": len(perguntas),
        "tentadas": len(linhas),
        "respondidas": len(ok),
        "falhas": falhas,
        "brier_medio": round(statistics.mean(ok), 4) if ok else None,
        "custo_total_usd": round(gasto, 4),
        "custo_por_pergunta_usd": round(gasto / max(1, len(linhas)), 4),
        "linhas": linhas,
    }


async def main() -> None:
    perguntas = await buscar_perguntas()
    logger.info(f"{len(perguntas)} perguntas resolvidas depois de {CORTE.date()}")
    resultados = []
    if not SO_JACOB:
        resultados.append(await rodar("modelo_oficial", TemplateComData, 1, perguntas))
    resultados.append(await rodar("robo_48", JacobBot, 1, perguntas))

    agora = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    pasta = Path("resultados")
    pasta.mkdir(exist_ok=True)
    (pasta / f"backtest-{agora}.json").write_text(json.dumps(
        {"data_corte": str(CORTE.date()), "modelo": MODELO or "padrão do forecasting-tools", "resultados": resultados},
        ensure_ascii=False, indent=1))
    md = [f"# Teste com perguntas resolvidas — {agora} UTC", "",
          f"Perguntas: {len(perguntas)} (resolvidas depois de {CORTE.date()}). Modelo: {MODELO or 'padrão'}.", "",
          "| Robô | Respondidas | Falhas | Erro médio (Brier, menor é melhor) | US$ por pergunta |",
          "|---|---|---|---|---|"]
    for r in resultados:
        md.append(f"| {r['robo']} | {r['respondidas']} | {r['falhas']} | {r['brier_medio']} | {r['custo_por_pergunta_usd']} |")
    md += ["", "Referência: responder sempre 50% dá Brier 0,25."]
    (pasta / f"backtest-{agora}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    asyncio.run(main())
