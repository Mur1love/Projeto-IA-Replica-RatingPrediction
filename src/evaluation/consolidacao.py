"""Consolidação de resultados para a apresentação final (Issue 38, Tarefa 24).

Funções puras que leem os JSON/CSV versionados em ``results/metrics/`` e montam
tabelas (``.csv`` com ponto decimal; ``.md`` com vírgula, pronto para slides) e a
figura das matrizes de confusão lado a lado. O CLI está em
``scripts/consolidar_apresentacao.py``.

Convenções (herdadas do repositório):

* ratings na escala 1..5 para MAE/RMSE; AUC do artigo = classes 4–5 estrelas
  positivas a partir de predições binárias;
* média ± desvio-padrão entre os 5 folds com ``ddof=1`` (como ``article_protocol``);
* ``n/d`` para métrica não registrada (por exemplo, AUC do baseline da LR).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# Tabela 3 do artigo, linha XGBoost (média ± desvio entre os 5 folds; 58 features).
# Fonte: docs/diferencas.md, seções 4.1 e 7.1.
ARTICLE_XGBOOST_TABELA3 = {
    "mae": (0.9499, 0.0047),
    "rmse": (1.3721, 0.0055),
    "auc": (0.7390, 0.0046),
}

_COLUNAS_DE_CONTAGEM = re.compile(r"^(fold$|n_)|^(fit_seconds|n_)")


def fmt(valor: float | None, ndigits: int = 4) -> str:
    """Número em pt-BR (vírgula decimal, ponto de milhar); ``n/d`` se ausente."""
    if valor is None:
        return "n/d"
    texto = f"{valor:,.{ndigits}f}"
    return texto.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def fmt_tempo(segundos: float | None) -> str:
    """Tempo em pt-BR; acima de 1 h acrescenta a estimativa em horas."""
    if segundos is None:
        return "n/d"
    if segundos < 3600:
        return f"{fmt(segundos, 1)} s"
    horas = segundos / 3600
    return f"{fmt(segundos, 0)} s (≈ {fmt(horas, 1)} h)"


# --- leitura dos JSON ----------------------------------------------------------


def _ambiente_de(payload: dict) -> str | None:
    env = payload.get("environment")
    if isinstance(env, dict) and "colab" in env:
        return "Colab" if env["colab"] else "local"
    ambiente = payload.get("protocol", {}).get("environment")
    if isinstance(ambiente, str):
        return {"colab": "Colab"}.get(ambiente, ambiente)
    return None


def carregar_modelo_tfidf(
    caminho_json: str | Path, acc_adjacente_externa: float | None = None
) -> dict:
    """Normaliza os dois formatos de JSON em ``results/metrics/``.

    Formato padronizado (Tarefas 16–21): ``classification`` + ``test_metrics`` +
    ``timing_seconds``. Formato do baseline (Issue 7): ``metrics_logreg``, sem
    Acc±1 — neste caso ``acc_adjacente_externa`` é obrigatório e deve vir da
    verificação (``baseline_logreg_acc_adjacent.json``).
    """
    caminho = Path(caminho_json)
    payload = json.loads(caminho.read_text(encoding="utf-8"))
    base = {
        "nome_arquivo": caminho.name,
        "fonte": str(caminho),
        "acuracia": None,
        "f1_macro": None,
        "f1_weighted": None,
        "acc_adjacent": None,
        "mae": None,
        "rmse": None,
        "auc": None,
        "n_test": None,
        "tempo_busca_s": None,
        "tempo_folds_s": None,
        "ambiente": None,
        "timing": {},
    }
    if "metrics_logreg" in payload:
        if acc_adjacente_externa is None:
            raise ValueError(
                f"{caminho.name}: JSON do baseline não registra Acc±1; "
                "informe acc_adjacente_externa (verificação baseline_logreg_acc_adjacent.json)"
            )
        m = payload["metrics_logreg"]
        base.update(
            acuracia=m.get("accuracy"),
            f1_macro=m.get("f1_macro"),
            acc_adjacent=acc_adjacente_externa,
            mae=m.get("mae"),
            rmse=m.get("rmse"),
        )
        return base

    if "classification" in payload:
        cls = payload["classification"]
        test = payload.get("test_metrics", {})
        timing = payload.get("timing_seconds", {})
        base.update(
            acuracia=cls.get("accuracy"),
            f1_macro=cls.get("f1_macro"),
            f1_weighted=cls.get("f1_weighted"),
            acc_adjacent=cls.get("accuracy_adjacent"),
            mae=test.get("mae"),
            rmse=test.get("rmse"),
            auc=test.get("auc"),
            n_test=payload.get("data", {}).get("n_test"),
            tempo_busca_s=timing.get("search_and_refit", timing.get("search_and_refit_s")),
            tempo_folds_s=timing.get("folds_fit_total_s", timing.get("folds_and_artifacts")),
            ambiente=_ambiente_de(payload),
            timing=timing,
        )
        return base

    raise ValueError(f"{caminho.name}: formato de JSON não reconhecido para consolidação")


def media_folds(caminho_csv: str | Path) -> dict[str, tuple[float, float]]:
    """Média ± desvio-padrão (``ddof=1``) por coluna numérica, ignorando contagens.

    Colunas ignoradas: ``fold``, ``n_*`` e ``fit_seconds`` (tempo, tratado à parte).
    """
    df = pd.read_csv(caminho_csv)
    colunas = [
        c for c in df.columns
        if not _COLUNAS_DE_CONTAGEM.search(c) and pd.api.types.is_numeric_dtype(df[c])
    ]
    agregados: dict[str, tuple[float, float]] = {}
    for coluna in colunas:
        serie = df[coluna].dropna()
        agregados[coluna] = (float(serie.mean()), float(serie.std(ddof=1)))
    return agregados


# --- tabelas --------------------------------------------------------------------


def tabela_classificacao(modelos: list[dict]) -> list[dict]:
    """Uma linha por modelo com Acurácia, F1-macro, Acc±1, MAE, RMSE e AUC."""
    linhas = []
    for m in modelos:
        linhas.append({
            "Modelo": m["nome"],
            "Acurácia": fmt(m["acuracia"]),
            "F1 macro": fmt(m["f1_macro"]),
            "Acc±1": fmt(m["acc_adjacent"]),
            "F1 weighted": fmt(m["f1_weighted"]),
            "MAE (estrelas)": fmt(m["mae"]),
            "RMSE (estrelas)": fmt(m["rmse"]),
            "AUC (4–5 estrelas)": fmt(m["auc"]),
        })
    return linhas


def tabela_tabela3_xgboost(
    folds: dict[str, tuple[float, float]],
    teste: dict[str, float],
    artigo: dict[str, tuple[float, float]] | None = None,
) -> list[dict]:
    """Tabela 3 do artigo (XGBoost, 58 features) × XGBoost + TF-IDF da réplica."""
    artigo = artigo or ARTICLE_XGBOOST_TABELA3
    rotulos = {"mae": "MAE (estrelas)", "rmse": "RMSE (estrelas)", "auc": "AUC"}
    linhas = []
    for chave, rotulo in rotulos.items():
        media_artigo, desvio_artigo = artigo[chave]
        media_folds_v, desvio_folds = folds[chave]
        linhas.append({
            "Métrica": rotulo,
            "Artigo (Tabela 3, 58 features)": f"{fmt(media_artigo)} ± {fmt(desvio_artigo)}",
            "XGBoost + TF-IDF (5 folds)": f"{fmt(media_folds_v)} ± {fmt(desvio_folds)}",
            "XGBoost + TF-IDF (teste oficial)": fmt(teste[chave]),
            "Δ (folds − artigo)": fmt(media_folds_v - media_artigo),
        })
    return linhas


def tabela_tempos(registros: list[dict]) -> list[dict]:
    """Tempos de treino por modelo, com ambiente e observação."""
    linhas = []
    for r in registros:
        linhas.append({
            "Modelo": r["modelo"],
            "Ambiente": r.get("ambiente") or "",
            "Busca + refit": fmt_tempo(r.get("busca_s")),
            "Folds + artefatos": fmt_tempo(r.get("folds_s")),
            "Observação": r.get("observacao") or "",
        })
    return linhas


# --- persistência ----------------------------------------------------------------


def _e_numero(texto: str) -> bool:
    return bool(re.fullmatch(r"-?\d+(?:[.,]\d+)?", texto))


def salvar_tabela_csv(linhas: list[dict], caminho: str | Path) -> Path:
    """CSV com ``;`` (Excel pt-BR) e ponto decimal nas células numéricas."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    colunas = list(linhas[0].keys())
    linhas_csv = [";".join(colunas)]
    for linha in linhas:
        celulas = [
            str(linha[c]).replace(",", ".") if _e_numero(str(linha[c])) else str(linha[c])
            for c in colunas
        ]
        linhas_csv.append(";".join(celulas))
    caminho.write_text("\n".join(linhas_csv) + "\n", encoding="utf-8")
    return caminho


def salvar_tabela_md(
    linhas: list[dict],
    caminho: str | Path,
    titulo: str,
    colunas: list[str] | None = None,
    colunas_numericas: set[str] | None = None,
) -> Path:
    """Tabela Markdown com vírgula decimal; colunas numéricas alinhadas à direita."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    colunas = colunas or list(linhas[0].keys())
    if colunas_numericas is None:
        colunas_numericas = set(colunas[1:])
    texto = [f"# {titulo}", ""]
    texto.append("| " + " | ".join(colunas) + " |")
    texto.append("| " + " | ".join("---:" if c in colunas_numericas else "---" for c in colunas) + " |")
    for linha in linhas:
        texto.append("| " + " | ".join(str(linha[c]) for c in colunas) + " |")
    caminho.write_text("\n".join(texto) + "\n", encoding="utf-8")
    return caminho


# --- figura -----------------------------------------------------------------------


def _fonte_titulo(tamanho: int = 26):
    """DejaVu Sans (via matplotlib, dependência do repo); fallback: fonte padrão."""
    try:
        from matplotlib import font_manager

        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), tamanho)
    except Exception:  # matplotlib ausente ou fonte não encontrada
        try:
            return ImageFont.load_default(size=tamanho)
        except TypeError:  # Pillow < 10.1: fonte padrão de tamanho fixo
            return ImageFont.load_default()


def figura_matrizes_lado_a_lado(
    paineis: list[Path],
    caminho_saida: str | Path,
    *,
    altura: int = 520,
    titulo: str = "Matrizes de confusão — teste oficial (10.292 avaliações)",
) -> Path:
    """Monta os PNGs das matrizes em uma grade 2×3 (5 painéis + célula vazia).

    Todos os painéis são escalados à mesma altura, mantendo a proporção. Levanta
    ``FileNotFoundError`` nomeando o arquivo ausente.
    """
    caminho_saida = Path(caminho_saida)
    imagens = []
    for painel in paineis:
        if not Path(painel).is_file():
            raise FileNotFoundError(f"matriz de confusão ausente: {painel}")
        im = Image.open(painel).convert("RGB")
        largura = round(im.width * altura / im.height)
        imagens.append(im.resize((largura, altura), Image.LANCZOS))

    colunas, margem, faixa_titulo = 3, 24, 48
    linhas = (len(imagens) + colunas - 1) // colunas
    largura_col = max(im.width for im in imagens)
    largura_total = colunas * largura_col + (colunas + 1) * margem
    altura_total = faixa_titulo + linhas * altura + (linhas + 1) * margem
    tela = Image.new("RGB", (largura_total, altura_total), "white")
    if titulo:
        ImageDraw.Draw(tela).text((margem, margem // 2), titulo, fill="black", font=_fonte_titulo())
    for i, im in enumerate(imagens):
        linha, col = divmod(i, colunas)
        x = margem + col * (largura_col + margem)
        y = faixa_titulo + margem + linha * (altura + margem)
        tela.paste(im, (x, y))
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    tela.save(caminho_saida)
    return caminho_saida
