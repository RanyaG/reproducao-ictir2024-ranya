#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Controle complementar: executa a função ROUGE-L ORIGINAL do notebook ICTIR 2024.

Este controle executa as células e funções dos autores sem alterá-las e usa uma
comparação completa A4/U5 de 500 diálogos gerados. Ele não substitui executar
integralmente a célula experimental principal (a qual percorre todas as
combinações), mas comprova uma execução direta do código original nas mesmas
entradas em que a implementação acelerada é conferida.

Execute na raiz do repositório original, junto de
ictir_2024_experimentation.ipynb e reproducao_ictir2024_jsd_sequencial.py.
"""

import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from reproducao_ictir2024_jsd_sequencial import (
    load_original_notebook,
    make_fast_rouge,
)

NOTEBOOK = Path("ictir_2024_experimentation.ipynb")
OUTDIR = Path("resultados_ictir2024")
OUTFILE = OUTDIR / "controle_codigo_original_A4_U5.json"
SEED = 20261212
N_SYNTHETIC = 500


def main():
    if not NOTEBOOK.is_file():
        raise SystemExit("ERRO: abra o PowerShell na pasta do repositorio original.")
    print("Carregando as células ORIGINAIS do notebook, sem modificações...", flush=True)
    env = load_original_notebook()
    original = env["compute_rouge_score"]
    scorer = env["rouge_scorer"].RougeScorer(["rougeL"])
    accelerated = make_fast_rouge(scorer._tokenizer)
    reference = env["USER_SIMULATORS"]["U4"]
    simulator = env["USER_SIMULATORS"]["U5"]

    random.seed(SEED)
    np.random.seed(SEED)
    print("Gerando 500 diálogos com a função ORIGINAL sample_dialogues (A4/U5)...", flush=True)
    generated = env["sample_dialogues"](
        env["CONVERSATIONAL_AGENTS"]["A4"]["transition_probabilities"],
        simulator.transition_probabilities,
        N_SYNTHETIC,
        simulator.patience,
        simulator.inclination,
    )
    dialogues = [d for d, success in generated]
    outcomes = [success for d, success in generated]
    if len(dialogues) != N_SYNTHETIC:
        raise RuntimeError(f"Esperados 500 diálogos, obtidos {len(dialogues)}")

    print(f"Executando função ORIGINAL compute_rouge_score com "
          f"{len(reference.historical_dialogues)} × {len(dialogues)} pares...", flush=True)
    t0 = time.perf_counter()
    original_rouge = float(original(reference.historical_dialogues, dialogues))
    elapsed_original = time.perf_counter() - t0

    t1 = time.perf_counter()
    accelerated_rouge = float(accelerated(reference.historical_dialogues, dialogues))
    elapsed_accelerated = time.perf_counter() - t1
    delta = abs(original_rouge - accelerated_rouge)
    equivalent = math.isclose(original_rouge, accelerated_rouge, rel_tol=0.0, abs_tol=1e-12)
    success = float(env["compute_success_rate"](outcomes))
    historical_success = float(env["compute_success_rate"](reference.historical_outcomes))

    print(f"ROUGE-L original:  {original_rouge:.12f}")
    print(f"ROUGE-L otimizado: {accelerated_rouge:.12f}")
    print(f"Diferença absoluta: {delta:.3g} | equivalência: {'SIM' if equivalent else 'NÃO'}")
    print(f"Taxa de sucesso sintética (função original): {success:.6f}")
    print(f"Tempo original: {elapsed_original:.2f}s | otimizado: {elapsed_accelerated:.2f}s")

    payload = {
        "finalidade": "controle complementar de execução das funções dos autores; não substitui o notebook inteiro",
        "data_utc": datetime.now(timezone.utc).isoformat(),
        "notebook_original_sha256": hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest(),
        "agente": "A4", "simulador": "U5", "semente": SEED,
        "numero_dialogos_historicos": len(reference.historical_dialogues),
        "numero_dialogos_gerados": len(dialogues),
        "pares_rouge_original": len(reference.historical_dialogues) * len(dialogues),
        "rouge_l_original": original_rouge,
        "rouge_l_otimizado": accelerated_rouge,
        "diferenca_absoluta": delta,
        "equivalencia_verificada": equivalent,
        "taxa_sucesso_historica": historical_success,
        "taxa_sucesso_sintetica": success,
        "tempo_original_segundos": elapsed_original,
        "tempo_otimizado_segundos": elapsed_accelerated,
        "nota": "Uma comparação completa usando as mesmas entradas; não implica reprodução exata das sementes dos autores.",
    }
    OUTDIR.mkdir(parents=True, exist_ok=True)
    tmp = OUTFILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(OUTFILE)
    print(f"Evidência registrada em: {OUTFILE}", flush=True)
    if not equivalent:
        raise SystemExit("ALERTA: divergência acima da tolerância; NÃO ignorar.")
    print("CONTROLE CONCLUÍDO COM SUCESSO.")


if __name__ == "__main__":
    main()
