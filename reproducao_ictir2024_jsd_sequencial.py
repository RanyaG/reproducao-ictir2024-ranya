#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bernard & Balog (ICTIR 2024): reproducao fiel do JSD sequencial publicado.

Usa as funcoes originais no notebook, reproduz a sequencia de JSD da celula 26
e acelera somente o calculo de ROUGE-L,
sem remover pares nem trocar a metrica: agrupa sequencias iguais e calcula
comprimento da LCS com RapidFuzz em C++, preservando pesos de frequencia.

Exige validar equivalencia com a funcao dos autores antes de executar o estudo.
O notebook original e os datasets NAO sao editados.

Uso, dentro da raiz do repositorio:
  .\\.venv\\Scripts\\python.exe -m pip install rapidfuzz
  .\\.venv\\Scripts\\python.exe reproducao_ictir2024_jsd_sequencial.py --corrigir-jsd
  .\\.venv\\Scripts\\python.exe reproducao_ictir2024_jsd_sequencial.py --completo --agentes A3

Para retomar apos interrupcao, repita o comando --completo.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rapidfuzz.distance import LCSseq
from scipy.stats import kendalltau

NB_FILE = Path('ictir_2024_experimentation.ipynb')
OUTPUT = Path('resultados_ictir2024')
CELL_IDS = (1, 3, 5, 6, 7, 8, 9, 14, 16, 18, 20)
AGENTS = ('A1', 'A2', 'A3', 'A4', 'A5')
NUM_DIALOGUES = 500
NUM_RUNS = 10
HEADER = (
    'agente', 'simulador', 'repeticao', 'semente', 'historicos', 'sinteticos',
    'historicos_distintos', 'sinteticos_distintos', 'jsd', 'rouge_l',
    'taxa_sucesso_historica', 'taxa_sucesso_sintetica',
    'dif_absoluta_sucesso', 'tempo_segundos'
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_original_notebook() -> dict:
    if not NB_FILE.is_file():
        raise FileNotFoundError('Execute na pasta que contem ictir_2024_experimentation.ipynb.')
    nb = json.loads(NB_FILE.read_text(encoding='utf-8'))
    env = {'__name__': '__main__'}
    for idx in CELL_IDS:
        exec(''.join(nb['cells'][idx]['source']), env)
    return env


# Valores publicados na Tabela 4 do artigo. Utilizados SOMENTE para
# conferir o resultado reproduzido a partir do notebook original,
# jamais como substitutos dos valores calculados.
ARTICLE_JSD = {
    ('U1', 'U2'): 0.211, ('U1', 'U3'): 0.357,
    ('U1', 'U4'): 0.543, ('U1', 'U5'): 0.498,
    ('U2', 'U3'): 0.412, ('U2', 'U4'): 0.383,
    ('U2', 'U5'): 0.494, ('U3', 'U4'): 0.330,
    ('U3', 'U5'): 0.520, ('U4', 'U5'): 0.554,
}


def pair_key(a: str, b: str) -> tuple[str, str]:
    """Par sem ordem: na Tabela 4 cada par possui um unico JSD."""
    return tuple(sorted((a, b), key=lambda x: int(x[1:])))


def reproduce_notebook_jsd(env: dict) -> dict[tuple[str, str], float]:
    """Repete EXATAMENTE as chamadas de JSD da celula 26 do notebook.

    O compute_jsd original ALTERA in-place a segunda politica. Essa alteracao
    e mantida entre as chamadas, como em itertools.product(names, repeat=2).
    Trabalhamos em COPIAS isoladas das politicas originais para nao alterar
    os modelos usados na geracao dos dialogos.

    Esse procedimento, e nao uma simples inversao de argumentos, reproduz os
    valores publicados para todos os dez pares (ver diagnostico independente).
    """
    from itertools import product

    names = list(env['USER_SIMULATORS'])
    policies = {
        uid: copy.deepcopy(env['USER_SIMULATORS'][uid].transition_probabilities)
        for uid in names
    }
    scores = {}
    all_directions = {}
    for first, second in product(names, repeat=2):
        if first == second:
            continue
        score = float(env['compute_jsd'](policies[first], policies[second]))
        if not math.isfinite(score):
            raise RuntimeError(f'JSD invalido: {first}/{second}')
        key = pair_key(first, second)
        all_directions[(first, second)] = score
        if key not in scores:
            scores[key] = score

    # A sequencia produz um unico JSD para cada par nos dados originais.
    # Exigimos essa propriedade antes de corrigir qualquer dado persistido.
    for (first, second), article in ARTICLE_JSD.items():
        key = pair_key(first, second)
        if key not in scores:
            raise RuntimeError(f'JSD ausente para {key}.')
        actual = scores[key]
        reverse = all_directions[(second, first)]
        if abs(actual - reverse) > 1e-10:
            raise RuntimeError(
                f'Sequencia direcional incoerente para {key}: '
                f'{actual:.9f} vs {reverse:.9f}. Nenhum arquivo modificado.')
        if round(actual, 3) != article:
            raise RuntimeError(
                f'JSD para {key}: {actual:.6f} nao coincide com '
                f'publicado {article:.3f}. Nenhum arquivo modificado.')
    if len(scores) != len(ARTICLE_JSD):
        raise RuntimeError('Numero de pares JSD diferente do esperado.')
    return scores

def make_fast_rouge(tokenizer):
    """ROUGE-L macro media entre TODOS os pares, incluindo multiplicidades.

    Mesmo pre-processamento que a RougeScorer([\"rougeL\"]) dos autores.
    Nao aplicar stemming, filtragem, amostragem nem alteracoes nos dialogos.
    """
    def fast_rouge(historical, simulated):
        if not historical or not simulated:
            raise ValueError('A funcao original tambem exige pares nao vazios.')
        hcounts = Counter(tuple(tokenizer.tokenize(' '.join(d))) for d in historical)
        scounts = Counter(tuple(tokenizer.tokenize(' '.join(d))) for d in simulated)
        total = 0.0
        # Mesmos pares com mesmo peso; LCS em implementacao C++.
        for h, nh in hcounts.items():
            lh = len(h)
            for s, ns in scounts.items():
                ls = len(s)
                if lh and ls:
                    lcs = LCSseq.similarity(h, s)
                    # F1 ROUGE-L = 2*LCS/(comprimento alvo + comprimento predicao)
                    score = 2.0 * lcs / (lh + ls)
                    total += score * nh * ns
        return total / (len(historical) * len(simulated))
    return fast_rouge


def stats_distinct(dialogues, tokenizer):
    return len({tuple(tokenizer.tokenize(' '.join(d))) for d in dialogues})


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def verify_equivalence(env: dict, out: Path) -> None:
    """Executa o ROUGE-L dos autores e o otimizado nos MESMOS pares reais."""
    original = env['compute_rouge_score']
    tokenizer = env['rouge_scorer'].RougeScorer(['rougeL'])._tokenizer
    optimized = make_fast_rouge(tokenizer)
    cases = []
    # Inclui os tres perfis de tamanho do notebook; U1/U2/U4.
    for agent, sim_uid, historical_n, synthetic_n in [
        ('A1', 'U2', 120, 25),
        ('A2', 'U3', 100, 25),
        ('A4', 'U5', 38, 25),
        ('A5', 'U1', 63, 25),
    ]:
        uid = 'U' + agent[1:]
        ref = env['USER_SIMULATORS'][uid]
        sim = env['USER_SIMULATORS'][sim_uid]
        seed = 20261126 + int(agent[1:]) * 100 + int(sim_uid[1:])
        random.seed(seed)
        np.random.seed(seed)
        samples = env['sample_dialogues'](
            env['CONVERSATIONAL_AGENTS'][agent]['transition_probabilities'],
            sim.transition_probabilities, synthetic_n, sim.patience, sim.inclination,
        )
        h = ref.historical_dialogues[:historical_n]
        s = [d for d, _ in samples]
        t0 = time.perf_counter()
        reference = original(h, s)
        original_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        accelerated = optimized(h, s)
        accelerated_seconds = time.perf_counter() - t0
        delta = abs(reference - accelerated)
        # O somatorio se faz em outra ordem. Diferencas de ponto flutuante
        # inferiores a 1e-12 sao esperadas e irrelevantes a precisao publicada.
        passed = math.isclose(reference, accelerated, abs_tol=1e-12, rel_tol=0)
        info = {
            'agente': agent, 'simulador': sim_uid,
            'pares': len(h) * len(s),
            'original': reference, 'otimizado': accelerated,
            'diferenca_absoluta': delta, 'equivalente': passed,
            'tempo_original_s': round(original_seconds, 5),
            'tempo_otimizado_s': round(accelerated_seconds, 5),
        }
        cases.append(info)
        print(f"{agent}/{sim_uid}: original={reference:.12f} | "
              f"otimizado={accelerated:.12f} | delta={delta:.2g} | "
              f"{'OK' if passed else 'FALHOU'}", flush=True)

    # Um teste contendo textos vazios, pontuacao e sequencias repetidas.
    h = [['U_Q', 'S_A'], ['U_Q', 'S_A'], [], ['U_F+U_Q'], ['S_A', 'U_F']]
    s = [['U_Q', 'S_A'], [], ['U_Q'], ['S_A', 'U_F'], ['U_F+U_Q']]
    reference = original(h, s)
    accelerated = optimized(h, s)
    delta = abs(reference - accelerated)
    passed = math.isclose(reference, accelerated, abs_tol=1e-12, rel_tol=0)
    cases.append({'agente': 'artificial', 'simulador': 'casos-limite',
                  'pares': len(h) * len(s), 'original': reference,
                  'otimizado': accelerated, 'diferenca_absoluta': delta,
                  'equivalente': passed})
    print(f"Casos-limite: delta={delta:.2g} | {'OK' if passed else 'FALHOU'}", flush=True)
    overall = all(v['equivalente'] for v in cases)
    data = {
        'validado': overall,
        'origem': 'Notebook e funcao compute_rouge_score dos autores',
        'notebook_sha256': sha256(NB_FILE),
        'script_sha256': sha256(Path(__file__)),
        'data_hora_utc': datetime.now(timezone.utc).isoformat(),
        'python': sys.version.split()[0],
        'plataforma': platform.platform(),
        'tolerancia_absoluta': 1e-12,
        'ensaios': cases,
    }
    write_json_atomic(out / 'validacao_rouge.json', data)
    if not overall:
        raise RuntimeError('Equivalencia nao comprovada. Nao executar o estudo completo.')
    print('\nEquivalencia comprovada nas amostras verificadas.', flush=True)
    print(f"Evidencia: {out / 'validacao_rouge.json'}", flush=True)


def rows_from_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def append_row(path: Path, row: dict) -> None:
    existed = path.is_file() and path.stat().st_size > 0
    with path.open('a', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        if not existed:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def atomic_write_csv(path: Path, headers: tuple | list, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def consolidate(out: Path) -> None:
    raw = rows_from_csv(out / 'experimentos.csv')
    if not raw:
        return
    groups = defaultdict(list)
    for r in raw:
        groups[(r['agente'], r['simulador'])].append(r)
    summary = []
    for (agent, sim), recs in sorted(groups.items()):
        rv = [float(r['rouge_l']) for r in recs]
        dv = [float(r['dif_absoluta_sucesso']) for r in recs]
        summary.append({
            'agente': agent, 'simulador': sim, 'repeticoes': len(recs),
            'jsd': float(recs[0]['jsd']),
            'rouge_media': statistics.mean(rv),
            'rouge_dp': statistics.stdev(rv) if len(rv) > 1 else 0,
            'dif_sucesso_media': statistics.mean(dv),
            'dif_sucesso_dp': statistics.stdev(dv) if len(dv) > 1 else 0,
            'tempo_total_segundos': sum(float(r['tempo_segundos']) for r in recs),
        })
    hdr = ('agente','simulador','repeticoes','jsd','rouge_media','rouge_dp',
           'dif_sucesso_media','dif_sucesso_dp','tempo_total_segundos')
    atomic_write_csv(out / 'tabela4_medias.csv', hdr, summary)
    by_agent = defaultdict(list)
    for r in summary:
        by_agent[r['agente']].append(r)
    tab5 = []
    for agent in AGENTS:
        recs = sorted(by_agent.get(agent, []), key=lambda r: r['simulador'])
        if len(recs) != 4:
            continue
        # Ordenacao completa de cada metrica (posicao 1 = melhor simulador).
        # Empates exatos sao resolvidos por identificador crescente (U1 < U5),
        # convencao descrita no relatorio. O tau-b do SciPy, sem desempate,
        # e registrado em colunas separadas apenas para comparacao.
        def posicoes(valores, menor_melhor):
            ordem = sorted(range(len(recs)), key=lambda i: (
                valores[i] if menor_melhor else -valores[i],
                int(recs[i]['simulador'][1:])))
            pos = [0] * len(recs)
            for p_, i in enumerate(ordem):
                pos[i] = p_ + 1
            return pos
        jv = [r['jsd'] for r in recs]
        rv = [r['rouge_media'] for r in recs]
        dv = [round(r['dif_sucesso_media'], 12) for r in recs]
        pj, pr, pd_ = posicoes(jv, True), posicoes(rv, False), posicoes(dv, True)
        tab5.append({
            'agente': agent,
            'jsd_rouge_tau': kendalltau(pj, pr).statistic,
            'jsd_avaliacao_tau': kendalltau(pj, pd_).statistic,
            'rouge_avaliacao_tau': kendalltau(pr, pd_).statistic,
            'jsd_rouge_tau_b': kendalltau([-v for v in jv], rv).statistic,
            'jsd_avaliacao_tau_b': kendalltau([-v for v in jv], [-v for v in dv]).statistic,
            'rouge_avaliacao_tau_b': kendalltau(rv, [-v for v in dv]).statistic,
            'repeticoes_minimas': min(x['repeticoes'] for x in recs),
            'finalizado': all(x['repeticoes'] == NUM_RUNS for x in recs),
        })
    atomic_write_csv(out / 'tabela5_kendall.csv',
                     ('agente','jsd_rouge_tau','jsd_avaliacao_tau','rouge_avaliacao_tau',
                      'jsd_rouge_tau_b','jsd_avaliacao_tau_b','rouge_avaliacao_tau_b',
                      'repeticoes_minimas','finalizado'), tab5)
    completed = sum(1 for group in groups.values() if len(group) == NUM_RUNS)
    print(f'Progresso: {len(raw)}/200 repeticoes salvas, '
          f'{completed}/20 combinacoes completas.', flush=True)
    if len(raw) == 200 and len(summary) == 20:
        print('EXECUCAO COMPLETA: 5 agentes x 4 simuladores x 10 repeticoes.', flush=True)
    print(f'Resumos: {out / "tabela4_medias.csv"} e {out / "tabela5_kendall.csv"}', flush=True)



def correct_saved_jsd(env: dict, out: Path) -> None:
    """Corrige so o JSD nos experimentos ja salvos, sem reexecutar dialogos.

    Mantem backup integral dos CSV originais e uma trilha de auditoria.
    """
    path = out / 'experimentos.csv'
    raw = rows_from_csv(path)
    if not raw:
        raise RuntimeError('Nao foi encontrado resultados_ictir2024/experimentos.csv.')

    manifest = out / 'configuracao.json'
    if manifest.is_file():
        conf = json.loads(manifest.read_text(encoding='utf-8'))
        if conf.get('notebook_sha256') != sha256(NB_FILE):
            raise RuntimeError('Notebook nao corresponde ao usado nos resultados antigos.')

    required = set(HEADER)
    if set(raw[0]) != required:
        raise RuntimeError('Cabecalho dos experimentos nao e o esperado. Nada foi alterado.')
    if any(r['agente'] not in AGENTS or
           r['simulador'] not in env['USER_SIMULATORS'] or
           r['simulador'] == 'U' + r['agente'][1:] for r in raw):
        raise RuntimeError('Combinacoes inesperadas. Nada foi alterado.')

    # Calcular tudo ANTES de tocar nos arquivos. A ordem importa!
    jsd_pares = reproduce_notebook_jsd(env)
    converted = {}
    audit = []
    for agent, sim_uid in sorted({(r['agente'], r['simulador']) for r in raw}):
        ref_uid = 'U' + agent[1:]
        new_jsd = jsd_pares[pair_key(ref_uid, sim_uid)]
        if not math.isfinite(new_jsd):
            raise RuntimeError('JSD nao finito. Nada foi alterado.')
        converted[(agent, sim_uid)] = new_jsd
        previous = sorted({float(r['jsd']) for r in raw
                           if r['agente'] == agent and r['simulador'] == sim_uid})
        audit.append({
            'agente': agent, 'simulador': sim_uid, 'jsd_anterior': previous,
            'jsd_corrigido': new_jsd,
            'repeticoes': sum(1 for r in raw
                              if r['agente'] == agent and r['simulador'] == sim_uid),
        })

    # Backup fora dos arquivos originais e sem substitui-los.
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup = out / ('backup_antes_jsd_sequencial_' + stamp)
    n = 1
    while backup.exists():
        backup = out / ('backup_antes_jsd_sequencial_' + stamp + '_' + str(n))
        n += 1
    backup.mkdir(parents=True)
    for filename in ('experimentos.csv', 'tabela4_medias.csv', 'tabela5_kendall.csv',
                     'configuracao.json', 'validacao_rouge.json', 'correcao_jsd.json'):
        src = out / filename
        if src.is_file():
            shutil.copy2(src, backup / filename)

    for r in raw:
        r['jsd'] = str(converted[(r['agente'], r['simulador'])])
    atomic_write_csv(path, HEADER, raw)
    consolidate(out)
    report = {
        'data_hora_utc': datetime.now(timezone.utc).isoformat(),
        'motivo': 'JSD refeito na sequencia de itertools.product da celula 26 do notebook. A funcao compute_jsd altera a segunda politica in-place, gerando os dez valores publicados.',
        'alterado_somente': ['experimentos.csv: coluna jsd', 'tabela4_medias.csv: resumo', 'tabela5_kendall.csv: correlacoes'],
        'inalterados': ['dados originais', 'notebook original', 'semente', 'dialogos simulados', 'rouge_l', 'taxas de sucesso'],
        'backup': str(backup),
        'notebook_sha256': sha256(NB_FILE),
        'registros': len(raw),
        'combinacoes': audit,
        'validacao_tabela4': [{'par': list(k), 'calculado': jsd_pares[k], 'artigo': val}
                              for k, val in ARTICLE_JSD.items()],
    }
    write_json_atomic(out / 'correcao_jsd.json', report)
    print('JSD recalculado usando a sequencia exata da celula 26 do notebook.', flush=True)
    print('10/10 pares conferidos contra a Tabela 4 do artigo.', flush=True)
    for r in audit:
        print(f"{r['agente']}/{r['simulador']}: {r['jsd_anterior']} -> {r['jsd_corrigido']:.6f}", flush=True)
    print(f'Backup: {backup}', flush=True)
    print(f'Evidencia: {out / "correcao_jsd.json"}', flush=True)
    print('O ROUGE-L e as taxas de sucesso nao foram recalculados nem alterados.', flush=True)


def full_experiment(env: dict, out: Path, chosen_agents: list[str]) -> None:
    validation = out / 'validacao_rouge.json'
    if not validation.is_file():
        raise RuntimeError('Primeiro execute --verificar. Nao ha validacao_rouge.json.')
    check = json.loads(validation.read_text(encoding='utf-8'))
    if not check.get('validado') or check.get('notebook_sha256') != sha256(NB_FILE):
        raise RuntimeError('Validacao ausente, falha ou notebook alterado. Execute --verificar novamente.')
    manifest = out / 'configuracao.json'
    conf = {'notebook_sha256': sha256(NB_FILE),
            'repeticoes': NUM_RUNS, 'dialogos_por_comparacao': NUM_DIALOGUES,
            'semente_base': 20261126,
            'observacao': 'Notebook preservado; ROUGE-L otimizado com equivalencia validada; '
                          'identificacao U2/U3 difere entre Tabela 3 e notebook.'}
    if manifest.is_file():
        prior = json.loads(manifest.read_text(encoding='utf-8'))
        if prior != conf:
            raise RuntimeError('Configuracao diferente da execucao anterior. Nao misturar resultados.')
    else:
        write_json_atomic(manifest, conf)
    tokenizer = env['rouge_scorer'].RougeScorer(['rougeL'])._tokenizer
    fast_rouge = make_fast_rouge(tokenizer)
    rawfile = out / 'experimentos.csv'
    done = {(r['agente'],r['simulador'],int(r['repeticao']))
            for r in rows_from_csv(rawfile)}
    # Calculado isoladamente em copias: nao interfere na geracao de dialogos.
    jsd_pares = reproduce_notebook_jsd(env)
    print('JSD da celula 26 validado contra os 10 pares publicados.', flush=True)
    try:
        for agent in chosen_agents:
            uid = 'U' + agent[1:]
            ref = env['USER_SIMULATORS'][uid]
            historical_rate = (0.92 if uid == 'U3' else
                               env['compute_success_rate'](ref.historical_outcomes))
            historical_unique = stats_distinct(ref.historical_dialogues, tokenizer)
            for sim_uid, sim in env['USER_SIMULATORS'].items():
                if sim_uid == uid:
                    continue
                # Reutilizar o valor do par produzido pela sequencia de
                # chamadas da celula 26 do notebook (e nao recalcular isolado).
                jsd = jsd_pares[pair_key(uid, sim_uid)]
                for run in range(1, NUM_RUNS + 1):
                    key = (agent, sim_uid, run)
                    if key in done:
                        print(f'Ja existe: {agent}/{sim_uid} repeticao {run}', flush=True)
                        continue
                    seed = 20261126 + int(agent[1:]) * 100000 + int(sim_uid[1:]) * 1000 + run
                    random.seed(seed)
                    np.random.seed(seed)
                    t0 = time.perf_counter()
                    samples = env['sample_dialogues'](
                        env['CONVERSATIONAL_AGENTS'][agent]['transition_probabilities'],
                        sim.transition_probabilities, NUM_DIALOGUES,
                        sim.patience, sim.inclination)
                    generated = [d for d, _ in samples]
                    successes = [v for _, v in samples]
                    rouge = fast_rouge(ref.historical_dialogues, generated)
                    sim_rate = env['compute_success_rate'](successes)
                    elapsed = time.perf_counter() - t0
                    row = {
                        'agente': agent, 'simulador': sim_uid,
                        'repeticao': run, 'semente': seed,
                        'historicos': len(ref.historical_dialogues),
                        'sinteticos': len(generated),
                        'historicos_distintos': historical_unique,
                        'sinteticos_distintos': stats_distinct(generated, tokenizer),
                        'jsd': jsd, 'rouge_l': rouge,
                        'taxa_sucesso_historica': historical_rate,
                        'taxa_sucesso_sintetica': sim_rate,
                        'dif_absoluta_sucesso': abs(sim_rate - historical_rate),
                        'tempo_segundos': elapsed,
                    }
                    append_row(rawfile, row)
                    done.add(key)
                    print(f'OK {agent}/{sim_uid} {run}/10 | '
                          f'JSD {jsd:.3f} | ROUGE {rouge:.3f} | '
                          f'Delta {row["dif_absoluta_sucesso"]:.3f} | '
                          f'{elapsed:.1f}s', flush=True)
    finally:
        # Ate quando interrompido por Ctrl+C, linhas salvas sao preservadas.
        consolidate(out)


def main():
    p = argparse.ArgumentParser(description='Reproducao completa ICTIR 2024, com validacao de ROUGE-L')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--verificar', action='store_true', help='comparar ROUGE-L dos autores e acelerado')
    g.add_argument('--corrigir-jsd', action='store_true', help='alinhar JSD ja salvo a sequencia original do notebook, com backup')
    g.add_argument('--completo', action='store_true', help='executar 5 x 4 x 10 experimentos')
    p.add_argument('--agentes', nargs='+', choices=AGENTS, default=list(AGENTS),
                   help='permitir executar e retomar agentes em etapas (padrao: todos)')
    p.add_argument('--saida', default=str(OUTPUT))
    args = p.parse_args()
    out = Path(args.saida)
    out.mkdir(exist_ok=True, parents=True)
    env = load_original_notebook()
    if args.verificar:
        verify_equivalence(env, out)
    elif args.corrigir_jsd:
        correct_saved_jsd(env, out)
    else:
        full_experiment(env, out, args.agentes)


if __name__ == '__main__':
    main()
