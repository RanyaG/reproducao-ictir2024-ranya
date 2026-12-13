# Reprodução Experimental — ICTIR 2024

**Simulação de usuários em sistemas de busca conversacional**  
Reprodução da parte empírica de *Towards a Formal Characterization of User Simulation Objectives in Conversational Information Access*, de Nolwenn Bernard e Krisztian Balog (ICTIR 2024).

> **Objetivo:** reproduzir e comparar os resultados das Tabelas 4 e 5 do artigo, documentando as decisões técnicas e as diferenças encontradas.

## Identificação acadêmica

| Informação | Dados |
|---|---|
| **Discente** | Ranya Duran Greco |
| **Matrícula** | 0126015844-44M |
| **Disciplina** | Recuperação de Informação e Busca na Web |
| **Docente** | Prof. Dr. Cláudio Campelo |
| **Programa** | Programa de Pós-Graduação em Ciência da Computação — UFCG |
| **Período** | Dezembro de 2026 |

## Artigo e implementação original

- **Artigo:** [Bernard e Balog (2024) — DOI 10.1145/3664190.3672529](https://doi.org/10.1145/3664190.3672529)
- **Código e dados dos autores:** [iai-group/ictir2024-usersim-objectives](https://github.com/iai-group/ictir2024-usersim-objectives)
- **Notebook de referência:** `ictir_2024_experimentation.ipynb`

Este repositório reúne **scripts auxiliares e resultados da reprodução**. O notebook e os dados originais devem ser obtidos no repositório dos autores.

## Escopo da reprodução

| Item | Quantidade |
|---|---:|
| Agentes de referência | 5 (A1–A5) |
| Simuladores alternativos por agente | 4 |
| Combinações agente–simulador | 20 |
| Repetições por combinação | 10 |
| Diálogos sintéticos por repetição | 500 |
| **Total de rodadas** | **200** |
| **Total de diálogos gerados** | **100.000** |

As métricas comparadas foram **JSD** (divergência de Jensen–Shannon), **ROUGE-L** e **diferença absoluta da taxa de sucesso**. As ordenações dos simuladores foram comparadas com a correlação de **Kendall**.

## Arquivos deste repositório

| Caminho | Conteúdo |
|---|---|
| `reproducao_ictir2024_jsd_sequencial.py` | Controlador das repetições, métricas, consolidação e validações. |
| `verificar_execucao_original_ictir2024.py` | Controle do ROUGE-L com a função original dos autores. |
| `requirements.txt` | Dependências e versões registradas no ambiente utilizado. |
| `resultados_ictir2024/experimentos.csv` | Resultados individuais das 200 rodadas, incluindo sementes. |
| `resultados_ictir2024/tabela4_medias.csv` | Médias das métricas por combinação. |
| `resultados_ictir2024/tabela5_kendall.csv` | Correlações entre os ranqueamentos: colunas `*_tau` com desempate por identificador (valores do relatório) e `*_tau_b` sem desempate, apenas para comparação. |
| `resultados_ictir2024/configuracao.json` | Configuração da execução. |
| `resultados_ictir2024/validacao_rouge.json` | Registro dos testes da otimização do ROUGE-L. |
| `resultados_ictir2024/controle_codigo_original_A4_U5.json` | Controle com 38 diálogos históricos × 500 sintéticos (19.000 pares). |
| `resultados_ictir2024/diagnostico_jsd.json` | Diagnóstico das diferenças iniciais de JSD. |
| `resultados_ictir2024/correcao_jsd.json` | Registro da reconstrução sequencial da JSD. |

## Como executar — Windows PowerShell

**Pré-requisitos:** Git e Python 3.12. Os comandos abaixo partem de uma pasta de trabalho e mantêm os dois repositórios lado a lado.

### 1. Obter os dois repositórios

```powershell
git clone https://github.com/iai-group/ictir2024-usersim-objectives.git
git clone https://github.com/RanyaG/reproducao-ictir2024-ranya.git
cd ictir2024-usersim-objectives
```

### 2. Copiar os scripts e configurar o ambiente

```powershell
Copy-Item ..\reproducao-ictir2024-ranya\*.py .
Copy-Item ..\reproducao-ictir2024-ranya\requirements.txt .
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Antes de executar, confirme a presença de `ictir_2024_experimentation.ipynb` e dos cinco arquivos CSV em `data/annotated_datasets/`.

### 3. Validar o cálculo de ROUGE-L

```powershell
.\.venv\Scripts\python.exe .\reproducao_ictir2024_jsd_sequencial.py --verificar --saida resultados_nova_execucao
```

### 4. Executar as 200 rodadas

```powershell
.\.venv\Scripts\python.exe .\reproducao_ictir2024_jsd_sequencial.py --completo --saida resultados_nova_execucao
```

### 5. Conferir a execução da função original

```powershell
.\.venv\Scripts\python.exe .\verificar_execucao_original_ictir2024.py
```

**Atenção:** a execução completa pode ser demorada, especialmente com o DSTC1. A opção `--saida resultados_nova_execucao` mantém os resultados desta nova tentativa separados dos arquivos publicados aqui. A opção `--corrigir-jsd` foi utilizada para corrigir dados de uma etapa anterior e **não é necessária** em uma execução nova com `--completo`.

## Decisões técnicas e limitações

- **Sementes:** foram utilizadas sementes fixas, registradas em `experimentos.csv`; as sementes das execuções publicadas não foram especificadas pelos autores.
- **JSD:** foi reconstruída a sequência de chamadas do notebook, pois a função original modifica uma das políticas recebidas durante o cálculo.
- **ROUGE-L:** cálculos redundantes foram eliminados para melhorar o desempenho. A equivalência numérica foi confirmada em entradas de controle, incluindo uma comparação completa de **19.000 pares**, mas não foi demonstrada universalmente.
- **Kendall:** as correlações foram calculadas a partir de ordenações completas dos simuladores, com desempate estável por identificador crescente. Com o tau-b, que não desempata, os agentes A1–A3 não reproduziriam os valores publicados; por isso os dois cálculos estão registrados.
- **Perfis U2/U3:** a Tabela 3 do artigo e o notebook apresentam uma divergência de identificação; foram mantidos os parâmetros do código disponibilizado pelos autores.

## Síntese dos resultados

- Os **20 valores de JSD** coincidiram com os publicados, após arredondamento a três casas decimais.
- As médias de **ROUGE-L** e da **diferença na taxa de sucesso** ficaram próximas das publicadas.
- **13 das 15 correlações de Kendall** coincidiram; as duas divergências restantes ocorreram no agente **A4**.

As diferenças observadas e as limitações do procedimento são discutidas no relatório de reprodução.

---

**Créditos:** artigo, notebook e conjuntos de dados originais de Nolwenn Bernard e Krisztian Balog. Este repositório documenta exclusivamente o trabalho de reprodução experimental e seus artefatos auxiliares.
