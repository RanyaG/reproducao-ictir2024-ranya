Reprodução experimental — Bernard e Balog (ICTIR 2024)
Reprodução da parte empírica do artigo “Towards a Formal Characterization of User Simulation Objectives in Conversational Information Access”, de Nolwenn Bernard e Krisztian Balog (ICTIR 2024).

Artigo: https://doi.org/10.1145/3664190.3672529
Notebook e dados dos autores: https://github.com/iai-group/ictir2024-usersim-objectives
Disciplina: Recuperação de Informação e Busca na Web
Docente: Prof. Dr. Cláudio Campelo
Discente: Ranya Duran Greco
Matrícula: 0126015844-44M
Programa: Programa de Pós-Graduação em Ciência da Computação — UFCG
Escopo
Foram avaliados cinco agentes de referência (A1–A5), cada um em comparação com os outros quatro simuladores de usuário, em dez repetições por combinação e com 500 diálogos sintéticos por repetição: 20 combinações, 200 rodadas e 100.000 diálogos gerados. Os resultados permitem comparar divergência de Jensen–Shannon (JSD), ROUGE-L e diferença absoluta da taxa de sucesso, além das correlações de Kendall.

Estrutura
reproducao_ictir2024_jsd_sequencial.py — controlador das repetições, métricas, consolidação e verificações.
verificar_execucao_original_ictir2024.py — teste específico de equivalência de ROUGE-L com a função original, usando 38 diálogos históricos × 500 sintéticos (19.000 pares).
requirements.txt — versões das bibliotecas do ambiente utilizado (Python 3.12).
resultados_ictir2024/experimentos.csv — observações individuais das rodadas.
resultados_ictir2024/tabela4_medias.csv — consolidação das métricas.
resultados_ictir2024/tabela5_kendall.csv — correlações entre os ranqueamentos.
resultados_ictir2024/configuracao.json — configuração experimental.
resultados_ictir2024/validacao_rouge.json e controle_codigo_original_A4_U5.json — evidências das comparações de ROUGE-L.
resultados_ictir2024/diagnostico_jsd.json e correcao_jsd.json — diagnóstico e registro da reconstrução do JSD.
Como executar (Windows PowerShell)
Pré-requisitos: Python 3.12 e Git. Baixe/clonе o repositório dos autores e mantenha este repositório de reprodução em uma pasta irmã da pasta ictir2024-usersim-objectives.

git clone https://github.com/iai-group/ictir2024-usersim-objectives.git
cd ictir2024-usersim-objectives
Copy-Item ..\reproducao-ictir2024-ranya\*.py .
Copy-Item ..\reproducao-ictir2024-ranya\requirements.txt .
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Confirme a presença do notebook ictir_2024_experimentation.ipynb e dos cinco CSVs originais em data/annotated_datasets/. Os arquivos dos autores não foram incluídos nesta reprodução: devem ser obtidos no repositório original.

# Verifica a implementação otimizada de ROUGE-L.
.\.venv\Scripts\python.exe .\reproducao_ictir2024_jsd_sequencial.py --verificar --saida resultados_nova_execucao

# Executa todas as 200 rodadas em uma pasta NOVA, sem modificar os resultados publicados aqui.
.\.venv\Scripts\python.exe .\reproducao_ictir2024_jsd_sequencial.py --completo --saida resultados_nova_execucao

# Controle adicional que executa diretamente a função original de ROUGE-L.
.\.venv\Scripts\python.exe .\verificar_execucao_original_ictir2024.py
Atenção: a execução completa pode demandar recursos e tempo consideráveis, principalmente na comparação com o conjunto DSTC1. O argumento --saida permite usar uma pasta nova. A opção --corrigir-jsd existe para corrigir resultados de uma etapa anterior do desenvolvimento; não é necessária em uma execução nova com --completo.

Decisões e limites da reprodução
Sementes: foram utilizadas sementes fixas, registradas em experimentos.csv; as sementes dos resultados publicados não foram especificadas pelos autores.
JSD: a função original modifica uma das políticas que recebe; foi reconstruída a sequência de chamadas do notebook para recuperar os valores publicados, em vez de calcular pares isoladamente.
ROUGE-L: uma rotina que elimina cálculos repetidos acelerou o processamento. A equivalência numérica foi verificada em entradas de controle, inclusive em uma comparação completa com 19.000 pares; isso não constitui prova de equivalência universal.
Kendall: foram utilizados ranqueamentos completos e um critério explícito de desempate por identificador crescente, pois a publicação não especifica todos os detalhes desse desempate.
Perfis U2 e U3: há divergência entre a caracterização desses perfis na Tabela 3 do artigo e os parâmetros do notebook; foram preservados os parâmetros do código original.
Comparação geral com o artigo
Os 20 valores de JSD coincidiram com os publicados após arredondamento a três casas decimais. As médias das demais métricas ficaram próximas das publicadas. 13 de 15 correlações de Kendall coincidiram; as duas divergências restantes ocorreram no agente A4. Esses resultados e suas limitações são discutidos no relatório de reprodução.

Proveniência
Este repositório contém scripts auxiliares e resultados da reprodução, não uma cópia integral do projeto dos autores. O notebook, os dados e a implementação científica original pertencem aos respectivos autores e estão disponíveis no repositório vinculado acima.




