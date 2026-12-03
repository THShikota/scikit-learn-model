# Laboratório de regressão linear com dados sintéticos

Experimento educacional em Python e scikit-learn. Compara a média do treino, uma regressão com atributos brutos e uma regressão que usa apenas IMC. O alvo é um índice numérico artificial, sem interpretação médica ou uso diagnóstico.

A ideia de comparar regressões com atributos brutos e IMC vem do exercício **Meu primeiro modelo com Scikit-Learn**, do curso Desenvolvimento de IA da Rocketseat. A implementação atual usa um gerador próprio e um esquema novo. O material do curso pertence ao histórico do projeto. [Curso Desenvolvimento de IA](https://github.com/rocketseat-education/Desenvolvimento-de-IA)

## Geração

Cada cenário tem 1.000 registros independentes gerados pelo NumPy, com algoritmo PCG64, versão do gerador `1.0.0` e semente base 42. `SeedSequence([42, índice_do_cenário]).spawn(2)` deriva um fluxo para os atributos e outro para o alvo. Os índices são 0 para `sem-sinal` e 1 para `com-sinal`. Os atributos são sorteados por coluna, nesta ordem:

| Atributo | Geração |
| --- | --- |
| `idade` | Uniforme discreta de 18 a 82 anos, inclusive |
| `peso` | Uniforme discreta de 4.400 a 13.200 centésimos de kg, inclusive |
| `altura` | Uniforme discreta de 14.000 a 20.500 centésimos de cm, inclusive |
| `genero` | Escolha uniforme entre os rótulos sintéticos `F` e `M` |

As distribuições discretas dão uma faixa ampla e resolução decimal para examinar efeitos e extrapolação. As unidades são convenções do exercício. Os rótulos são categorias sintéticas. `id_registro` segue a ordem de geração, de 1 a 1.000, e é excluído dos atributos de modelagem.

- **Sem sinal** (`datasets/sem_sinal.csv`). `alvo_sintetico = Normal(30, 14²)`, independente dos atributos. A dispersão permite observar diferenças amostrais entre modelos quando o gerador não define sinal preditivo.
- **Com sinal** (`datasets/com_sinal.csv`). `alvo_sintetico = 30 + 0.45*(idade−50) + 0.28*(peso−88) − 0.12*(altura−172) + 1.7*(IMC−28) + 4*I(genero="M") + ε`, com `ε ~ Normal(0, 8²)` independente e `IMC = peso / ((altura / 100)²)`. Os centros simplificam a leitura do intercepto. Os coeficientes criam efeitos de escalas variadas, um efeito categórico e um termo não linear nos atributos brutos. Os valores são arbitrários e definidos pelo gerador.

O CSV usa UTF-8, vírgula, LF, dois decimais para peso e altura e dez para o alvo. Esquema v1, na ordem de escrita: `id_registro,genero,idade,peso,altura,alvo_sintetico`. O leitor aceita UTF-8 com BOM, confere nomes, tipos, finitude, positividade de IDs e atributos numéricos e unicidade de IDs. Combinações explicativas repetidas interrompem o processamento até que se defina uma política de grupos.

## Instalação e execução

Ambiente verificado: **Windows 10 x64, CPython 3.13.6**, NumPy 2.3.3, pandas 3.1.2, scikit-learn 1.9.1 e SciPy 1.18.1. Para reproduzir o ambiente completo em PowerShell, execute na raiz:

```powershell
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install pip==26.3
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip check
```

No ambiente ativado, os mesmos comandos locais também estão disponíveis como `regression-lab`. O `pyproject.toml` reúne o núcleo e os extras `notebook` e `test`. A resolução de referência está em `constraints/windows-py313.txt`.

A CI usa Ubuntu 24.04 x64 com CPython 3.11, 3.12 e 3.13. Para reproduzir a instalação de um job em Linux, crie e ative um venv da versão desejada, instale `pip==26.3` e `setuptools==84.2.1` e execute `python -m pip install --only-binary=:all: -c constraints/linux.txt -e ".[notebook,test]"`. A suíte inclui a execução de uma cópia temporária do notebook com kernel limpo. Os resultados e as versões efetivas ficam nos logs de cada execução. [Validação Python no GitHub Actions](https://github.com/THShikota/scikit-learn-model/actions/workflows/tests.yml)

```powershell
& .\.venv\Scripts\python.exe -m regression_lab.cli generate
& .\.venv\Scripts\python.exe -m regression_lab.cli validate
& .\.venv\Scripts\python.exe -m regression_lab.cli train
& .\.venv\Scripts\python.exe -m regression_lab.cli evaluate
& .\.venv\Scripts\python.exe -m pytest -q
```

`train` ajusta e avalia os três modelos em cada cenário e exporta `artifacts/models.json`. `evaluate` lê as métricas exportadas por cenário, modelo e partição. Para regenerar o fixture de paridade depois do treino, execute `python tests/generate_vectors.py` no ambiente ativado. O notebook `notebooks/regressao_sintetica.ipynb` usa o pacote instalado e pode ser aberto em um editor com suporte a Jupyter, com o kernel desse ambiente.

## Resultados de referência

Cada cenário conserva 750 registros para desenvolvimento e 250 para teste, com divisão embaralhada e semente 51. Os três modelos compartilham as mesmas partições e os mesmos cinco folds embaralhados, também com semente 51. Cada fold tem 600 registros de ajuste e 150 de validação. A exploração do notebook usa o treino. O codificador é ajustado dentro do pipeline, com `F` como referência quando ambas as categorias estão presentes.

| Cenário | Modelo | R² treino | R² CV média ± DP | R² teste | MAE teste | RMSE teste |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sem sinal | Média do treino | 0,0000 | −0,0042 ± 0,0035 | −0,000006 | 11,3103 | 13,9059 |
| Sem sinal | Multivariado | 0,0034 | −0,0111 ± 0,0124 | −0,0096 | 11,3535 | 13,9727 |
| Sem sinal | IMC | 0,0013 | −0,0070 ± 0,0054 | 0,0018 | 11,2950 | 13,8937 |
| Com sinal | Média do treino | 0,0000 | −0,0025 ± 0,0036 | −0,0072 | 24,3861 | 30,0078 |
| Com sinal | Multivariado | 0,9023 | 0,9015 ± 0,0109 | 0,9226 | 6,6145 | 8,3160 |
| Com sinal | IMC | 0,8139 | 0,8129 ± 0,0149 | 0,8438 | 9,3503 | 11,8180 |

R² compara o erro quadrático com a variabilidade do alvo da partição avaliada. Pode ser negativo e não representa percentual de acurácia. MAE é a média dos erros absolutos e RMSE é a raiz da média dos erros quadráticos, ambos na escala do alvo. O JSON também contém MAE e RMSE de treino e validação cruzada, as métricas de cada fold e os resumos agregados dos resíduos de teste.

Sem sinal, a média do treino teve o menor erro médio nos folds, e o IMC ficou ligeiramente à frente no teste. No cenário com sinal, ambas as regressões reduziram o erro, com menor erro para o multivariado nesta divisão. O IMC deixa de fora efeitos adicionais e o multivariado usa atributos brutos, que não representam exatamente o termo não linear do gerador. Os resultados descrevem o experimento com essas sementes e distribuições.

## Artefato e inferência local

O contrato `scikit-learn-model-5.2.3.B` (`schemaVersion: 1`) recebe cenário, modelo e um objeto de atributos. `linear-multivariada` exige `idade`, `peso`, `altura` e `genero`. `linear-imc` exige `peso` e `altura`. Idade deve ser inteira, peso e altura aceitam decimais, e gênero aceita apenas `F` ou `M`. Os limites inclusivos vêm da partição de treino. Uma combinação dentro dos limites marginais pode estar pouco representada. O modelo IMC também confere o domínio do atributo derivado.

```powershell
& .\.venv\Scripts\python.exe -c "from pathlib import Path; import json; Path('entrada.json').write_text(json.dumps(dict(idade=42, peso=79.25, altura=173.75, genero='F')), encoding='utf-8')"
& .\.venv\Scripts\python.exe -m regression_lab.cli predict --scenario com-sinal --model linear-multivariada --inputs entrada.json
```

A resposta de sucesso contém `ok`, `scenarioId`, `modelId` e `prediction`. Em caso de erro, a resposta contém `ok: false` e `error` com `code` e `field` (ou `null`). A inferência usa apenas a biblioteca padrão e os parâmetros aprendidos. O JSON inclui versões, hashes, domínios, ordem dos atributos, categorias, coeficientes e métricas agregadas. A predição é calculada em binary64, com arredondamento reservado à apresentação. O baseline permanece disponível para comparação no artefato.

Na CLI, JSON malformado, chaves duplicadas e os literais `NaN` e `Infinity` resultam em `INVALID_INPUT`. Um número JSON válido como `1e400` transborda em binary64 e resulta em `NON_FINITE` para um atributo numérico, se as verificações de precedência anteriores passarem. Ambos encerram com código 1. O artefato rejeita valores não finitos e a exportação usa JSON estrito.

## Rastreabilidade e reprodução

O identificador `code.state = "reference-snapshot-v1"` identifica o formato do snapshot aprovado. A revisão-base, os hashes dos módulos normalizados em LF e os hashes dos CSVs ficam no artefato. O commit Git que contém o artefato e o SHA-256 do arquivo completam a rastreabilidade. O fixture aponta para esse SHA-256 do arquivo.

- A reprodução byte a byte dos CSVs e JSONs usa o ambiente de referência acima. Use `train --artifact <caminho-temporário>` para comparar novos ajustes sem sobrescrever o snapshot.
- A paridade com o artefato fixo usa `abs(obtido - esperado) <= max(1e-10, 1e-12 * abs(esperado))`. As fronteiras inclusivas dos domínios são comparadas diretamente, com cálculo de IMC por divisão por 100, multiplicação da altura convertida por ela mesma e divisão do peso pelo produto.
- Para novos treinamentos, a suíte compara coeficientes, interceptos, métricas e resíduos agregados com tolerâncias absoluta e relativa de `1e-9`. Essa margem é pequena frente à escala do experimento e admite diferenças de arredondamento de bibliotecas numéricas. Ordem de atributos, partições, categoria de referência e domínios são conferidos diretamente.
- No fixture, `specialNumber` indica a materialização de NaN, ±Infinity, `1e400` ou de um inteiro Python que transborda em binary64. `artifactMutation` define alterações de teste no artefato, como versão, dimensão, ordem, metadados, coeficiente não finito ou coeficiente finito que gera overflow. `inputKeyOrder` explicita a ordem permutada quando necessário. Esses marcadores são instruções dos testes.

## Estrutura

| Caminho | Conteúdo |
| --- | --- |
| `datasets/` | CSVs sintéticos de referência |
| `src/regression_lab/` | Geração, validação, pipelines, treino, contrato e exportação |
| `artifacts/models.json` | Parâmetros, metadados e resultados agregados |
| `notebooks/regressao_sintetica.ipynb` | Exploração do treino e comparação dos modelos |
| `tests/` | Testes pytest e vetores compartilháveis de inferência |

O projeto ainda não tem uma licença escolhida para o código ou para os dados sintéticos. A permissão de redistribuição do material do curso permanece pendente. A retirada dos arquivos históricos da árvore atual preserva os commits anteriores.
