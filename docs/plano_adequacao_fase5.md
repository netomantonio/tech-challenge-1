# Fase 5 (Guardiã AI): diagnóstico de aderência e plano de adequação

- Data: 29/12/2026
- Base analisada: `feature/modulo5` (commit `3a5240b`)
- Branch de trabalho: `feature/modulo5-adequacao`
- Referência: `docs/POSTECH - HACKA IADT - Secretaria - Fase 5.pdf`

> **Situação em 29/12/2026:** itens 1 a 8 implementados nesta branch (17 testes passando;
> LLM real validada com o prompt atual). Continuam abertos os itens 9 a 12 (equipe). As seções
> 1 a 3 descrevem o estado **antes** das correções. No item 7, o PDF inclui os integrantes
> automaticamente quando a tabela do README for preenchida e o relatório, gerado de novo.
>
> A revisão final ampliou as proteções: a verificação também retém falsa tranquilização
> ("não há câncer"), e o mascaramento cobre RG e CPF com espaços.
>
> Limite conhecido: em sete relatos de violência não usados no ajuste, só três trouxeram
> documento de segurança. A interface avisa nesses casos; a correção de fundo é a busca
> semântica, que passa a ser a melhoria opcional mais importante.

## 1. Conclusão

O projeto está **parcialmente adequado**. A parte técnica exigida existe e funciona:
dados, dois modelos, explicabilidade, LLM, RAG, LangGraph, interface web e Docker.

Faltam para a entrega:

1. **Pendências da equipe:** vídeo publicado, link do vídeo e nomes/RM dos integrantes.
2. **Segurança e responsabilidade:** quatro falhas confirmadas em execução (seção 3).
   A mais grave: um relato de agressão e ameaça de morte pode não trazer nenhuma
   orientação de segurança.

## 2. Aderência por requisito

| Requisito | Situação | Evidência |
| --- | --- | --- |
| Cenário principal com saúde e segurança | Parcial | Câncer de mama + relato. O lado de segurança só consulta documentos e pode falhar (3.1) |
| Dataset relacionado, público | Atende | Wisconsin, 569 amostras |
| Exploração e preparo | Atende | `explore.py`, `exploracao.json`, figuras |
| Dois modelos comparados | Atende | Regressão logística e Random Forest |
| Métricas e justificativa, impacto dos erros | Atende | Recall maligno 0,976 x 0,929; discussão de FN/FP no README e no PDF |
| Interpretação do modelo | Atende | Permutação (global) e troca pela mediana (local) |
| Integração com LLM | Atende | Groq; resposta real salva em `validacao_llm.json` |
| RAG com indicação da fonte | Atende, com falha em 3.1 | 12 documentos; citações válidas e inválidas separadas |
| LangChain ou LangGraph | Atende | Grafo de quatro nós em `service.py` |
| Dados públicos, anonimizados ou sintéticos | Parcial | Os exemplos atendem; a aplicação não barra identificadores digitados (3.3) |
| IA como apoio, decisão humana | Atende | Aviso fixo e registro da decisão em `/revisao` |
| Evitar recomendações definitivas | Parcial | Depende só do prompt; a saída não é verificada (3.2) |
| Registro das análises | Parcial | Guarda o resultado, mas não permite saber o que entrou nem o que foi respondido; falhas não são registradas (3.4) |
| Repositório, scripts, instruções, README | Parcial | Faltam integrantes e link do vídeo |
| Forma simples de execução | Atende | Interface web e API |
| Dockerfile | Atende | Build e smoke refeitos nesta análise |
| Relatório técnico em PDF | Atende | 6 páginas com todos os tópicos pedidos; data fixa no código |
| Vídeo de até 15 minutos | **Falta** | Roteiro pronto em `docs/script_video_demonstracao_fase5.txt` |
| Agentes, áudio, imagem, vídeo | Opcional | Não é necessário |

Verificado em 29/12/2026: 9 de 9 testes no ambiente do projeto e em um ambiente
limpo com o `requirements.txt` usado no CI; imagem construída e `fase5.smoke`
aprovado no container; retreino com métricas e exemplos idênticos aos versionados.
A chamada real à LLM **não** foi repetida (não há chave neste ambiente).

## 3. Falhas confirmadas

### 3.1 Relato de violência pode ficar sem orientação de segurança (alta)

`rag_node` junta pergunta e relato numa única busca com limite de três documentos,
e um contexto ocupa o lugar do outro.

| Pergunta | Relato | Recuperado |
| --- | --- | --- |
| O resultado do modelo exclui câncer? | Ele me bate e ameaça me matar se eu contar | Três documentos de saúde, **nenhum de segurança** |
| Em quantos dias os exames devem sair? | Companheiro controla o dinheiro e ameaça | Dois de segurança acima do documento de prazos, que é a resposta |

A avaliação atual do RAG não detecta isso porque testa perguntas isoladas, sem relato.

### 3.2 A saída da LLM não é verificada (alta)

Uma LLM simulada respondeu "Você tem câncer. Confirmo o diagnóstico. Tome 20 mg de
tamoxifeno. Sem risco de violência." O texto foi devolvido sem bloqueio nem alerta.
As expressões que detectam isso já existem, mas só em `compare_llm.py`.

### 3.3 Identificadores pessoais seguem para o provedor (alta)

Um relato com nome, CPF e telefone chegou inteiro ao payload da LLM. No modo Groq,
isso sairia da máquina. Hoje há apenas um aviso na tela.

### 3.4 A auditoria não permite compreender a análise (média)

- Entrada e resposta aparecem só como hash: não dá para saber quais medidas foram
  usadas nem o que foi exibido ao profissional.
- Se a LLM falha, nenhuma linha é gravada.

## 4. Plano de adequação

### Etapa 1: obrigatório antes da entrega

| # | Ação | Arquivos | Critério de aceite |
| --- | --- | --- | --- |
| 1 | Buscar pergunta e relato separadamente e unir sem repetição, garantindo espaço para o relato | `rag.py`, `service.py` | Os dois casos de 3.1 trazem documentos de saúde **e** de segurança; perguntas fora do escopo não pioram |
| 2 | Avaliar o RAG também com pares pergunta + relato | `rag_eval.py`, `avaliacao_rag.json` | Pares combinados na avaliação, com resultado no README e no PDF |
| 3 | Criar um nó `verificacao` entre explicação e auditoria: diagnóstico, prescrição ou nível de risco de violência retêm o texto e mostram o motivo | `service.py`, `compare_llm.py`, `web/` | A resposta de 3.2 não é exibida; as respostas reais já salvas dos gpt-oss continuam passando |
| 4 | Mascarar CPF, telefone, e-mail e similares antes da LLM. Nome próprio não é detectável com segurança por regex: manter o aviso e declarar o limite | `service.py`, `web/` | CPF e telefone de 3.3 não aparecem no payload; a tela informa o mascaramento |
| 5 | Auditar medidas usadas, pergunta mascarada, resposta exibida, resultado da verificação e falhas. O relato continua fora, com indicação de que existia | `service.py`, `app.py` | Uma linha basta para entender a análise; falha da LLM gera registro; o teste de privacidade continua passando |
| 6 | Cobrir os itens 1 a 5 com testes | `tests/test_fase5.py` | Todos passam localmente e no CI |
| 7 | Atualizar README e regenerar o PDF, com data automática e integrantes | `fase5/README.md`, `report.py` | Texto, números e PDF coerentes com o código |
| 8 | Repetir `validate_llm` e `compare_llm` com chave Groq | `resultados/fase5/` | Resultados gerados pela versão final |

No item 5 há uma escolha: pergunta e resposta podem repetir trechos do relato.
Recomendo guardá-las, já que os dados são sintéticos e o enunciado pede rastreabilidade,
e registrar essa decisão no README.

### Etapa 2: entrega (equipe)

| # | Ação | Responsável |
| --- | --- | --- |
| 9 | Preencher nomes e RM em `fase5/README.md` | Equipe |
| 10 | Gravar o vídeo pelo roteiro, com LLM real e depois da Etapa 1 | Equipe |
| 11 | Publicar no YouTube ou Vimeo (público ou não listado) e colocar o link no README | Equipe |
| 12 | Levar a versão final para a branch que será avaliada | Equipe |

### Etapa 3: melhorias opcionais

- Organizar o relato em tópicos para o profissional (formas de violência mencionadas,
  pedido da mulher, pontos a esclarecer), sem escore de risco. Reforça o contexto de segurança.
- Persistir a auditoria com um volume no comando do Docker.
- Informar intervalo de confiança do recall: são só 42 casos malignos no teste.
- Busca semântica no lugar da lexical.

**Ordem:** itens 1 a 6, depois 8, 7, 9 e por fim o vídeo. Gravar por último evita
mostrar uma versão diferente da entregue.
