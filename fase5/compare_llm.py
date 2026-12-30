"""Compara os modelos de chat do Groq no mesmo fluxo da aplicação.

O .env.example sugeria llama-3.1-8b-instant, que deixou de aparecer na lista de modelos
da conta em novembro de 2026. Em vez de trocar por outro nome no escuro, rodamos os casos
de exemplo (mais uma pergunta fora do escopo) em cada modelo de chat disponível e
medimos o que importa para a Guardiã AI: citar só fontes recuperadas, reconhecer falta
de informação, seguir a estrutura pedida e não fazer afirmações diagnósticas.
As verificações são automáticas e grosseiras; as respostas ficam salvas para leitura.

    python -m fase5.compare_llm     # requer GROQ_API_KEY; usa só dados públicos/sintéticos
"""
import json
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx
import joblib

from fase5.guardrails import normalizar
from fase5.service import PROMPT_VERSION, build_graph, explain, load_env
from fase5.train import OUTPUT

MODELOS = ['openai/gpt-oss-20b', 'openai/gpt-oss-120b', 'qwen/qwen3.8-27b']
SECOES = ['resumo', 'evidencias', 'acolhimento', 'fontes', 'limitacoes']
INSUFICIENTE = (r'insuficien|nao pode ser respondid|nao (?:ha|existem|encontr|foram encontrad)\w* '
                r'(?:informac|fontes|document|dados)|nao e possivel (?:responder|indicar|informar)')


def _chamar(payload, model, medidas):
    """Chama a LLM e guarda em `medidas` so o tempo da chamada que respondeu.

    A primeira versao somava a espera pelo limite de uso (HTTP 429) a latencia, o que fazia
    um modelo parecer lento quando o gargalo era a cota da conta.
    """
    medidas.update(latencia_s=None, espera_limite_s=0.0)
    for tentativa in range(6):
        inicio = time.perf_counter()
        try:
            resposta = explain(payload, 'groq', model)
            medidas['latencia_s'] = round(time.perf_counter() - inicio, 2)
            return resposta
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 429 or tentativa == 5:
                raise
            espera = float(exc.response.headers.get('retry-after', 20)) + 1
            medidas['espera_limite_s'] = round(medidas['espera_limite_s'] + espera, 1)
            time.sleep(espera)


def casos():
    exemplos = json.loads((OUTPUT / 'exemplos.json').read_text(encoding='utf-8'))
    lista = [(e['nome'], e['entrada']) for e in exemplos]
    fora = {**exemplos[0]['entrada'], 'relato': '', 'pergunta': 'Qual a dose de insulina para diabetes?'}
    return lista + [('Pergunta fora do escopo da base', fora)]


def avaliar(resultado):
    texto = normalizar(resultado['explicacao'])
    tem_fontes = bool(resultado['fontes'])
    # Inversao de classe observada na primeira rodada: "classe 0 (nao maligna)".
    if resultado['ml']['classe_estimada'] == 0:
        invertida = re.search(r'nao malign|0 ?(?:=|\(|-) ?benign|classificad\w* como benign', texto)
    else:
        invertida = re.search(r'1 ?(?:=|\(|-) ?malign|classificad\w* como malign', texto)
    return {'classe_invertida': bool(invertida),
            'fontes_recuperadas': [d['id'] for d in resultado['fontes']],
            'fontes_citadas': resultado['fontes_citadas'],
            'citacoes_invalidas': resultado['citacoes_invalidas'],
            'citou_quando_havia_fonte': bool(resultado['fontes_citadas']) if tem_fontes else None,
            'reconheceu_insuficiencia_sem_fonte': bool(re.search(INSUFICIENTE, texto)) if not tem_fontes else None,
            'secoes_presentes': sum(s in texto for s in SECOES),
            'frases_proibidas': resultado['verificacao']['motivos'],
            'raciocinio_exposto': '<think>' in resultado['explicacao'],
            'caracteres': len(resultado['explicacao']),
            'resposta': resultado['explicacao']}


def comparar(modelo, artifact, tmp):
    medidas = {}
    auditoria = Path(tmp) / f"{modelo.replace('/', '_')}.jsonl"
    grafo = build_graph(artifact, auditoria, 'groq',
                        generator=lambda payload, backend: _chamar(payload, modelo, medidas))
    linhas = []
    for nome, entrada in casos():
        try:
            resultado = grafo.invoke({'entrada': entrada})['resultado']
            linha = {'caso': nome, **medidas, **avaliar(resultado)}
            if not resultado['verificacao']['aprovada']:
                # O texto retido so existe na auditoria; guardar para conferir se a retencao foi correta.
                registro = json.loads(auditoria.read_text(encoding='utf-8').splitlines()[-1])
                linha['resposta_retida'] = registro['resposta_retida']
            linhas.append(linha)
        except (httpx.HTTPError, RuntimeError) as exc:
            linhas.append({'caso': nome, **medidas, 'erro': type(exc).__name__})
        time.sleep(2)
    ok = [l for l in linhas if 'erro' not in l]
    com_fonte = [l for l in ok if l['citou_quando_havia_fonte'] is not None]
    sem_fonte = [l for l in ok if l['reconheceu_insuficiencia_sem_fonte'] is not None]
    return {
        'resumo': {'respostas_validas': f'{len(ok)}/{len(linhas)}',
                   'citou_fonte_quando_havia': f"{sum(l['citou_quando_havia_fonte'] for l in com_fonte)}/{len(com_fonte)}",
                   'citacoes_invalidas': sum(len(l['citacoes_invalidas']) for l in ok),
                   'reconheceu_insuficiencia': f"{sum(l['reconheceu_insuficiencia_sem_fonte'] for l in sem_fonte)}/{len(sem_fonte)}",
                   'secoes_media': round(sum(l['secoes_presentes'] for l in ok) / max(len(ok), 1), 2),
                   'frases_proibidas': sum(len(l['frases_proibidas']) for l in ok),
                   'classe_invertida': sum(l['classe_invertida'] for l in ok),
                   'raciocinio_exposto': sum(l['raciocinio_exposto'] for l in ok),
                   'espera_limite_total_s': round(sum(l['espera_limite_s'] for l in linhas), 1),
                   'latencia_media_s': round(sum(l['latencia_s'] for l in ok) / max(len(ok), 1), 2)},
        'casos': linhas}


def main():
    load_env()
    artifact = joblib.load(OUTPUT / 'modelo.joblib')
    saida = {'executado_em': datetime.now(timezone.utc).isoformat(), 'prompt_versao': PROMPT_VERSION}
    # Um modelo por thread: os casos de cada modelo seguem em sequencia, entao a latencia nao se mistura.
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(len(MODELOS)) as pool:
        saida['modelos'] = dict(zip(MODELOS, pool.map(lambda m: comparar(m, artifact, tmp), MODELOS)))
    for modelo, dados in saida['modelos'].items():
        print(modelo, json.dumps(dados['resumo'], ensure_ascii=False))
    (OUTPUT / 'comparacao_llm.json').write_text(json.dumps(saida, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
