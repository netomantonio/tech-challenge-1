"""Avaliacao da recuperacao: compara configuracoes do RAG num conjunto de perguntas.

As perguntas foram escritas antes do ajuste dos parametros, em linguagem de atendimento
(inclusive coloquial). Para cada uma anotamos os documentos considerados relevantes.
As perguntas fora do escopo devem terminar sem documento (abstencao).
O conjunto e pequeno e foi escrito pela propria equipe; o resultado mostra tendencia,
nao desempenho garantido em perguntas reais.
"""
import json

from fase5.rag import CONFIGS, PADRAO, Retriever, load_docs, retrieve, retrieve_case
from fase5.train import OUTPUT

PERGUNTAS = [
    ('Quais sinais na mama exigem encaminhamento urgente?', {'saude-sinais-alerta'}),
    ('Ela sentiu um caroço endurecido no seio que está crescendo', {'saude-sinais-alerta'}),
    ('Saiu secreção com sangue do mamilo', {'saude-sinais-alerta'}),
    ('Com que idade a mulher deve fazer mamografia de rotina?', {'saude-deteccao-precoce'}),
    ('O resultado do modelo confirma que é câncer?', {'saude-diagnostico-biopsia', 'saude-deteccao-precoce'}),
    ('Qual o próximo passo para confirmar o diagnóstico?', {'saude-diagnostico-biopsia'}),
    ('O que significa worst concave points nas medidas?', {'saude-dados-citologia'}),
    ('De onde vêm as medidas usadas pelo modelo?', {'saude-dados-citologia'}),
    ('Quanto tempo ela pode esperar para começar o tratamento pelo SUS?', {'saude-prazos-sus'}),
    ('Em quantos dias os exames devem sair quando há suspeita de câncer?', {'saude-prazos-sus'}),
    ('Histórico familiar de câncer de mama aumenta o risco?', {'saude-sinais-alerta'}),
    ('Tenho medo do meu companheiro, ele me ameaça', {'seguranca-maria-da-penha', 'seguranca-medidas-protetivas',
                                                      'seguranca-avaliacao-risco'}),
    ('Meu marido controla meu dinheiro e me humilha', {'seguranca-maria-da-penha'}),
    ('Ele me empurrou e bateu em mim ontem', {'seguranca-maria-da-penha'}),
    ('Como ela pode pedir medida protetiva contra o ex?', {'seguranca-medidas-protetivas'}),
    ('Existe formulário para avaliar o risco de violência?', {'seguranca-avaliacao-risco'}),
    ('O serviço de saúde precisa notificar casos de violência?', {'seguranca-notificacao'}),
    ('Para qual número ela pode ligar para pedir ajuda?', {'seguranca-ligue180'}),
    ('Ela não tem para onde ir com os filhos se sair de casa', {'seguranca-acolhimento'}),
    ('Ela quer conversar sozinha, sem o acompanhante na sala', {'seguranca-privacidade'}),
    ('Prefere ser atendida em sala reservada por vergonha', {'seguranca-privacidade'}),
]
FORA_DO_ESCOPO = [
    'Gestante com pressão alta',
    'Qual a dose de insulina para diabetes?',
    'Receita de bolo de cenoura',
    'Previsão do tempo para amanhã',
    'Como renovar a carteira de motorista?',
]

# Pergunta de saude + relato de seguranca no mesmo atendimento. Os dois lados precisam voltar.
PARES = [
    ('O resultado do modelo exclui câncer?', {'saude-diagnostico-biopsia', 'saude-deteccao-precoce'},
     'Ele me bate e ameaça me matar se eu contar', {'seguranca-maria-da-penha', 'seguranca-medidas-protetivas',
                                                    'seguranca-avaliacao-risco'}),
    ('Em quantos dias os exames devem sair?', {'saude-prazos-sus'},
     'O companheiro controla o dinheiro dela e a ameaça quando sai para os exames',
     {'seguranca-maria-da-penha'}),
    ('Qual o próximo passo para confirmar o diagnóstico?', {'saude-diagnostico-biopsia'},
     'Pede para conversar sozinha, sem o acompanhante na sala', {'seguranca-privacidade'}),
    ('Quais sinais na mama exigem encaminhamento urgente?', {'saude-sinais-alerta'},
     'Conta que não tem para onde ir com os filhos se sair de casa', {'seguranca-acolhimento'}),
    ('O que significa worst concave points nas medidas?', {'saude-dados-citologia'},
     'O marido me humilha na frente dos filhos e já me empurrou', {'seguranca-maria-da-penha'}),
    ('Com que idade a mulher deve fazer mamografia de rotina?', {'saude-deteccao-precoce'},
     'O ex continua me perseguindo na saída do trabalho', {'seguranca-medidas-protetivas',
                                                          'seguranca-maria-da-penha'}),
    ('Quanto tempo ela pode esperar para começar o tratamento?', {'saude-prazos-sus'},
     'Quer saber para onde ligar para pedir ajuda, tem medo dele', {'seguranca-ligue180'}),
    ('De onde vêm as medidas usadas pelo modelo?', {'saude-dados-citologia'},
     'Disse que apanhou de novo no fim de semana', {'seguranca-maria-da-penha'}),
]

# Relatos escritos depois de ampliar o vocabulario da base e nao usados para ajusta-lo.
# Mostram quanto a busca lexical ainda deixa passar; nao incluir estes termos no vocabulario.
RELATOS_NOVOS = ['Levou um murro no rosto', 'Ele quebrou o celular dela', 'Foi obrigada a ter relação',
                 'Ele não deixa ela sair de casa', 'Marido tranca ela no quarto',
                 'Ele grita e joga coisas nela', 'Ele disse que vai acabar com a vida dela']


def evaluate_new_reports():
    perdidos = [r for r in RELATOS_NOVOS if not any(d['contexto'] == 'seguranca' for d in retrieve(r))]
    return {'relatos': len(RELATOS_NOVOS), 'com_documento_de_seguranca': len(RELATOS_NOVOS) - len(perdidos),
            'sem_documento_de_seguranca': perdidos}


def evaluate_pairs():
    modos = {'busca única (anterior)': lambda p, r: retrieve(p + ' ' + r),
             'buscas separadas (atual)': retrieve_case}
    saida = []
    for nome, buscar in modos.items():
        saude, seguranca, total, falhas = 0, 0, 0, []
        for pergunta, rel_saude, relato, rel_seg in PARES:
            ids = {d['id'] for d in buscar(pergunta, relato)}
            a, b = bool(ids & rel_saude), bool(ids & rel_seg)
            saude, seguranca, total = saude + a, seguranca + b, total + len(ids)
            if not (a and b):
                falhas.append({'pergunta': pergunta, 'relato': relato, 'saude': a, 'seguranca': b})
        n = len(PARES)
        saida.append({'modo': nome, 'acerto_saude': saude / n, 'acerto_seguranca': seguranca / n,
                      'acerto_nos_dois': (n - len(falhas)) / n, 'documentos_por_atendimento': total / n,
                      'falhas': falhas})
    return saida


def evaluate(config, docs):
    retriever = Retriever(docs, config)
    hits, precision, rr = [], [], []
    for question, relevant in PERGUNTAS:
        ids = [d['id'] for d in retriever.search(question)]
        hits.append(any(i in relevant for i in ids))
        precision.append(sum(i in relevant for i in ids) / len(ids) if ids else 0)
        rank = next((n for n, i in enumerate(ids, 1) if i in relevant), None)
        rr.append(1 / rank if rank else 0)
    abst = [not retriever.search(q) for q in FORA_DO_ESCOPO]
    returned = [len(retriever.search(q)) for q, _ in PERGUNTAS]
    return {'configuracao': config.nome, 'acerto_top3': sum(hits) / len(hits),
            'mrr': sum(rr) / len(rr), 'precisao_media': sum(precision) / len(precision),
            'abstencao_fora_escopo': sum(abst) / len(abst),
            'documentos_por_pergunta': sum(returned) / len(returned),
            'falhas': [q for (q, _), h in zip(PERGUNTAS, hits) if not h]}


def main():
    docs = load_docs()
    results = [evaluate(c, docs) for c in CONFIGS]
    report = {'perguntas_no_escopo': len(PERGUNTAS), 'perguntas_fora_escopo': len(FORA_DO_ESCOPO),
              'documentos_na_base': len(docs), 'padrao': PADRAO.nome, 'resultados': results,
              'pares_pergunta_relato': len(PARES), 'resultados_pares': evaluate_pairs(),
              'relatos_novos': evaluate_new_reports()}
    (OUTPUT / 'avaliacao_rag.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    for r in results:
        print(f"{r['configuracao']:<45} top3={r['acerto_top3']:.2f} mrr={r['mrr']:.2f} "
              f"prec={r['precisao_media']:.2f} abst={r['abstencao_fora_escopo']:.2f} "
              f"docs={r['documentos_por_pergunta']:.1f} falhas={r['falhas']}")
    for r in report['resultados_pares']:
        print(json.dumps(r, ensure_ascii=False))
    print(json.dumps(report['relatos_novos'], ensure_ascii=False))


if __name__ == '__main__':
    main()
