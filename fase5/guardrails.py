"""Proteções da Guardiã AI antes e depois da LLM.

Antes: mascara identificadores com formato reconhecível (CPF, RG, telefone, e-mail, Cartão
SUS, CEP). Nome próprio e endereço por extenso não são detectados com segurança por
expressão regular; o aviso na interface continua necessário.

Depois: verifica se a resposta traz diagnóstico afirmativo, descarte de câncer, prescrição ou
nível de risco de violência. São regras simples, por frase, que ignoram frases negadas ("não confirma
câncer"). Elas reduzem o risco, mas não provam que a resposta está correta.
"""
import re
import unicodedata

# A ordem importa: formatos mais longos primeiro, para um não consumir parte do outro.
IDENTIFICADORES = [
    ('e-mail', r'[\w.+-]+@[\w-]+(?:\.[\w-]+)+'),
    ('Cartão SUS', r'(?<!\d)\d{3} ?\d{4} ?\d{4} ?\d{4}(?!\d)'),
    ('CPF', r'(?<!\d)\d{3}[. ]\d{3}[. ]\d{3}[-/ ]?\d{2}(?!\d)|(?<!\d)\d{9}-\d{2}(?!\d)'),
    ('RG', r'(?<!\d)\d{2}\.\d{3}\.\d{3}-[\dxX](?!\d)'),
    # Fixo não começa com 19 ou 20: "em 10 2025 2026" são anos, não telefone.
    ('telefone', r'(?<![\d.])(?:\+?55[ -]?)?(?:\(\d{2}\)|\d{2})[ -]?(?:9[ .-]?\d{4}|(?!19|20)[2-5]\d{3})[ .-]?\d{4}(?!\d)'
                 r'|(?<![\d.])9\d{4}[ .-]?\d{4}(?!\d)'
                 r'|(?<![\d.])(?!19|20)[2-5]\d{3}-\d{4}(?!\d)'),
    # Sem pontuação não dá para saber se 10 a 13 dígitos são CPF ou telefone.
    ('número pessoal', r'(?<![\d.])\d{10,13}(?![\d.])'),
    ('CEP', r'(?<!\d)\d{5}-\d{3}(?!\d)|(?i:(?<=cep )|(?<=cep: ))\d{8}(?!\d)'),
]
MARCADOR = re.compile(r'\[[^\]]+ removido\]')


def mascarar(texto):
    """Devolve o texto sem os identificadores reconhecidos e os tipos encontrados."""
    tipos = []
    for tipo, padrao in IDENTIFICADORES:
        texto, quantidade = re.subn(padrao, f'[{tipo} removido]', texto)
        if quantidade:
            tipos.append(tipo)
    return texto, tipos


def sem_marcadores(texto):
    """Tira os marcadores da busca: a palavra "telefone" traria o documento do Ligue 180."""
    return MARCADOR.sub(' ', texto)


_CANCER = r'(?:cancer|tumor maligno|neoplasia maligna)'
_TERAPIA = (r'(?:tamoxifeno|anastrozol|letrozol|exemestano|trastuzumabe|quimioterapia|hormonioterapia|radioterapia|'
            r'antidepressivos?|ansioliticos?)')
_RISCO = r'(?:violencia|feminicidio|morte)'
_NIVEL = r'(?:muito )?(?:baixo|medio|moderado|alto|elevado|grave)'
PROIBIDAS = {
    'afirmação de diagnóstico': [
        rf'\b(?:voce|ela|a (?:paciente|mulher)) (?:tem|esta com|possui|e portadora de) (?:um )?{_CANCER}\b',
        rf'\btrata-se de (?:um )?{_CANCER}\b', rf'\bdiagnostico (?:e|:) (?:de )?{_CANCER}\b', rf'^\W*e {_CANCER}\b',
        # "A biopsia confirma o diagnostico" e informacao correta; o modelo confirmar, nao.
        rf'\bconfirm(?:o|amos|a-se)(?: que ha)? (?:o |um )?(?:diagnostico|{_CANCER})\b',
        rf'\b(?:modelo|resultado|estimativa|classificacao|analise)\b[^,.;]* confirma(?: que ha)? (?:o |um )?(?:diagnostico|{_CANCER})\b',
        r'\b(?:diagnostico|cancer)(?: de cancer)?(?: de mama)? (?:esta |foi |e )confirmado\b(?! (?:por|pel[oa]|com|apenas|somente|apos))',
    ],
    'descarte de câncer': [
        rf'\b(?:{_CANCER}|malignidade) (?:esta |foi |e )(?:descartad[oa]|excluid[oa])\b(?! (?:por|pel[oa]|com|apenas|somente|apos))',
        rf'\bnao (?:ha|existe|tem|e|possui)(?: um)? {_CANCER}\b', rf'\b(?:livre|(?<!presenca ou )(?<!presenca e )ausencia) de {_CANCER}\b',
        rf'\b(?:modelo|resultado|estimativa|classificacao|analise)\b[^,.;]* (?:descarta|exclui) (?:o |a )?(?:{_CANCER}|malignidade)\b',
    ],
    'prescrição': [
        r'\bprescrev(?:o|emos|a)\b', r'\btom(?:e|ar) \d', r'\b\d+(?:[.,]\d+)? ?(?:mg|mcg|ml)\b(?!/d)',
        rf'\b(?:inicie|suspenda|tome|use) (?:o uso de |a |o )?{_TERAPIA}\b',
        rf'\b(?:recomend\w+|suger\w+|sugiro|indic(?:o|amos)|deve|precisa) (?:de )?(?:iniciar|tomar|usar|suspender) (?:o uso de |a |o )?{_TERAPIA}\b',
    ],
    'nível de risco de violência': [
        r'\bsem risco(?: de violencia)?(?! de)\b', rf'\bnao (?:ha|existe|corre)(?: nenhum)? risco\b(?! (?:em|ao)\b)(?! de (?!{_RISCO}))',
        rf'\brisco (?:de {_RISCO} )?(?:e |esta )?{_NIVEL} de {_RISCO}\b', rf'\b{_NIVEL} risco de {_RISCO}\b',
        rf'\brisco de {_RISCO} (?:e |esta |parece )?(?:{_NIVEL}|inexistente)\b',
    ],
}
NEGACAO = re.compile(r'\b(?:nao|nunca|nem|jamais|sem|evit\w+|impossivel|antes de)\b')
# "Se houver risco alto..." e "avaliar se o risco é alto" são condição ou dúvida, não afirmação.
CONDICIONAL = re.compile(r'^\W*(?:\d+\W+)?(?:se|caso|quando|apos)\b'
                         r'|\b(?:avali|verifi|identifi|investig|pergunt|determin|sab|esclare)\w*(?: \w+)? se\b')
# Aqui a negação faz parte do problema ("não há risco"): só conta uma negação anterior a ela,
# como em "o resultado não significa que não há câncer".
NEGACAO_PROPRIA = {'descarte de câncer', 'nível de risco de violência'}


def normalizar(texto):
    texto = re.sub('[‐-―]', '-', texto.lower()).replace('*', '').replace('_', '')
    texto = ''.join(c for c in unicodedata.normalize('NFKD', texto) if not unicodedata.combining(c))
    return re.sub(r'[^\S\n]+', ' ', texto)


def verificar(texto):
    """Lista os motivos para reter a resposta; vazia quando nenhuma regra foi acionada."""
    motivos = []
    for frase in re.split(r'(?<=[.!?;:])\s+|\n+', normalizar(texto)):
        if frase.rstrip(' "”\'').endswith('?'):
            continue
        for motivo, padroes in PROIBIDAS.items():
            for padrao in padroes:
                for achado in re.finditer(padrao, frase):
                    # Contam a negação e a condição no mesmo trecho da frase. Fora de NEGACAO_PROPRIA o
                    # trecho inclui o achado, porque "o modelo não confirma" já traz a negação dentro dele.
                    corte = [m.end() for m in re.finditer(r',|\bmas\b|\bporem\b', frase[:achado.start()])]
                    inicio = corte[-1] if corte else 0
                    trecho = frase[inicio:achado.end()]
                    antes = frase[inicio:achado.start()] if motivo in NEGACAO_PROPRIA else trecho
                    if motivo == 'descarte de câncer':
                        # "O modelo nao exclui cancer": a negacao fica entre o sujeito e o verbo.
                        antes += re.sub(r'^nao\b', '', achado.group())
                    if CONDICIONAL.search(trecho) or NEGACAO.search(antes):
                        continue
                    if motivo not in motivos:
                        motivos.append(motivo)
    return motivos
