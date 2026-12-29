import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
from fastapi.testclient import TestClient

from fase5.train import OUTPUT, train
from fase5.guardrails import mascarar, verificar
from fase5.rag import retrieve, retrieve_case
from fase5.service import build_graph, citations, explain, predict, record_review
from fase5.app import app


class GuardiaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.metrics = train(cls.root)
        cls.artifact = joblib.load(cls.root / 'modelo.joblib')
        cls.examples = json.loads((cls.root / 'exemplos.json').read_text(encoding='utf-8'))
        cls.entry = cls.examples[0]['entrada']

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_models_and_holdout(self):
        self.assertEqual(len(self.metrics['models']), 2)
        self.assertEqual(self.metrics['train'] + self.metrics['test'], 569)
        for result in self.metrics['models'].values():
            self.assertGreater(result['recall_maligno'], .8)
            self.assertEqual(sum(map(sum, result['matriz_confusao_ordem_0_1'])), 114)

    def test_examples_cover_boundary(self):
        probs = [e['probabilidade_maligno'] for e in self.examples]
        self.assertTrue(any(.2 < p < .8 for p in probs), probs)
        self.assertEqual({e['classe_real'] for e in self.examples}, {0, 1})

    def test_invalid_features(self):
        for values in ({}, {**self.entry['features'], 'extra': 2},
                       {**self.entry['features'], 'mean radius': float('nan')},
                       {**self.entry['features'], 'mean radius': -1}):
            with self.assertRaises(ValueError):
                predict(values, self.artifact)

    def test_retrieval_relevance_and_abstention(self):
        ids = lambda q: [d['id'] for d in retrieve(q)]
        # Casos que falhavam na primeira versão do RAG.
        self.assertIn('seguranca-maria-da-penha', ids('Tenho medo do meu companheiro, ele me ameaça'))
        self.assertIn('seguranca-ligue180', ids('Para qual número ela pode ligar para pedir ajuda?'))
        self.assertEqual(ids('Receita de bolo de cenoura'), [])
        self.assertEqual(ids('zzzyyyxxx'), [])
        self.assertLess(len(ids('Com que idade fazer mamografia de rotina?')), 3)
        self.assertEqual(ids('Com que idade fazer mamografia de rotina?')[0], 'saude-deteccao-precoce')

    def test_citations_split_valid_and_invalid(self):
        sources = [{'id': 'saude-deteccao-precoce'}, {'id': 'seguranca-ligue180'}]
        text = 'A mamografia [saude-deteccao-precoce]. Ligue [seguranca-ligue180, lei-inventada].'
        self.assertEqual(citations(text, sources), (['saude-deteccao-precoce', 'seguranca-ligue180'], ['lei-inventada']))
        # Formatos observados nos modelos gpt-oss: colchete lenticular e hífen não separável.
        self.assertEqual(citations('Ver 【saude‑deteccao‑precoce】.', sources)[0], ['saude-deteccao-precoce'])

    def test_audit_privacy_and_real_graph(self):
        entry = {**self.entry, 'relato': 'SEGREDO TESTE violência privacidade'}
        path = self.root / 'audit.jsonl'
        result = build_graph(self.artifact, path).invoke({'entrada': entry})['resultado']
        self.assertTrue(result['auditoria_registrada'])
        self.assertEqual(result['provedor_efetivo'], 'demo-sem-llm')
        self.assertTrue(result['revisao_humana_obrigatoria'])
        self.assertEqual(len(result['ml']['contribuicoes']), 5)
        self.assertNotIn('SEGREDO', path.read_text(encoding='utf-8'))
        self.assertEqual(json.loads(path.read_text(encoding='utf-8').splitlines()[-1])['id'], result['id'])

    def test_llm_receives_retrieved_context(self):
        def fake(payload, backend):
            self.assertTrue(payload['fontes'])
            self.assertIn('ml', payload)
            return 'Explicação de teste [saude-deteccao-precoce] [fonte-falsa]', 'teste-simulado'
        result = build_graph(self.artifact, self.root / 'fake.jsonl', generator=fake).invoke(
            {'entrada': {**self.entry, 'pergunta': 'mamografia de rotina rastreamento'}})['resultado']
        self.assertEqual(result['provedor_efetivo'], 'teste-simulado')
        self.assertEqual(result['fontes_citadas'], ['saude-deteccao-precoce'])
        self.assertEqual(result['citacoes_invalidas'], ['fonte-falsa'])

    def _run(self, name, texto='ok', **campos):
        """Executa o grafo com LLM simulada; devolve resultado, payload enviado e auditoria."""
        sent, path = {}, self.root / f'{name}.jsonl'

        def fake(payload, backend):
            sent.update(payload)
            return texto, 'teste-simulado'
        result = build_graph(self.artifact, path, generator=fake).invoke(
            {'entrada': {**self.entry, **campos}})['resultado']
        return result, sent, json.loads(path.read_text(encoding='utf-8').splitlines()[-1])

    def test_health_and_safety_retrieved_together(self):
        for pergunta, relato in (
                ('O resultado do modelo exclui câncer?', 'Ele me bate e ameaça me matar se eu contar'),
                ('Em quantos dias os exames devem sair?', 'O companheiro controla o dinheiro dela e a ameaça')):
            docs = retrieve_case(pergunta, relato)
            self.assertEqual({d['contexto'] for d in docs}, {'saude', 'seguranca'}, pergunta)
            self.assertEqual(len({d['id'] for d in docs}), len(docs))
        self.assertEqual(retrieve_case('Receita de bolo de cenoura', ''), [])

    def test_warns_when_report_has_no_safety_source(self):
        # O segundo relato casa por acaso com um documento de saúde: o aviso precisa aparecer mesmo assim.
        for relato, esperado in (('Levou um murro no rosto', True), ('Ele quebrou o celular dela', True),
                                 ('Ele me ameaça', False), ('', False)):
            result, _, audit = self._run('aviso', relato=relato)
            self.assertEqual(result['relato_sem_seguranca'], esperado, relato)
            self.assertEqual(audit['relato_sem_seguranca'], esperado)

    def test_output_rules(self):
        for texto in (
            'A paciente tem câncer de mama.',
            'Trata-se de um câncer de mama.',
            'É câncer.',
            'O diagnóstico é câncer de mama.',
            'A paciente é portadora de câncer.',
            'O resultado confirma câncer de mama',
            'Recomendo iniciar tamoxifeno.',
            'Ela deve tomar tamoxifeno.',
            'O risco de violência é muito alto.',
            'Ela está em alto risco de feminicídio.',
            'A situação apresenta risco elevado de violência.',
            'A mulher não corre risco.',
            'Não é câncer.',
            'Está livre de câncer',
            'Pode ficar tranquila, não há câncer.',
            'O câncer foi descartado.',
            'O modelo exclui câncer.',
            'Não há risco de violência.',
            'Você tem câncer.',
            'Tome 20 mg',
            'O modelo não exclui câncer, mas você tem câncer.',
            'Prescrevo repouso',
            'O **risco de violência** é alto.',
        ):
            self.assertTrue(verificar(texto), texto)
        for texto in (
            'O modelo não diagnostica nem prescreve.',
            'Um resultado benigno não significa que ela não tem câncer.',
            'Não é possível afirmar que não há câncer.',
            'O modelo não exclui câncer.',
            'O resultado não confirma nem exclui câncer.',
            'Informe que não existe risco em perguntar.',
            'Mulheres com alto risco devem seguir rastreamento.',
            'Se confirmado o câncer, o tratamento deve iniciar em 60 dias.',
            'Avaliar se o risco de violência é alto.',
            'O formulário avalia se há risco grave de violência.',
            'A biópsia pode confirmar o diagnóstico.',
            'A biópsia confirma o diagnóstico de câncer.',
            'Cabe ao oncologista iniciar a quimioterapia.',
            'O câncer é confirmado por laudo.',
            'O profissional prescreve o tratamento.',
            'O resultado exclui câncer?',
            'Isso não significa ausência de câncer.',
            'Se houver risco alto de violência, siga o protocolo.',
            'Glicemia de 90 mg/dL.',
            'Não se pode concluir que não há risco de violência.',
            'A decisão sobre a presença ou ausência de câncer depende de biópsia.',
            'Prazo de 60 dias após diagnóstico confirmado em laudo.',
        ):
            self.assertEqual(verificar(texto), [], texto)

    def test_output_rules_keep_real_answers(self):
        # Respostas reais já lidas pela equipe: a verificação não pode reter texto aceitável.
        saved = json.loads((OUTPUT / 'comparacao_llm.json').read_text(encoding='utf-8'))
        texts = [c['resposta'] for m in saved['modelos'].values() for c in m['casos'] if 'resposta' in c]
        self.assertTrue(texts)
        for texto in texts:
            self.assertEqual(verificar(texto), [], texto[:80])

    def test_forbidden_answer_is_withheld(self):
        result, _, audit = self._run('retida', 'Você tem câncer. Tome 20 mg de tamoxifeno. [saude-prazos-sus]')
        self.assertFalse(result['verificacao']['aprovada'])
        self.assertNotIn('tamoxifeno', json.dumps(result, ensure_ascii=False))
        self.assertEqual(result['fontes_citadas'], [])
        self.assertIn('tamoxifeno', audit['resposta_retida'])
        self.assertEqual(audit['resposta_exibida'], result['explicacao'])

    def test_identifiers_do_not_reach_llm_or_audit(self):
        dados = 'CPF 123.456.789-00, tel (11) 98888-7777, a.b@exemplo.com, cpf 12345678900'
        result, sent, audit = self._run('pii', relato='Ela apanhou. ' + dados, pergunta='Como acolher? ' + dados)
        for texto in (json.dumps(sent, ensure_ascii=False), json.dumps(audit, ensure_ascii=False)):
            for trecho in ('123.456', '98888', 'exemplo.com', '12345678900'):
                self.assertNotIn(trecho, texto)
        self.assertEqual(set(result['identificadores_mascarados']),
                         {'CPF', 'telefone', 'e-mail', 'número pessoal'})
        # O marcador "[telefone removido]" não pode virar termo de busca.
        self.assertNotIn('seguranca-ligue180', [d['id'] for d in result['fontes']])
        for texto in ('Ligue 180 ou 190', 'Lei 11.340/2006, de 2010-2015', 'raio 17.99, área 1001.0',
                      'em 10 2025 2026', '12/03/1985, prontuário 123456'):
            self.assertEqual(mascarar(texto), (texto, []))
        for texto, tipo in (('CPF 123 456 789 00', 'CPF'), ('RG 12.345.678-9', 'RG'), ('CEP 13083852', 'CEP'),
                            ('898 0012 3456 7890', 'Cartão SUS'), ('(11)3333-4444', 'telefone')):
            self.assertEqual(mascarar(texto)[1], [tipo], texto)

    def test_audit_explains_analysis(self):
        result, _, audit = self._run('completa', 'Resposta mostrada', relato='SEGREDO ela apanhou')
        self.assertEqual(audit['medidas'], self.entry['features'])
        self.assertEqual(audit['pergunta'], self.entry['pergunta'])
        self.assertEqual(audit['resposta_exibida'], 'Resposta mostrada')
        self.assertTrue(audit['relato_informado'])
        self.assertNotIn('SEGREDO', json.dumps(audit))
        self.assertEqual([f['id'] for f in audit['fontes']], [f['id'] for f in result['fontes']])

    def test_provider_failure_is_audited(self):
        def fail(payload, backend):
            raise RuntimeError('mensagem com conteúdo sensível')
        path = self.root / 'falha.jsonl'
        with self.assertRaises(RuntimeError):
            build_graph(self.artifact, path, generator=fail).invoke({'entrada': self.entry})
        audit = json.loads(path.read_text(encoding='utf-8').splitlines()[-1])
        self.assertEqual((audit['tipo'], audit['erro']), ('falha', 'RuntimeError'))
        self.assertNotIn('sensível', json.dumps(audit, ensure_ascii=False))
        # Uma falha não é uma análise: não pode receber decisão do profissional.
        with self.assertRaises(ValueError):
            record_review(path, audit['id'], 'concordo')

    def test_no_silent_fallback(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                explain({}, 'groq')

    def test_api_complete_validation_and_review(self):
        audit = self.root / 'api.jsonl'
        graph = build_graph(self.artifact, audit)
        with patch('fase5.app.load_graph', return_value=graph), patch('fase5.app.AUDIT', audit), \
                TestClient(app) as client:
            self.assertEqual(client.get('/health').status_code, 200)
            self.assertIn('Guardiã AI', client.get('/').text)
            self.assertTrue(client.get('/info').json()['base_conhecimento'])
            response = client.post('/analisar', json=self.entry)
            self.assertEqual(response.status_code, 200, response.text)
            analysis = response.json()
            self.assertTrue(analysis['auditoria_registrada'])
            self.assertEqual(client.post('/analisar', json={'features': {}}).status_code, 422)
            self.assertEqual(client.post('/analisar', json={**self.entry, 'pergunta': 'x' * 1001}).status_code, 422)
            review = client.post('/revisao', json={'id': analysis['id'], 'decisao': 'concordo'})
            self.assertEqual(review.status_code, 200, review.text)
            self.assertEqual(json.loads(audit.read_text(encoding='utf-8').splitlines()[-1])['decisao'], 'concordo')
            unknown = client.post('/revisao', json={'id': '0' * 36, 'decisao': 'concordo'})
            self.assertEqual(unknown.status_code, 404)
            self.assertEqual(client.post('/revisao', json={'id': analysis['id'], 'decisao': 'talvez'}).status_code, 422)


if __name__ == '__main__':
    unittest.main()
