import json
import os

import lizard
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .extractor import VariableExtractor, ExpressionExtractor
from .utils import get_logger

log = get_logger(__name__)


class CodeEvaluator:
    @staticmethod
    def get_suitability_scores(codes, language, cache_path=None):
        """ Calculate the suitability scores for a list of code snippets. """
        evaluator = SuitabilityEvaluator(codes, language, cache_path)
        return evaluator.get_scores()


class SuitabilityEvaluator:
    def __init__(self, codes, language, cache_path=None):
        self.DUMMY_FILES = {'python': 'dummy.py', 'java': 'dummy.java'}
        self.samples = []
        self.language = language
        self.v_extractor = VariableExtractor(language)
        self.e_extractor = ExpressionExtractor(language)

        for i, code in enumerate(codes):
            self.samples.append({'sid': i, 'code': code})

        # load cached scores
        cached_scores = {}
        if cache_path and os.path.exists(cache_path):
            log.info(f'Loading scores from cache: {cache_path}')
            with open(cache_path, 'r') as f:
                for line in f.readlines():
                    js = json.loads(line)
                    cached_scores[int(js['sid'])] = js['score']

        # analyze the codes and calculate scores if cache is not available
        else:
            for sample in tqdm(self.samples, desc='Analyzing Codes'):
                code = sample['code']
                sample['metrics'] = self.analyze_code(code)

            # calculate the weights
            self.score_weights = self.cal_score_weights()

            # calculate the scores
            for sample in tqdm(self.samples, desc='Calculating Scores'):
                score = self.cal_suitability_score(sample)
                cached_scores[sample['sid']] = score

            # save scores to cache file
            if cache_path:
                log.info(f'Saving scores to cache: {cache_path}')
                with open(cache_path, 'w') as f:
                    for sid, score in cached_scores.items():
                        f.write(json.dumps({'sid': sid, 'score': score}) + '\n')

        self._cached_scores = cached_scores
        
    def analyze_code(self, code: str):
        dummy_file = self.DUMMY_FILES[self.language]

        lizard_res = lizard.analyze_file.analyze_source_code(dummy_file, code)
        variables = [n.text.decode('utf-8') for n in self.v_extractor.extract_variable_nodes(code)]
        expressions = self.e_extractor.extract_abstract_expressions(code)

        analysis_result = {
            'cc': lizard_res.average_cyclomatic_complexity,
            'loc': lizard_res.nloc,
            'tc': lizard_res.token_count,
            'vc': len(variables),
            'dvc': len(set(variables)),
            'ec': len(expressions),
            'dec': len(set(expressions))
        }
        return analysis_result

    def cal_score_weights(self):
        metrics = []
        for sample in self.samples:
            m = sample['metrics']
            metrics.append([
                m['cc'], m['loc'], m['tc'],
                m['vc'], m['dvc'], m['ec'], m['dec']
            ])

        scaler = StandardScaler()
        scaled_metrics = scaler.fit_transform(metrics)
        pca = PCA(n_components=1)
        pca.fit(scaled_metrics)

        linear_scores = scaled_metrics @ pca.components_[0].T
        scale_factor = 2 * np.std(linear_scores)

        return {
            'scaler_mean': scaler.mean_,
            'scaler_scale': scaler.scale_,
            'pca_weights': pca.components_[0],
            'scale_factor': scale_factor
        }

    def cal_suitability_score(self, sample):
        w = self.score_weights
        m = sample['metrics']

        metrics = np.array([
            m['cc'], m['loc'], m['tc'],
            m['vc'], m['dvc'], m['ec'], m['dec']
        ])

        scaled_metrics = (metrics - w['scaler_mean']) / w['scaler_scale']
        linear_score = np.dot(scaled_metrics, w['pca_weights'])
        score = 1 - (1 / (1 + np.exp(-linear_score / w['scale_factor'])))
        return score

    def get_scores(self):
        return self._cached_scores
    