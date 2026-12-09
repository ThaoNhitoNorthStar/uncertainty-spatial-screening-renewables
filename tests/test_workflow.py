import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from iede_workflow import (mess_surface, fuzzy_cmeans, in_operational_extent, build_screening,
                           SPECIES_FILES, jenks_classify, fit_final_species_models, run_elephant_transfer, BIO)

class WorkflowUnitTests(unittest.TestCase):
    def test_operational_extent(self):
        d = pd.DataFrame({'lon':[97, 110, 96.99, 100], 'lat':[8, 23.5, 12, 7.99]})
        self.assertEqual(in_operational_extent(d).tolist(), [True, True, False, False])

    def test_mess_flags_outside_calibration_range(self):
        cal = pd.DataFrame({'bio_1':np.linspace(0, 1, 20), 'bio_2':np.linspace(10, 20, 20)})
        tar = pd.DataFrame({'bio_1':[0.5, 2.], 'bio_2':[15., 15.]})
        score = mess_surface(cal, tar, ['bio_1','bio_2'])
        self.assertGreaterEqual(score[0], 0)
        self.assertLess(score[1], 0)

    def test_fuzzy_memberships_sum_to_one(self):
        x = np.array([[0.,0.],[0.1,0.2],[0.9,0.8],[1.,1.]])
        u, centers, metrics = fuzzy_cmeans(x, 2, seed=7, max_iter=50)
        self.assertEqual(u.shape, (4,2))
        self.assertTrue(np.allclose(u.sum(axis=1), 1.0))
        self.assertTrue(np.isfinite(metrics['xie_beni']))

    def test_screening_outputs_coverage(self):
        n=20
        d=pd.DataFrame({'h3_cell':[f'h{i}' for i in range(n)],'lon':np.linspace(97,109,n), 'lat':np.linspace(8,23,n), 'country_code':['TH']*n})
        for sp in SPECIES_FILES:
            d[f'{sp}__standard__suitability']=np.linspace(0,1,n)
        m=pd.DataFrame([{'species':sp,'variant':'standard','block_km':50.0,'auc_mean':0.7,'auc_sd':0.1,'valid_folds':5} for sp in SPECIES_FILES])
        out, weights=build_screening(d,m)
        self.assertTrue((out['species_evidence_count']==3).all())
        self.assertTrue(out['equal_species_percentile_summary'].between(0,1).all())
        self.assertEqual(len(weights),3)
        self.assertAlmostEqual(float(weights['reliability_weight_normalized'].sum()), 1.0)
        self.assertTrue(out['reliability_weighted_composite'].between(0,1).all())

    def test_jenks_empty_and_constant_inputs_are_safe(self):
        empty, empty_breaks = jenks_classify(pd.DataFrame({'score': [np.nan, np.inf]}), 'score', 3)
        self.assertEqual(empty_breaks, [])
        self.assertTrue(empty['score_class'].isna().all())
        constant, constant_breaks = jenks_classify(pd.DataFrame({'score': [0.4, 0.4, 0.4]}), 'score', 3)
        self.assertEqual(constant_breaks, [0.4, 0.4])
        self.assertEqual(constant['score_class'].tolist(), ['Relative_Class_1'] * 3)

    def test_model_fit_fails_clearly_for_empty_or_incomplete_background(self):
        with self.assertRaisesRegex(ValueError, 'background table is empty'):
            fit_final_species_models({}, pd.DataFrame(), {})
        incomplete = pd.DataFrame({c: [np.nan] for c in BIO})
        with self.assertRaisesRegex(ValueError, 'no background rows have complete BIO'):
            fit_final_species_models({}, incomplete, {})

    def test_transfer_auc_background_excludes_target_presence_cells(self):
        class DummyModel:
            def __init__(self): self.predict_lengths = []
            def fit(self, x, y): return self
            def predict(self, x):
                self.predict_lengths.append(len(x))
                return np.asarray(x[BIO[0]], dtype=float)

        rng = np.random.default_rng(8)
        rows = []
        # Thailand source domain: 25 presence cells and 1,100 background cells.
        for i in range(25):
            row = {'h3_cell': f'thp{i}', 'lon': 100.0, 'lat': 15.0, 'country_code': 'TH'}
            row.update({c: float(rng.normal()) for c in BIO}); rows.append(row)
        for i in range(1100):
            row = {'h3_cell': f'thb{i}', 'lon': 100.0, 'lat': 15.0, 'country_code': 'TH'}
            row.update({c: float(rng.normal()) for c in BIO}); rows.append(row)
        # Cambodia: 10 known presence cells + 120 background cells.
        for i in range(10):
            row = {'h3_cell': f'khp{i}', 'lon': 104.0, 'lat': 12.0, 'country_code': 'KH'}
            row.update({c: float(rng.normal()) for c in BIO}); rows.append(row)
        for i in range(120):
            row = {'h3_cell': f'khb{i}', 'lon': 104.0, 'lat': 12.0, 'country_code': 'KH'}
            row.update({c: float(rng.normal()) for c in BIO}); rows.append(row)
        # Laos background only; no target presences.
        for i in range(120):
            row = {'h3_cell': f'lab{i}', 'lon': 102.0, 'lat': 18.0, 'country_code': 'LA'}
            row.update({c: float(rng.normal()) for c in BIO}); rows.append(row)
        background = pd.DataFrame(rows)
        occ = pd.DataFrame([r for r in rows if r['h3_cell'].startswith(('thp', 'khp'))])
        occ['species'] = 'asian_elephant'; occ['raw_records_in_cell'] = 1
        dummy = DummyModel()
        with patch('iede_workflow.make_maxent_model', return_value=dummy):
            _, metrics = run_elephant_transfer({'asian_elephant': occ}, background, max_background=1000, seed=3)
        kh = metrics.loc[metrics.country_code == 'KH'].iloc[0]
        self.assertEqual(kh['target_background_cells_domain'], 130)
        self.assertEqual(kh['target_background_cells'], 120)
        self.assertEqual(kh['evaluation_status'], 'exploratory_target_presence_background_auc_excluding_presence_cells')
        # Calls: all target cells for map, target presences, then 120 target background cells.
        self.assertEqual(dummy.predict_lengths[-1], 120)

    def test_model_fit_uses_one_dimensional_complete_case_mask(self):
        class DummyModel:
            def fit(self, x, y, sample_weight=None): return self
            def predict(self, x): return np.full(len(x), 0.5)

        background = pd.DataFrame({
            'h3_cell': ['h0', 'h1', 'h2', 'h3'],
            'lon': [100.0, 101.0, 102.0, 103.0],
            'lat': [15.0, 15.0, 15.0, 15.0],
            'country_code': ['TH'] * 4
        })
        for c in BIO:
            background[c] = [0.1, 0.2, 0.3, 0.4]
        background.loc[3, BIO[4]] = np.nan
        presence = background.iloc[[0]].copy()
        presence['species'] = 'mekong_giant_catfish'
        presence['raw_records_in_cell'] = 1

        def fake_cv(*args, **kwargs):
            return pd.DataFrame(), pd.DataFrame(), {
                'status': 'limited_spatial_cv_folds', 'valid_folds': 0,
                'auc_mean': np.nan, 'auc_sd': np.nan, 'boyce_mean': np.nan
            }

        with patch('iede_workflow.make_record_density_weights', return_value=np.ones(3)), \
             patch('iede_workflow.fit_spatial_cv', side_effect=fake_cv), \
             patch('iede_workflow.make_maxent_model', return_value=DummyModel()):
            predictions, metrics, folds, importance, fitted = fit_final_species_models(
                {'mekong_giant_catfish': presence}, background,
                {'mekong_giant_catfish': presence}, max_background=10, block_sizes=(50.0,)
            )
        self.assertEqual(len(predictions), 3)
        self.assertTrue(predictions.filter(like='suitability').notna().all().all())

if __name__ == '__main__':
    unittest.main()
