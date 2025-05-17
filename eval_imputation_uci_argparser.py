
from pytorch_lightning.cli import LightningArgumentParser
from jsonargparse import ActionConfigFile

from imp_cfm.data.missing_data_module import MissingDataModule
from imp_cfm.utils.arg_utils import construct_experiment_subdir


def build_argparser():
    parser = LightningArgumentParser('Runner for evaluating imputers on UCI',
                                     parse_as_dict=False)

    # Add general arguments
    parser.add_argument("--seed_everything", type=int, required=True,
        help="Set to an int to run seed_everything with this value before classes instantiation",)
    parser.add_argument('--experiment_subdir_base', type=str, required=True,
        help='Experiment subdirectory.')
    parser.add_argument('--default_root_dir', type=str, default=None,
                        help=('Default path.'))

    # Add class arguments
    parser.add_lightning_class_args(MissingDataModule, 'data')
    parser.add_argument('--imputer', type=str, required=True,
                        help='Which imputer to use.')
    parser.add_argument('--num_imputations', type=int, required=True,
                        help=('Num imputations for each datapoint'))

    parser.add_argument('--cond_on_target', type=bool, default=False,
                        help=('Whether to condition on target.'))

    # Add CFM model
    parser.add_argument('--cfm_model_path', type=str, required=False, default=None,
                        help=('Path to the pre-trained CFM model.'))
    parser.add_argument('--cfm_load_best', type=bool, default=False,
                        help=('Whether to load best or last CFM model checkpoint.'))

    # Add CSDI model
    parser.add_argument('--csdi_model_path', type=str, required=False, default=None,
                        help=('Path to the pre-trained CSDI model.'))
    parser.add_argument('--csdi_load_best', type=bool, default=False,
                        help=('Whether to load best or last CSDI model checkpoint.'))

    # Eval configs

    parser.add_argument('--metrics', type=str, nargs='+',
                        choices=['sinkhorn',
                                 'sinkhorn_per_imputation',
                                 'energymmd',
                                 'energymmd_per_imputation',
                                 'gaussianmmd',
                                 'gaussianmmd_per_imputation',
                                 'laplacianmmd',
                                 'laplacianmmd_per_imputation',
                                 'wasserstein1_1d',
                                 'wasserstein1_1d_per_imputation',
                                 'bures_correlations',
                                 'bures_correlations_per_imputation',
                                 'wasserstein2_multivariate',
                                 'wasserstein2_multivariate_per_imputation',
                                 'crps',
                                 'rmse_per_imputation',
                                 'mae_per_imputation',
                                 'classifier_aucroc_per_imputation',
                                 'regression_param_percentbias_avgwidth_coveragerate',
                                 'regression_prediction_crps',
                                ],
                        help='Which metric to use.')
    parser.add_argument('--geomloss_backend', type=str, required=False,
                        help='Geomloss: Backend: auto, tensorized, or online.')
    parser.add_argument('--geomloss_batch_size', type=int, required=False,
                        help='Geomloss: Batch size for per-iteration and per-imputation metrics.')

    # Fix a bug in jsonargparse, where `--config` option is not added
    parser.add_argument('--config', action=ActionConfigFile)

    return parser
