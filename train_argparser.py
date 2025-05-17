import pytorch_lightning as pl
from pytorch_lightning.cli import LightningArgumentParser
from jsonargparse import ActionConfigFile

from imp_cfm.data.missing_data_module import MissingDataModule
from imp_cfm.utils.arg_utils import construct_experiment_subdir

def build_argparser():
    parser = LightningArgumentParser('Conditional imputation model training experiment runner',
                                     parse_as_dict=False)

    # Add general arguments
    parser.add_argument("--seed_everything", type=int, required=True,
        help="Set to an int to run seed_everything with this value before classes instantiation",)
    parser.add_argument('--experiment_subdir_base', type=str, required=True,
        help='Experiment subdirectory.')
    parser.add_argument('--add_checkpoint_callback', type=bool, default=False,
                        help='Adds additional checkpointing callback.')

    # Add class arguments
    parser.add_lightning_class_args(MissingDataModule, 'data')
    # Note use `python train.py --model=imp_cfm.models.cfm.ConditionalFlowMatching --print_config`
    # to print a config for a specific model class
    parser.add_lightning_class_args(pl.LightningModule, 'model', subclass_mode=True)
    parser.add_lightning_class_args(pl.Trainer, 'trainer')

    # Fix a bug in jsonargparse, where `--config` option is not added
    parser.add_argument('--config', action=ActionConfigFile)

    return parser
